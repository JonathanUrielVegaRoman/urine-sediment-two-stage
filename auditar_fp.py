"""
auditar_fp.py — ¿Los falsos positivos son basura, celulas sin anotar, o cajas
mal puestas sobre celulas que el detector YA encontro?

Version corregida. Cambios respecto a la anterior, y por que:

  1) Emparejamiento uno a uno y sensible a la clase.
     Antes, una deteccion contaba como acierto si solapaba con CUALQUIER
     anotacion, de la clase que fuera, y varias detecciones sobre la misma
     anotacion contaban todas como aciertos. Eso inflaba `tp` y hacia que la
     precision de este script no fuera comparable con la de detectar.py.

  2) Los falsos positivos se separan en cuatro cubetas, no una.
     Un FP que cae sobre una anotacion ya emparejada es un DUPLICADO. Un FP
     con IoU intermedio es un problema de GEOMETRIA de la propuesta (fragmento
     o caja sobreexpandida), no una laguna del dataset. Solo los HUERFANOS
     — sin nada anotado cerca — admiten la lectura "el dataset no anota todo",
     y solo esos se mandan a etiquetado humano.

  3) La estimacion se repondera por poblacion.
     El muestreo para etiquetar es estratificado por clase predicha (para ver
     todas las clases), pero la fraccion global se calculaba como si fuera
     aleatorio simple. Con 644 FP de `cast` y 115 de `mycete`, pesar ambos
     igual sesga el resultado. Ahora cada clase pesa segun su tamano real.

  4) Los `dudoso` se reportan como cota, no se tiran.

Flujo:

  1) python auditar_fp.py --recolectar --limite 100
  2) python auditar_fp.py --etiquetar 200
       c = particula real   f = basura/fondo   d = dudoso   z = deshacer   q = salir
  3) python auditar_fp.py --analizar
  4) python auditar_fp.py --recall-etapa1 --limite 100   (opcional, cota superior)
"""

import argparse
import json
import os
import random
from collections import defaultdict, Counter

import cv2
import numpy as np
import torch

from propuestas import cargar_gt, iou, CARPETA_IMAGENES, CARPETA_ANOTACIONES
from train_8clases import construir_modelo, CLASES_8, SALIDA
from detectar import detectar, calcular_priores, IOU_NMS

PARTICION = "particion.json"
CANDIDATOS = "fp_candidatos.json"
ETIQUETAS = "etiquetas_fp.json"
SEMILLA = 42

# Por debajo de este IoU se considera que la caja no toca la anotacion.
# Entre IOU_ROZA y el umbral de emparejamiento hay una particula real debajo,
# pero la caja esta mal puesta: eso es geometria del proponedor.
IOU_ROZA = 0.10

MARGEN_CONTEXTO = 0.6   # cuanto entorno se muestra alrededor del recorte


def clave(m):
    b = m["bbox"]
    return f"{m['imagen']}|{b[0]},{b[1]},{b[2]},{b[3]}"


def centro_dentro(caja, otra):
    """¿El centro de `otra` cae dentro de `caja`?"""
    cx = (otra[0] + otra[2]) / 2
    cy = (otra[1] + otra[3]) / 2
    return caja[0] <= cx <= caja[2] and caja[1] <= cy <= caja[3]


def recorte(img, bbox, margen=MARGEN_CONTEXTO):
    """Recorte con entorno. Sin contexto, un humano no puede juzgar si un
    blob es una celula: necesita ver que hay alrededor."""
    x1, y1, x2, y2 = bbox
    mx = int((x2 - x1) * margen)
    my = int((y2 - y1) * margen)
    ax1 = max(0, x1 - mx); ay1 = max(0, y1 - my)
    ax2 = min(img.shape[1], x2 + mx); ay2 = min(img.shape[0], y2 + my)
    if ax2 <= ax1 or ay2 <= ay1:
        return None, None
    rec = img[ay1:ay2, ax1:ax2]
    # Coordenadas de la caja original dentro del recorte, para dibujarla.
    caja_local = (x1 - ax1, y1 - ay1, x2 - ax1, y2 - ay1)
    return rec, caja_local


def encajar(rec, lado=340):
    """Escala conservando la relacion de aspecto y rellena. Deformar el
    recorte cambia la forma, y la forma es justo lo que se esta juzgando."""
    h, w = rec.shape[:2]
    escala = min(lado / w, lado / h)
    nw, nh = max(1, int(w * escala)), max(1, int(h * escala))
    chico = cv2.resize(rec, (nw, nh), interpolation=cv2.INTER_CUBIC)
    lienzo = np.full((lado, lado, 3), 20, np.uint8)
    ox, oy = (lado - nw) // 2, (lado - nh) // 2
    lienzo[oy:oy + nh, ox:ox + nw] = chico
    return lienzo, escala, ox, oy


# =======================================================
# 1 — recolectar
# =======================================================
def recolectar(limite, umbral_conf, umbral_iou, umbral_nms):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = construir_modelo(device)
    model.load_state_dict(torch.load(SALIDA, map_location=device))
    model.eval()
    log_priores = calcular_priores(device)

    with open(PARTICION) as f:
        nombres = json.load(f)["test"][:limite]

    huerfanos = []
    cubetas = Counter()
    gt_total = 0
    gt_emparejadas = 0
    geometria_por_clase = Counter()

    print(f"\nRecolectando sobre {len(nombres)} imagenes de test")
    print(f"conf>={umbral_conf}  IoU>={umbral_iou}  NMS={umbral_nms}\n")

    for i, nombre in enumerate(nombres, 1):
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, nombre + ".jpg"))
        if img is None:
            continue
        gt = cargar_gt(os.path.join(CARPETA_ANOTACIONES, nombre + ".xml"))
        dets = detectar(img, model, device, log_priores,
                        umbral_conf=umbral_conf, umbral_nms=umbral_nms)

        gt_total += len(gt)
        tomadas = set()

        # Emparejamiento codicioso: la deteccion mas segura elige primero.
        for d in sorted(dets, key=lambda x: -x["confianza"]):
            mejor_libre, iou_libre = None, 0.0
            iou_max = 0.0
            toca_algo = False

            for j, o in enumerate(gt):
                v = iou(d["bbox"], o["bbox"])
                if v > iou_max:
                    iou_max = v
                if v >= umbral_iou or centro_dentro(d["bbox"], o["bbox"]):
                    toca_algo = True
                if j not in tomadas and v >= umbral_iou and v > iou_libre:
                    mejor_libre, iou_libre = j, v

            if mejor_libre is not None:
                tomadas.add(mejor_libre)
                gt_emparejadas += 1
                if gt[mejor_libre].get("clase") == d["clase"]:
                    cubetas["tp"] += 1
                else:
                    cubetas["fp_clase"] += 1
                continue

            if toca_algo:
                # Hay una anotacion debajo, pero ya la reclamo otra deteccion.
                cubetas["fp_duplicado"] += 1
            elif iou_max >= IOU_ROZA:
                # Roza una anotacion sin llegar al umbral: la particula existe,
                # la caja esta mal puesta.
                cubetas["fp_geometria"] += 1
                geometria_por_clase[d["clase"]] += 1
            else:
                cubetas["fp_huerfano"] += 1
                huerfanos.append({
                    "imagen": nombre + ".jpg",
                    "bbox": d["bbox"],
                    "clase_pred": d["clase"],
                    "confianza": d["confianza"],
                    "iou_max": round(iou_max, 4),
                })

        if i % 20 == 0:
            print(f"  {i}/{len(nombres)}  (huerfanos: {len(huerfanos)})")

    pob = Counter(m["clase_pred"] for m in huerfanos)

    with open(CANDIDATOS, "w") as f:
        json.dump({
            "falsos": huerfanos,
            "cubetas": dict(cubetas),
            "poblacion_huerfanos": dict(pob),
            "geometria_por_clase": dict(geometria_por_clase),
            "gt_total": gt_total,
            "gt_emparejadas": gt_emparejadas,
            "imagenes": len(nombres),
            "conf": umbral_conf,
            "iou": umbral_iou,
            "nms": umbral_nms,
        }, f)

    tp = cubetas["tp"]
    fp = sum(v for k, v in cubetas.items() if k != "tp")

    print(f"\n=== EMPAREJAMIENTO UNO A UNO (IoU>={umbral_iou}) ===")
    print(f"  Anotaciones en las {len(nombres)} imagenes: {gt_total}")
    print(f"  Anotaciones emparejadas:                   {gt_emparejadas}")
    print(f"  Recall del pipeline:                       {gt_emparejadas/max(1,gt_total):.4f}")
    print(f"\n  Aciertos (clase correcta):     {tp:6}")
    print(f"  FP clase equivocada:           {cubetas['fp_clase']:6}")
    print(f"  FP duplicado sobre anotacion:  {cubetas['fp_duplicado']:6}")
    print(f"  FP geometria (roza anotacion): {cubetas['fp_geometria']:6}")
    print(f"  FP huerfano (nada cerca):      {cubetas['fp_huerfano']:6}")
    print(f"  Precision estricta:            {tp/max(1,tp+fp):.4f}")

    print("\nFP huerfanos por clase predicha (poblacion a muestrear):")
    for c in CLASES_8:
        if pob.get(c):
            print(f"  {c:10}{pob[c]:7}")
    print(f"\nGuardado: {CANDIDATOS}")
    print("Siguiente: python auditar_fp.py --etiquetar 200")


# =======================================================
# 2 — etiquetar
# =======================================================
def etiquetar(n):
    with open(CANDIDATOS) as f:
        datos = json.load(f)
    falsos = datos["falsos"]

    etiquetas = {}
    if os.path.exists(ETIQUETAS):
        with open(ETIQUETAS) as f:
            etiquetas = json.load(f)
        reusables = sum(1 for m in falsos if clave(m) in etiquetas)
        print(f"Etiquetas en disco: {len(etiquetas)}  (aplicables aqui: {reusables})")

    por_clase = defaultdict(list)
    for m in falsos:
        if clave(m) not in etiquetas:
            por_clase[m["clase_pred"]].append(m)

    rng = random.Random(SEMILLA)
    muestra = []
    clases_presentes = [c for c in CLASES_8 if por_clase[c]]
    if not clases_presentes:
        print("No quedan candidatos sin etiquetar.")
        return
    cupo = max(1, n // len(clases_presentes))
    for c in clases_presentes:
        grupo = por_clase[c]
        rng.shuffle(grupo)
        muestra.extend(grupo[:cupo])
    rng.shuffle(muestra)
    muestra = muestra[:n]

    print(f"A etiquetar: {len(muestra)}  (muestreo estratificado por clase;")
    print("             --analizar repondera por poblacion al estimar)")
    print("Teclas:  c=particula real   f=basura/fondo   d=dudoso"
          "   z=deshacer   q=salir\n")

    historial = []
    i = 0
    while i < len(muestra):
        m = muestra[i]
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, m["imagen"]))
        rec, caja_local = recorte(img, m["bbox"]) if img is not None else (None, None)
        if rec is None or rec.size == 0:
            i += 1
            continue

        vista, escala, ox, oy = encajar(rec)
        # Dibuja donde cae la caja propuesta dentro del contexto mostrado.
        lx1, ly1, lx2, ly2 = caja_local
        cv2.rectangle(
            vista,
            (int(lx1 * escala) + ox, int(ly1 * escala) + oy),
            (int(lx2 * escala) + ox, int(ly2 * escala) + oy),
            (0, 200, 255), 1,
        )

        panel = np.full((400, 340, 3), 20, np.uint8)
        panel[:340] = vista
        cv2.putText(panel, f"{i+1}/{len(muestra)}   pred={m['clase_pred']}",
                    (8, 364), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (230, 230, 230), 1)
        cv2.putText(panel, f"conf={m['confianza']:.2f}   iou_max={m.get('iou_max', 0):.2f}",
                    (8, 386), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (230, 230, 230), 1)

        cv2.imshow("auditar FP", panel)
        k = cv2.waitKey(0) & 0xFF

        if k == ord('q'):
            break
        if k == ord('z'):
            if historial:
                etiquetas.pop(historial.pop(), None)
                i = max(0, i - 1)
            continue
        if k in (ord('c'), ord('f'), ord('d')):
            etiquetas[clave(m)] = {'c': 'celula', 'f': 'basura',
                                   'd': 'dudoso'}[chr(k)]
            historial.append(clave(m))
            i += 1

    cv2.destroyAllWindows()
    with open(ETIQUETAS, "w") as f:
        json.dump(etiquetas, f, indent=2)

    conteo = Counter(etiquetas.values())
    print(f"\nGuardado: {ETIQUETAS}  (total {len(etiquetas)})")
    for k2, v in conteo.items():
        print(f"  {k2:8}{v:6}")
    print("\nSiguiente: python auditar_fp.py --analizar")


# =======================================================
# 3 — analizar
# =======================================================
def analizar():
    with open(CANDIDATOS) as f:
        datos = json.load(f)
    with open(ETIQUETAS) as f:
        etiquetas = json.load(f)

    falsos = datos["falsos"]
    cubetas = Counter(datos["cubetas"])
    poblacion = Counter(datos["poblacion_huerfanos"])
    n_huerfanos = sum(poblacion.values())
    tp = cubetas["tp"]
    fp_total = sum(v for k, v in cubetas.items() if k != "tp")

    indice = {clave(m): m for m in falsos}
    # [celula, basura, dudoso] por clase predicha
    por_clase = defaultdict(lambda: [0, 0, 0])
    for k, v in etiquetas.items():
        m = indice.get(k)
        if m is None:
            continue
        col = {"celula": 0, "basura": 1, "dudoso": 2}[v]
        por_clase[m["clase_pred"]][col] += 1

    decididos = sum(c[0] + c[1] for c in por_clase.values())
    dudosos = sum(c[2] for c in por_clase.values())
    if decididos == 0:
        print("Sin etiquetas suficientes sobre esta recoleccion.")
        return

    print("=== COMPOSICION DE LAS DETECCIONES ===")
    print(f"  Imagenes:                      {datos['imagenes']}")
    print(f"  Aciertos:                      {tp:6}")
    print(f"  FP clase equivocada:           {cubetas['fp_clase']:6}")
    print(f"  FP duplicado:                  {cubetas['fp_duplicado']:6}")
    print(f"  FP geometria:                  {cubetas['fp_geometria']:6}")
    print(f"  FP huerfano:                   {cubetas['fp_huerfano']:6}")
    print(f"  Recall:                        {datos['gt_emparejadas']/max(1,datos['gt_total']):.4f}")
    print(f"  Precision estricta:            {tp/max(1,tp+fp_total):.4f}")

    print("\n=== HUERFANOS ETIQUETADOS, POR CLASE PREDICHA ===")
    print(f"  {'clase':10}{'% celula':>10}{'n dec':>7}{'dud':>5}{'poblacion':>11}{'peso':>8}")
    sin_muestra = []
    frac = frac_min = frac_max = 0.0
    cubierta = 0
    for c in CLASES_8:
        N = poblacion.get(c, 0)
        if N == 0:
            continue
        cel, bas, dud = por_clase[c]
        dec = cel + bas
        if dec == 0:
            sin_muestra.append(c)
            continue
        peso = N / n_huerfanos
        p = cel / dec
        # Cotas segun como caigan los dudosos de esa clase.
        p_min = cel / (dec + dud) if dec + dud else 0.0
        p_max = (cel + dud) / (dec + dud) if dec + dud else 0.0
        frac += peso * p
        frac_min += peso * p_min
        frac_max += peso * p_max
        cubierta += peso
        print(f"  {c:10}{p:>10.1%}{dec:>7}{dud:>5}{N:>11}{peso:>8.2f}")

    if sin_muestra:
        print(f"\n  Sin etiquetas: {', '.join(sin_muestra)}"
              f"  (cubren {1-cubierta:.0%} de la poblacion de huerfanos)")
        print("  La estimacion se renormaliza sobre lo cubierto y por tanto")
        print("  supone que esas clases se comportan como el promedio.")
        if cubierta > 0:
            frac /= cubierta
            frac_min /= cubierta
            frac_max /= cubierta

    print(f"\n=== FRACCION DE HUERFANOS QUE SON CELULAS REALES ===")
    print(f"  Estimacion reponderada: {frac:.1%}")
    print(f"  Cotas por dudosos:      [{frac_min:.1%}, {frac_max:.1%}]   (dudosos={dudosos})")
    print(f"  n decidido = {decididos} sobre poblacion de {n_huerfanos} huerfanos")

    # Precision corregida: solo los huerfanos-celula se reclasifican como
    # aciertos. Duplicados, geometria y clase equivocada siguen siendo errores
    # del sistema, no lagunas del dataset.
    def corregida(f):
        tp_c = tp + n_huerfanos * f
        fp_c = fp_total - n_huerfanos * f
        return tp_c / max(1e-9, tp_c + fp_c)

    print("\n=== PRECISION ===")
    print(f"  Estricta contra XML:     {tp/max(1,tp+fp_total):.4f}")
    print(f"  Corregida (estimacion):  {corregida(frac):.4f}"
          f"   rango [{corregida(frac_min):.4f}, {corregida(frac_max):.4f}]")
    print("\n  Reportala como estimacion sobre muestra estratificada y")
    print(f"  reponderada, con n={decididos}, no como medicion exacta.")

    print("\n=== LECTURA ===")
    peso_geom = cubetas["fp_geometria"] / max(1, fp_total)
    peso_dup = cubetas["fp_duplicado"] / max(1, fp_total)
    peso_hue = cubetas["fp_huerfano"] / max(1, fp_total)
    if peso_geom > 0.25:
        print(f"  El {peso_geom:.0%} de los FP roza una anotacion sin alcanzar el")
        print("  umbral: es geometria del proponedor (EXPANSION, fusion), no")
        print("  clasificacion. Se ataca en propuestas.py, no reentrenando.")
    if peso_dup > 0.15:
        print(f"  El {peso_dup:.0%} son duplicados sobre particulas ya detectadas:")
        print("  el NMS de salida se esta quedando corto.")
    if peso_hue > 0.5:
        if frac >= 0.7:
            print("  Los huerfanos dominan y en su mayoria son celulas reales:")
            print("  el dataset anota parcialmente. Recall es la metrica honesta.")
        elif frac <= 0.4:
            print("  Los huerfanos dominan y en su mayoria son basura: la clase")
            print("  'fondo' no representa lo que emite el proponedor. Hay que")
            print("  ampliarla con negativos duros salidos de esta recoleccion.")
        else:
            print("  Mixto: ampliar 'fondo' Y documentar la anotacion parcial.")


# =======================================================
# 4 — recall de la etapa 1 (cota superior del pipeline)
# =======================================================
def recall_etapa1(limite, umbral_iou):
    """Cuantas anotaciones tienen al menos una propuesta que las cubre, SIN
    pasar por el ViT. Ningun ajuste de la etapa 2 puede superar este numero."""
    from propuestas import proponer

    with open(PARTICION) as f:
        nombres = json.load(f)["test"][:limite]

    total = cubiertas = propuestas_total = 0
    por_clase = defaultdict(lambda: [0, 0])

    for i, nombre in enumerate(nombres, 1):
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, nombre + ".jpg"))
        if img is None:
            continue
        gt = cargar_gt(os.path.join(CARPETA_ANOTACIONES, nombre + ".xml"))
        cajas, _ = proponer(img)   # proponer devuelve (cajas, binaria)
        propuestas_total += len(cajas)

        for o in gt:
            total += 1
            c = o.get("clase", "?")
            por_clase[c][1] += 1
            if any(iou(b, o["bbox"]) >= umbral_iou for b in cajas):
                cubiertas += 1
                por_clase[c][0] += 1

        if i % 20 == 0:
            print(f"  {i}/{len(nombres)}")

    print(f"\n=== RECALL DE LA ETAPA 1 (IoU>={umbral_iou}) ===")
    print(f"  Imagenes:              {len(nombres)}")
    print(f"  Propuestas emitidas:   {propuestas_total}  ({propuestas_total/max(1,len(nombres)):.1f}/imagen)")
    print(f"  Anotaciones:           {total}")
    print(f"  Cubiertas:             {cubiertas}")
    print(f"  Recall etapa 1:        {cubiertas/max(1,total):.4f}  <- cota superior del pipeline")
    print("\n  Por clase:")
    for c, (ok, tot) in sorted(por_clase.items(), key=lambda x: -x[1][1]):
        print(f"    {c:10}{ok/max(1,tot):>8.1%}{tot:>7}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolectar", action="store_true")
    ap.add_argument("--etiquetar", type=int, default=None)
    ap.add_argument("--analizar", action="store_true")
    ap.add_argument("--recall-etapa1", dest="recall1", action="store_true")
    ap.add_argument("--limite", type=int, default=100)
    ap.add_argument("--conf", type=float, default=0.80)
    ap.add_argument("--iou", type=float, default=0.5)
    # El mismo NMS que sirve la API: la auditoria tiene que medir ese sistema.
    ap.add_argument("--nms", type=float, default=IOU_NMS)
    args = ap.parse_args()

    if args.recolectar:
        recolectar(args.limite, args.conf, args.iou, args.nms)
    elif args.etiquetar:
        etiquetar(args.etiquetar)
    elif args.analizar:
        analizar()
    elif args.recall1:
        recall_etapa1(args.limite, args.iou)
    else:
        print("Indica --recolectar, --etiquetar N, --analizar o --recall-etapa1")


if __name__ == "__main__":
    main()