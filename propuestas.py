"""
propuestas.py — Etapa 1 del detector de particulas (OpenCV puro). Version 3.

Cambios respecto a v2:
  - CORRECCION: la regla de contencion del NMS suprimia propuestas pequenas y
    bien ajustadas cuando caian dentro de la caja de un componente conexo
    grande (una aglomeracion entera). Ahora la contencion solo aplica entre
    cajas de escala comparable (factor < ESCALA_CONTENCION).
  - Nuevo modo --calibrar: mide el desajuste sistematico entre las propuestas
    y las cajas anotadas (razon de ancho, de alto, y desplazamiento del
    centro). Sirve para fijar EXPANSION con evidencia y no a ojo.
  - Nuevo parametro EXPANSION: dilata o contrae todas las cajas propuestas
    alrededor de su centro. 1.0 = sin cambio.

Orden de trabajo sugerido:
    python propuestas.py --calibrar 150     -> leer la razon mediana
    (ajustar EXPANSION en este archivo)
    python propuestas.py --lote 150         -> verificar que subio el recall

Uso:
    python propuestas.py --imagen nh00019
    python propuestas.py --buscar cast
    python propuestas.py --lote 150
    python propuestas.py --calibrar 150
"""

import argparse
import os
import random
import json
import statistics
import xml.etree.ElementTree as ET

import cv2
import numpy as np

# -------------------------------------------------------
# Rutas
# -------------------------------------------------------
CARPETA_IMAGENES = 'dataset/images'
CARPETA_ANOTACIONES = 'dataset/annotations'

CLASES = ["eryth", "leuko", "mycete", "epith", "epithn", "cast", "cryst"]

# -------------------------------------------------------
# Parametros de propuesta — calibrables
# -------------------------------------------------------
CLAHE_CLIP = 2.0
CLAHE_TILE = 8

# Expansion de las cajas propuestas alrededor de su centro.
# Fijar con --calibrar. 1.0 = sin cambio, 1.25 = 25% mas grande.
EXPANSION = 1.25

AREA_MIN = 70
AREA_MAX = 60000
LADO_MIN = 8
LADO_MAX = 400
RELACION_ASPECTO_MAX = 10.0

MSER_AREA_MAX = 20000
MSER_DELTA = 6
MSER_MAX_VARIATION = 0.25

DIST_PICO_MIN = 3.5
VENTANA_PICO = 11

# Fusion
NMS_IOU = 0.55
CONTENCION_MAX = 0.80
# Solo se suprime por contencion si la caja aceptada NO es mucho mas grande
# que la candidata. Sin esto, la caja de una aglomeracion entera elimina
# todas las propuestas individuales que contiene.
ESCALA_CONTENCION = 2.5

IOU_LAXO = 0.3


# =======================================================
# Utilidades
# =======================================================
def cargar_gt(ruta_xml):
    arbol = ET.parse(ruta_xml)
    raiz = arbol.getroot()
    objetos = []
    for obj in raiz.findall("object"):
        b = obj.find("bndbox")
        objetos.append({
            "clase": obj.find("name").text,
            "bbox": [
                int(b.find("xmin").text),
                int(b.find("ymin").text),
                int(b.find("xmax").text),
                int(b.find("ymax").text),
            ],
        })
    return objetos


def iou(a, b):
    xa = max(a[0], b[0])
    ya = max(a[1], b[1])
    xb = min(a[2], b[2])
    yb = min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def area(c):
    return max(1, (c[2] - c[0]) * (c[3] - c[1]))


def fraccion_contenida(a, b):
    xa = max(a[0], b[0])
    ya = max(a[1], b[1])
    xb = min(a[2], b[2])
    yb = min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / float(area(a))


def caja_valida(w, h, area_max=AREA_MAX):
    a = w * h
    if a < AREA_MIN or a > area_max:
        return False
    if w < LADO_MIN or h < LADO_MIN:
        return False
    if w > LADO_MAX or h > LADO_MAX:
        return False
    if max(w, h) / max(1, min(w, h)) > RELACION_ASPECTO_MAX:
        return False
    return True


def expandir(caja, factor, ancho_img, alto_img):
    if factor == 1.0:
        return caja
    x1, y1, x2, y2 = caja
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1) * factor / 2.0
    h = (y2 - y1) * factor / 2.0
    return [
        max(0, int(round(cx - w))),
        max(0, int(round(cy - h))),
        min(ancho_img, int(round(cx + w))),
        min(alto_img, int(round(cy + h))),
    ]


# =======================================================
# Segmentacion
# =======================================================
def binarizar(img_bgr):
    gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP,
                            tileGridSize=(CLAHE_TILE, CLAHE_TILE))
    realzada = clahe.apply(gris)

    suavizada = cv2.GaussianBlur(realzada, (5, 5), 0)
    _, binaria = cv2.threshold(suavizada, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if np.count_nonzero(binaria) > 0.5 * binaria.size:
        binaria = cv2.bitwise_not(binaria)

    nucleo = np.ones((3, 3), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, nucleo, iterations=1)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, nucleo, iterations=2)

    return realzada, binaria


def propuestas_componentes(binaria):
    n, _, stats, _ = cv2.connectedComponentsWithStats(binaria, 8)
    cajas = []
    for i in range(1, n):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if caja_valida(w, h):
            cajas.append([x, y, x + w, y + h])
    return cajas


def propuestas_watershed(img_bgr, binaria):
    dist = cv2.distanceTransform(binaria, cv2.DIST_L2, 5)

    nucleo_pico = np.ones((VENTANA_PICO, VENTANA_PICO), np.uint8)
    dilatada = cv2.dilate(dist, nucleo_pico)
    picos = ((dist >= dilatada - 1e-5) & (dist > DIST_PICO_MIN))
    picos = picos.astype(np.uint8) * 255

    if np.count_nonzero(picos) == 0:
        return []

    frente = cv2.dilate(picos, np.ones((3, 3), np.uint8), iterations=1)
    fondo = cv2.dilate(binaria, np.ones((3, 3), np.uint8), iterations=3)
    desconocido = cv2.subtract(fondo, frente)

    n_marcas, marcadores = cv2.connectedComponents(frente)
    marcadores = marcadores + 1
    marcadores[desconocido == 255] = 0
    marcadores = cv2.watershed(img_bgr.copy(), marcadores)

    cajas = []
    for etiqueta in range(2, n_marcas + 1):
        mascara = ((marcadores == etiqueta) & (binaria > 0)).astype(np.uint8)
        if np.count_nonzero(mascara) == 0:
            continue
        x, y, w, h = cv2.boundingRect(mascara)
        if caja_valida(w, h):
            cajas.append([x, y, x + w, y + h])
    return cajas


def propuestas_mser(gris_realzada):
    mser = cv2.MSER_create()
    mser.setDelta(MSER_DELTA)
    mser.setMinArea(AREA_MIN)
    mser.setMaxArea(MSER_AREA_MAX)
    try:
        mser.setMaxVariation(MSER_MAX_VARIATION)
    except AttributeError:
        pass

    regiones, _ = mser.detectRegions(gris_realzada)
    cajas = []
    for region in regiones:
        x, y, w, h = cv2.boundingRect(region.reshape(-1, 1, 2))
        if caja_valida(w, h, area_max=MSER_AREA_MAX):
            cajas.append([x, y, x + w, y + h])
    return cajas


# =======================================================
# Fusion
# =======================================================
def fusionar(*grupos):
    """
    NMS por grupos en orden de prioridad.

    La contencion solo suprime entre cajas de escala comparable. Una caja
    pequena dentro de una caja mucho mayor (tipicamente la de una
    aglomeracion completa) se conserva: son propuestas de niveles distintos
    y ambas son legitimas.
    """
    finales = []
    for grupo in grupos:
        for caja in grupo:
            area_c = area(caja)
            duplicada = False
            for aceptada in finales:
                if iou(caja, aceptada) > NMS_IOU:
                    duplicada = True
                    break
                if (area(aceptada) <= ESCALA_CONTENCION * area_c
                        and fraccion_contenida(caja, aceptada) > CONTENCION_MAX):
                    duplicada = True
                    break
            if not duplicada:
                finales.append(caja)
    return finales


def proponer(img_bgr):
    alto, ancho = img_bgr.shape[:2]
    realzada, binaria = binarizar(img_bgr)

    ws = propuestas_watershed(img_bgr, binaria)
    ms = propuestas_mser(realzada)
    cc = propuestas_componentes(binaria)

    ws = [expandir(c, EXPANSION, ancho, alto) for c in ws]
    ms = [expandir(c, EXPANSION, ancho, alto) for c in ms]
    cc = [expandir(c, EXPANSION, ancho, alto) for c in cc]

    return fusionar(ws, ms, cc), binaria


# =======================================================
# Evaluacion
# =======================================================
def emparejar(propuestas, gt, umbral_iou):
    usadas = set()
    cubiertas = []
    for objeto in gt:
        mejor_iou = 0.0
        mejor_idx = -1
        for i, prop in enumerate(propuestas):
            if i in usadas:
                continue
            v = iou(objeto["bbox"], prop)
            if v > mejor_iou:
                mejor_iou = v
                mejor_idx = i
        if mejor_iou >= umbral_iou:
            usadas.add(mejor_idx)
            cubiertas.append(True)
        else:
            cubiertas.append(False)
    return cubiertas


def mejor_propuesta(propuestas, caja_gt):
    """Devuelve (mejor_iou, caja) sin exclusividad. Para calibracion."""
    mejor_iou = 0.0
    mejor = None
    for prop in propuestas:
        v = iou(caja_gt, prop)
        if v > mejor_iou:
            mejor_iou = v
            mejor = prop
    return mejor_iou, mejor


def procesar_imagen(nombre, umbral_iou):
    ruta_img = os.path.join(CARPETA_IMAGENES, nombre + ".jpg")
    ruta_xml = os.path.join(CARPETA_ANOTACIONES, nombre + ".xml")

    img = cv2.imread(ruta_img)
    if img is None:
        return None

    gt = cargar_gt(ruta_xml)
    propuestas, binaria = proponer(img)

    return {
        "imagen": img,
        "binaria": binaria,
        "gt": gt,
        "propuestas": propuestas,
        "cubiertas": emparejar(propuestas, gt, umbral_iou),
        "cubiertas_laxo": emparejar(propuestas, gt, IOU_LAXO),
    }


def muestrear(n, semilla, split="train"):
    """Muestrea dentro de un split de particion.json.

    Antes listaba dataset/annotations entera, asi que calibrar y medir
    recall tocaban imagenes de test. EXPANSION quedo fijado viendo el
    conjunto de prueba.
    """
    if split and os.path.exists("particion.json"):
        with open("particion.json") as f:
            archivos = sorted(json.load(f)[split])
    else:
        archivos = sorted(f[:-4] for f in os.listdir(CARPETA_ANOTACIONES)
                          if f.endswith(".xml"))
    random.seed(semilla)
    return random.sample(archivos, min(n, len(archivos)))


# =======================================================
# Modos
# =======================================================
def modo_imagen(nombre, umbral_iou):
    r = procesar_imagen(nombre, umbral_iou)
    if r is None:
        print(f"No se pudo leer la imagen {nombre}")
        return

    gt, props = r["gt"], r["propuestas"]
    cub, cub_laxo = r["cubiertas"], r["cubiertas_laxo"]

    print(f"\nImagen: {nombre}   (EXPANSION={EXPANSION})")
    print(f"  Particulas reales (XML): {len(gt)}")
    print(f"  Propuestas generadas:    {len(props)}")
    if gt:
        print(f"  RECALL IoU>={umbral_iou}: {sum(cub)/len(gt):.4f}")
        print(f"  RECALL IoU>={IOU_LAXO}: {sum(cub_laxo)/len(gt):.4f}")

    por_clase = {}
    for objeto, ok, ok_laxo in zip(gt, cub, cub_laxo):
        c = objeto["clase"]
        por_clase.setdefault(c, [0, 0, 0])
        por_clase[c][2] += 1
        if ok:
            por_clase[c][0] += 1
        if ok_laxo:
            por_clase[c][1] += 1

    print(f"\n  {'clase':10}{'estricto':>10}{'laxo':>10}{'total':>8}")
    for c in CLASES:
        if c in por_clase:
            e, l, t = por_clase[c]
            print(f"  {c:10}{e/t:>10.4f}{l/t:>10.4f}{t:>8}")

    vis = r["imagen"].copy()
    for prop in props:
        cv2.rectangle(vis, (prop[0], prop[1]), (prop[2], prop[3]),
                      (255, 160, 0), 1)
    for objeto, ok in zip(gt, cub):
        b = objeto["bbox"]
        color = (0, 200, 0) if ok else (0, 0, 255)
        cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), color, 2)
        if not ok:
            cv2.putText(vis, objeto["clase"], (b[0], max(0, b[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    cv2.imwrite("propuestas_vis.png", vis)
    cv2.imwrite("propuestas_binaria.png", r["binaria"])
    print("\n  Guardado: propuestas_vis.png / propuestas_binaria.png")


def modo_buscar(clase, umbral_iou, minimo=3):
    archivos = sorted(f for f in os.listdir(CARPETA_ANOTACIONES)
                      if f.endswith(".xml"))
    for archivo in archivos:
        gt = cargar_gt(os.path.join(CARPETA_ANOTACIONES, archivo))
        if sum(1 for o in gt if o["clase"] == clase) >= minimo:
            print(f"Imagen con instancias de '{clase}': {archivo[:-4]}")
            modo_imagen(archivo[:-4], umbral_iou)
            return
    print(f"No se encontro imagen con al menos {minimo} de '{clase}'")


def modo_lote(n, umbral_iou, semilla, split):
    muestra = muestrear(n, semilla, split)
    total_gt = total_cub = total_laxo = total_props = procesadas = 0
    por_clase = {c: [0, 0, 0] for c in CLASES}

    print(f"Procesando {len(muestra)} imagenes   (split={split}, EXPANSION={EXPANSION})\n")

    for i, nombre in enumerate(muestra, 1):
        r = procesar_imagen(nombre, umbral_iou)
        if r is None:
            continue
        procesadas += 1
        total_gt += len(r["gt"])
        total_cub += sum(r["cubiertas"])
        total_laxo += sum(r["cubiertas_laxo"])
        total_props += len(r["propuestas"])
        for objeto, ok, ok_laxo in zip(r["gt"], r["cubiertas"],
                                       r["cubiertas_laxo"]):
            c = objeto["clase"]
            if c in por_clase:
                por_clase[c][2] += 1
                if ok:
                    por_clase[c][0] += 1
                if ok_laxo:
                    por_clase[c][1] += 1
        if i % 25 == 0:
            print(f"  {i}/{len(muestra)}...")

    print("\n=== RESULTADO AGREGADO ===")
    print(f"  Imagenes procesadas:     {procesadas}")
    print(f"  Particulas reales:       {total_gt}")
    print(f"  Propuestas generadas:    {total_props}")
    print(f"  Propuestas por imagen:   {total_props/max(1,procesadas):.1f}")
    print(f"  Razon propuestas/reales: {total_props/max(1,total_gt):.2f}")
    print(f"  RECALL estricto (IoU>={umbral_iou}): {total_cub/max(1,total_gt):.4f}")
    print(f"  RECALL laxo     (IoU>={IOU_LAXO}): {total_laxo/max(1,total_gt):.4f}")

    print("\n=== RECALL POR CLASE ===")
    print(f"  {'clase':10}{'estricto':>10}{'laxo':>10}{'total':>8}")
    for c in CLASES:
        e, l, t = por_clase[c]
        if t > 0:
            print(f"  {c:10}{e/t:>10.4f}{l/t:>10.4f}{t:>8}")
        else:
            print(f"  {c:10}{'--':>10}{'--':>10}{0:>8}")


def modo_calibrar(n, semilla, split):
    """
    Mide el desajuste sistematico entre propuestas y cajas anotadas.

    Para cada caja real se toma la propuesta con mayor IoU (si supera 0.2) y
    se registran la razon de ancho, la razon de alto y el desplazamiento del
    centro en fracciones del lado de la caja real.

    Interpretacion:
      razon < 1  -> las propuestas salen encogidas: subir EXPANSION a 1/razon
      razon ~ 1 y IoU bajo -> el problema es de centrado, no de tamano
    """
    muestra = muestrear(n, semilla, split)
    razones_w, razones_h, desp = [], [], []
    por_clase = {c: [] for c in CLASES}
    ious = []
    sin_pareja = 0
    total = 0

    print(f"Calibrando sobre {len(muestra)} imagenes   (split={split}, EXPANSION={EXPANSION})\n")

    for i, nombre in enumerate(muestra, 1):
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, nombre + ".jpg"))
        if img is None:
            continue
        gt = cargar_gt(os.path.join(CARPETA_ANOTACIONES, nombre + ".xml"))
        props, _ = proponer(img)

        for objeto in gt:
            total += 1
            b = objeto["bbox"]
            mejor_iou, mejor = mejor_propuesta(props, b)
            if mejor is None or mejor_iou < 0.2:
                sin_pareja += 1
                continue
            gw = max(1, b[2] - b[0])
            gh = max(1, b[3] - b[1])
            pw = mejor[2] - mejor[0]
            ph = mejor[3] - mejor[1]
            razones_w.append(pw / gw)
            razones_h.append(ph / gh)
            ious.append(mejor_iou)
            dx = abs(((mejor[0] + mejor[2]) - (b[0] + b[2])) / 2.0) / gw
            dy = abs(((mejor[1] + mejor[3]) - (b[1] + b[3])) / 2.0) / gh
            desp.append((dx + dy) / 2.0)
            c = objeto["clase"]
            if c in por_clase:
                por_clase[c].append((pw / gw + ph / gh) / 2.0)

        if i % 25 == 0:
            print(f"  {i}/{len(muestra)}...")

    if not razones_w:
        print("\nNo hubo parejas con IoU>=0.2. El problema no es de encuadre.")
        return

    mw = statistics.median(razones_w)
    mh = statistics.median(razones_h)
    escala = (mw + mh) / 2.0

    print("\n=== CALIBRACION ===")
    print(f"  Cajas reales evaluadas:        {total}")
    print(f"  Sin propuesta cercana (<0.2):  {sin_pareja} "
          f"({sin_pareja/max(1,total):.1%})")
    print(f"  IoU mediano de la mejor pareja: {statistics.median(ious):.4f}")
    print(f"  Razon mediana de ancho:         {mw:.4f}")
    print(f"  Razon mediana de alto:          {mh:.4f}")
    print(f"  Desplazamiento mediano centro:  {statistics.median(desp):.4f} "
          f"(fraccion del lado)")
    print(f"\n  EXPANSION sugerida: {EXPANSION / escala:.3f}")

    print("\n=== RAZON DE TAMANO POR CLASE ===")
    for c in CLASES:
        vals = por_clase[c]
        if vals:
            print(f"  {c:10}{statistics.median(vals):>10.4f}{len(vals):>8}")
        else:
            print(f"  {c:10}{'--':>10}{0:>8}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagen", type=str, default=None)
    ap.add_argument("--buscar", type=str, default=None)
    ap.add_argument("--lote", type=int, default=None)
    ap.add_argument("--calibrar", type=int, default=None)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", type=str, default="train",choices=["train", "val", "test"])
    args = ap.parse_args()

    if args.imagen:
        modo_imagen(args.imagen, args.iou)
    elif args.buscar:
        modo_buscar(args.buscar, args.iou)
    elif args.calibrar:
        modo_calibrar(args.calibrar, args.seed, args.split)
    elif args.lote:
        modo_lote(args.lote, args.iou, args.seed, args.split)
    else:
        print("Indica --imagen NOMBRE, --buscar CLASE, --lote N o --calibrar N")


if __name__ == "__main__":
    main()