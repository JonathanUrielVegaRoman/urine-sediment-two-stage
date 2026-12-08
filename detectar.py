"""
detectar.py — Detector completo: OpenCV propone, ViT clasifica. Version 2.

Novedad principal: CORRECCION DE PRIORES.

El entrenamiento usa WeightedRandomSampler, que presenta las 8 clases como
equiprobables. El modelo aprende entonces un prior uniforme, pero los datos
reales no lo son: eryth es ~40% de las particulas y epithn ~1.2%. Al aplicar
ese modelo sobre imagenes reales, las clases raras se sobrepredicen de forma
masiva — se veia en los falsos positivos repartidos casi uniformemente entre
cast, epithn, epith, mycete y cryst.

La correccion es Bayes directo: si el modelo aprendio con prior uniforme,
para recuperar la probabilidad posterior real basta sumar log(prior_real) a
los logits antes del softmax.

    P(clase|x) ∝ P(x|clase) · P(clase)

Los priores se calculan del split de entrenamiento de
dataset_particulas_filtrado.json. Se puede desactivar con --sin-priores para
comparar.

Uso:
    python detectar.py --imagen nh00019
    python detectar.py --evaluar --limite 100
    python detectar.py --evaluar --limite 100 --sin-priores   # comparar
    python detectar.py --evaluar --limite 100 --conf 0.5
"""

import argparse
import json
import os
from collections import defaultdict, Counter

import cv2
import numpy as np
import torch
from PIL import Image

from propuestas import proponer, cargar_gt, iou, fraccion_contenida, CARPETA_IMAGENES, CARPETA_ANOTACIONES
from train_8clases import (
    construir_modelo, transform_val, CLASES_8, NUM_CLASES, SALIDA, DATASET,
)

PARTICION = "particion.json"
IDX_FONDO = CLASES_8.index("fondo")

UMBRAL_CONF = 0.80
# NMS: una caja se descarta si su IoU con otra mas segura supera IOU_NMS, o
# si una de las dos queda contenida en la otra mas alla de CONTENCION_NMS.
# Antes 0.30 / 0.70. Con 0.20 / 0.50 (evaluar_conteo.py, val, conf 0.80) los
# duplicados sobre una misma particula anotada bajan de 172 a 42 a cambio de
# 67 aciertos (1.3%), y las huerfanas que se suprimen son fragmentos: de las
# etiquetadas a ciegas, 19 fragmentos, 1 completa y 1 fondo.
IOU_NMS = 0.20
CONTENCION_NMS = 0.50
LOTE = 64

COLORES_BGR = {
    "eryth": (60, 60, 220), "leuko": (220, 120, 60), "mycete": (180, 60, 180),
    "epith": (60, 180, 60), "epithn": (180, 200, 60), "cast": (60, 180, 220),
    "cryst": (60, 140, 255),
}


def calcular_priores(device):
    """log(prior) por clase, a partir del split de entrenamiento."""
    with open(DATASET) as f:
        datos = json.load(f)
    conteo = Counter(m["etiqueta"] for m in datos["train"])
    total = sum(conteo.values())
    priores = np.array([max(conteo.get(i, 1), 1) / total
                        for i in range(NUM_CLASES)])
    print("\nPriores del entrenamiento:")
    for c, p in zip(CLASES_8, priores):
        print(f"  {c:10}{p:>9.4f}")
    return torch.tensor(np.log(priores), dtype=torch.float32, device=device)


# =======================================================
# Detector
# =======================================================
def clasificar(img_rgb, cajas, model, device, log_priores):
    resultados = []
    buffer = []

    def vaciar():
        if not buffer:
            return
        lote = torch.stack(buffer).to(device)
        with torch.no_grad():
            logits = model(lote)
            if log_priores is not None:
                logits = logits + log_priores
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
        resultados.extend(zip(pred.cpu().tolist(), conf.cpu().tolist()))
        buffer.clear()

    for caja in cajas:
        x1, y1, x2, y2 = caja
        rec = img_rgb[max(0, y1):y2, max(0, x1):x2]
        if rec.size == 0:
            resultados.append((IDX_FONDO, 1.0))
            continue
        buffer.append(transform_val(Image.fromarray(
            cv2.resize(rec, (224, 224)))))
        if len(buffer) >= LOTE:
            vaciar()
    vaciar()
    return resultados


def nms(detecciones, umbral_iou):
    """
    Supresion no maxima con criterio de contencion.

    El IoU solo no basta: una caja pequena dentro de una grande da IoU bajo
    porque la union crece, asi que sobrevive aunque este solapada del todo.
    En las propuestas eso era deseable (fragmentos y componente completo
    conviven); en la salida final produce conteos inflados.
    """
    finales = []
    for d in sorted(detecciones, key=lambda x: -x["confianza"]):
        descartar = False
        for f in finales:
            if iou(d["bbox"], f["bbox"]) > umbral_iou:
                descartar = True
                break
            if (fraccion_contenida(d["bbox"], f["bbox"]) > CONTENCION_NMS
                    or fraccion_contenida(f["bbox"], d["bbox"]) > CONTENCION_NMS):
                descartar = True
                break
        if not descartar:
            finales.append(d)
    return finales


def detectar(img_bgr, model, device, log_priores,
             umbral_conf=UMBRAL_CONF, umbral_nms=IOU_NMS):
    """Pipeline completo. Es la funcion que api.py debe llamar."""
    cajas, _ = proponer(img_bgr)
    if not cajas:
        return []

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    predicciones = clasificar(img_rgb, cajas, model, device, log_priores)

    crudas = []
    for caja, (idx, conf) in zip(cajas, predicciones):
        if idx == IDX_FONDO or conf < umbral_conf:
            continue
        crudas.append({"bbox": caja, "clase": CLASES_8[idx],
                       "confianza": float(conf)})
    # Redondear solo despues del NMS: con 4 decimales muchas confianzas empatan
    # en 1.0 y el NMS conservaria la primera propuesta en vez de la mas segura.
    finales = nms(crudas, umbral_nms)
    for d in finales:
        d["confianza"] = round(d["confianza"], 4)
    return finales


# =======================================================
# Evaluacion
# =======================================================
def evaluar(model, device, log_priores, nombres, umbral_conf, umbral_nms,
            umbral_iou):
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    fp_mala_clase = 0     # cae sobre una particula anotada, clase equivocada
    fp_sin_anotacion = 0  # no hay nada anotado ahi

    for i, nombre in enumerate(nombres, 1):
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, nombre + ".jpg"))
        if img is None:
            continue
        gt = cargar_gt(os.path.join(CARPETA_ANOTACIONES, nombre + ".xml"))
        dets = detectar(img, model, device, log_priores, umbral_conf,
                        umbral_nms)

        emparejadas = set()
        for d in sorted(dets, key=lambda x: -x["confianza"]):
            mejor, mejor_iou = None, 0.0
            for j, objeto in enumerate(gt):
                if j in emparejadas or objeto["clase"] != d["clase"]:
                    continue
                v = iou(d["bbox"], objeto["bbox"])
                if v > mejor_iou:
                    mejor_iou, mejor = v, j
            if mejor is not None and mejor_iou >= umbral_iou:
                emparejadas.add(mejor)
                tp[d["clase"]] += 1
            else:
                fp[d["clase"]] += 1
                # ¿cae sobre alguna anotacion, aunque sea de otra clase?
                if any(iou(d["bbox"], o["bbox"]) >= umbral_iou for o in gt):
                    fp_mala_clase += 1
                else:
                    fp_sin_anotacion += 1

        for j, objeto in enumerate(gt):
            if j not in emparejadas:
                fn[objeto["clase"]] += 1

        if i % 25 == 0:
            print(f"  {i}/{len(nombres)} imagenes...")

    clases = [c for c in CLASES_8 if c != "fondo"]
    print(f"\n=== DETECCION END-TO-END (IoU>={umbral_iou}, "
          f"conf>={umbral_conf}, priores={'no' if log_priores is None else 'si'}) ===")
    print(f"  {'clase':10}{'precision':>11}{'recall':>10}{'F1':>10}"
          f"{'TP':>7}{'FP':>7}{'FN':>7}")

    f1s = []
    for c in clases:
        p = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        r = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        f1s.append(f1)
        print(f"  {c:10}{p:>11.4f}{r:>10.4f}{f1:>10.4f}"
              f"{tp[c]:>7}{fp[c]:>7}{fn[c]:>7}")

    TP = sum(tp.values()); FP = sum(fp.values()); FN = sum(fn.values())
    P = TP / (TP + FP) if (TP + FP) else 0.0
    R = TP / (TP + FN) if (TP + FN) else 0.0
    print(f"\n  GLOBAL     precision {P:.4f}   recall {R:.4f}   "
          f"F1 {2*P*R/(P+R) if (P+R) else 0:.4f}")
    print(f"  F1-macro:  {sum(f1s)/len(clases):.4f}")
    print(f"  TP={TP}  FP={FP}  FN={FN}")

    print("\n=== DE QUE TIPO SON LOS FALSOS POSITIVOS ===")
    print(f"  Sobre particula anotada, clase equivocada: {fp_mala_clase}"
          f"  ({fp_mala_clase/max(1,FP):.1%})")
    print("    -> error real de clasificacion, atribuible al modelo")
    print(f"  Sin ninguna anotacion cerca:               {fp_sin_anotacion}"
          f"  ({fp_sin_anotacion/max(1,FP):.1%})")
    print("    -> mezcla de basura y celulas que el dataset no anoto")


# =======================================================
# Modos
# =======================================================
def modo_imagen(nombre, model, device, log_priores, umbral_conf, umbral_nms):
    img = cv2.imread(os.path.join(CARPETA_IMAGENES, nombre + ".jpg"))
    if img is None:
        print(f"No se pudo leer {nombre}")
        return

    dets = detectar(img, model, device, log_priores, umbral_conf, umbral_nms)
    conteos = defaultdict(int)
    for d in dets:
        conteos[d["clase"]] += 1

    reales = defaultdict(int)
    ruta_xml = os.path.join(CARPETA_ANOTACIONES, nombre + ".xml")
    if os.path.exists(ruta_xml):
        for o in cargar_gt(ruta_xml):
            reales[o["clase"]] += 1

    print(f"\nImagen: {nombre}")
    print(f"  {'clase':10}{'detectadas':>12}{'anotadas':>10}")
    for c in CLASES_8:
        if c != "fondo" and (conteos[c] or reales[c]):
            print(f"  {c:10}{conteos[c]:>12}{reales[c]:>10}")
    print(f"  {'TOTAL':10}{len(dets):>12}{sum(reales.values()):>10}")

    vis = img.copy()
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        color = COLORES_BGR.get(d["clase"], (255, 255, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, f"{d['clase'][:5]} {round(d['confianza']*100)}",
                    (x1, max(0, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    color, 1, cv2.LINE_AA)
    cv2.imwrite("deteccion.png", vis)
    print("\n  Guardado: deteccion.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagen", type=str, default=None)
    ap.add_argument("--evaluar", action="store_true")
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--conf", type=float, default=UMBRAL_CONF)
    ap.add_argument("--nms", type=float, default=IOU_NMS)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--sin-priores", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")
    model = construir_modelo(device)
    model.load_state_dict(torch.load(SALIDA, map_location=device))
    model.eval()
    print(f"Modelo: {SALIDA}")

    log_priores = None if args.sin_priores else calcular_priores(device)

    if args.imagen:
        modo_imagen(args.imagen, model, device, log_priores, args.conf,
                    args.nms)
    elif args.evaluar:
        with open(PARTICION) as f:
            nombres = json.load(f)["test"]
        if args.limite:
            nombres = nombres[:args.limite]
        print(f"\nEvaluando sobre {len(nombres)} imagenes de test\n")
        evaluar(model, device, log_priores, nombres, args.conf, args.nms,
                args.iou)
    else:
        print("Indica --imagen NOMBRE o --evaluar")


if __name__ == "__main__":
    main()