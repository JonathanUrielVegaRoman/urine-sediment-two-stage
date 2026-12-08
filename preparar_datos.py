"""
preparar_datos.py — Etapa 2a: partición reproducible + minería de negativos.

Produce dos archivos:

  particion.json          reparto train/val/test POR IMAGEN, semilla fija.
                          Reemplaza a dividir_dataset(), que barajaba
                          particulas sueltas sin semilla y sin persistir,
                          metiendo celulas de la misma imagen en train y test.

  dataset_particulas.json las muestras de entrenamiento del ViT a 8 clases:
                          las 7 clases reales tomadas de los <bndbox> del XML,
                          mas la clase 'fondo' minada de propuestas reales de
                          propuestas.py que NO coinciden con ninguna anotacion.

Por que negativos duros y no parches aleatorios: el ViT no necesita aprender
a rechazar cualquier trozo de imagen, necesita rechazar exactamente la basura
que genera este proponedor. Un parche aleatorio es demasiado facil y no
enseña nada util.

Usa el valor de EXPANSION que tengas fijado en propuestas.py.

Uso:
    python preparar_datos.py                      # por defecto
    python preparar_datos.py --frac-mineria 0.5   # mas negativos
    python preparar_datos.py --max-fondo 12
"""

import argparse
import json
import os
import random
import time

import cv2
import numpy as np

from propuestas import (
    proponer, cargar_gt, iou,
    CARPETA_IMAGENES, CARPETA_ANOTACIONES, CLASES, EXPANSION,
)

# Clase 8: el fondo va al final para no alterar los indices 0-6 ya existentes
# en src/dataset.py, src/evaluar.py y api.py.
CLASES_8 = CLASES + ["fondo"]
INDICE = {c: i for i, c in enumerate(CLASES_8)}

SEMILLA = 42
FRAC_TRAIN = 0.70
FRAC_VAL = 0.15

# Una propuesta es fondo solo si no roza ninguna caja anotada.
IOU_FONDO_MAX = 0.15

SALIDA_PARTICION = "particion.json"
SALIDA_DATASET = "dataset_particulas.json"
SALIDA_MUESTRA = "fondo_muestra.png"


def listar_imagenes():
    """Nombres (sin extension) con XML y JPG existentes."""
    nombres = []
    for archivo in sorted(os.listdir(CARPETA_ANOTACIONES)):
        if not archivo.endswith(".xml"):
            continue
        nombre = archivo[:-4]
        if os.path.exists(os.path.join(CARPETA_IMAGENES, nombre + ".jpg")):
            nombres.append(nombre)
    return nombres


def particionar(nombres):
    rng = random.Random(SEMILLA)
    barajado = nombres[:]
    rng.shuffle(barajado)
    n = len(barajado)
    c1 = int(n * FRAC_TRAIN)
    c2 = int(n * (FRAC_TRAIN + FRAC_VAL))
    return {
        "train": barajado[:c1],
        "val": barajado[c1:c2],
        "test": barajado[c2:],
    }


def minar_fondo(nombre, max_fondo, rng):
    """
    Devuelve cajas de propuestas que no coinciden con ninguna anotacion.

    Riesgo conocido: si el dataset no anota todas las particulas visibles,
    algunas de estas cajas seran celulas reales sin etiquetar y entraran como
    'fondo'. Por eso el script guarda una hoja de contacto para inspeccion
    visual antes de entrenar.
    """
    ruta_img = os.path.join(CARPETA_IMAGENES, nombre + ".jpg")
    img = cv2.imread(ruta_img)
    if img is None:
        return []

    gt = cargar_gt(os.path.join(CARPETA_ANOTACIONES, nombre + ".xml"))
    cajas_gt = [o["bbox"] for o in gt]
    propuestas, _ = proponer(img)

    negativos = []
    for prop in propuestas:
        if all(iou(prop, g) < IOU_FONDO_MAX for g in cajas_gt):
            negativos.append(prop)

    if len(negativos) > max_fondo:
        negativos = rng.sample(negativos, max_fondo)
    return negativos


def hoja_de_contacto(muestras, n=64, lado=64):
    """Mosaico de recortes de fondo para revisarlos a ojo."""
    if not muestras:
        return
    seleccion = muestras[:n]
    cols = 8
    filas = (len(seleccion) + cols - 1) // cols
    lienzo = np.full((filas * lado, cols * lado, 3), 30, np.uint8)

    for i, m in enumerate(seleccion):
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, m["imagen"]))
        if img is None:
            continue
        x1, y1, x2, y2 = m["bbox"]
        recorte = img[y1:y2, x1:x2]
        if recorte.size == 0:
            continue
        recorte = cv2.resize(recorte, (lado, lado))
        f, c = divmod(i, cols)
        lienzo[f*lado:(f+1)*lado, c*lado:(c+1)*lado] = recorte

    cv2.imwrite(SALIDA_MUESTRA, lienzo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac-mineria", type=float, default=0.30,
                    help="fraccion de imagenes de cada split usada para minar fondo")
    ap.add_argument("--max-fondo", type=int, default=8,
                    help="maximo de recortes de fondo por imagen minada")
    args = ap.parse_args()

    print(f"EXPANSION heredada de propuestas.py: {EXPANSION}\n")

    nombres = listar_imagenes()
    print(f"Imagenes con XML y JPG: {len(nombres)}")

    particion = particionar(nombres)
    with open(SALIDA_PARTICION, "w") as f:
        json.dump(particion, f, indent=2)
    print(f"Particion por imagen guardada en {SALIDA_PARTICION}")
    for split in ("train", "val", "test"):
        print(f"  {split:6} {len(particion[split]):5} imagenes")

    rng = random.Random(SEMILLA)
    dataset = {"train": [], "val": [], "test": []}
    conteo = {c: 0 for c in CLASES_8}
    muestras_fondo_vis = []

    for split in ("train", "val", "test"):
        imagenes = particion[split]

        # 1) Positivos: todas las cajas anotadas
        for nombre in imagenes:
            for objeto in cargar_gt(os.path.join(CARPETA_ANOTACIONES,
                                                 nombre + ".xml")):
                c = objeto["clase"]
                if c not in INDICE:
                    continue
                dataset[split].append({
                    "imagen": nombre + ".jpg",
                    "bbox": objeto["bbox"],
                    "clase": c,
                    "etiqueta": INDICE[c],
                })
                conteo[c] += 1

        # 2) Negativos: minados de un subconjunto
        n_minar = max(1, int(len(imagenes) * args.frac_mineria))
        a_minar = rng.sample(imagenes, n_minar)
        print(f"\nMinando fondo en {split}: {n_minar} imagenes")

        t0 = time.time()
        for i, nombre in enumerate(a_minar, 1):
            for caja in minar_fondo(nombre, args.max_fondo, rng):
                muestra = {
                    "imagen": nombre + ".jpg",
                    "bbox": caja,
                    "clase": "fondo",
                    "etiqueta": INDICE["fondo"],
                }
                dataset[split].append(muestra)
                conteo["fondo"] += 1
                if split == "train" and len(muestras_fondo_vis) < 64:
                    muestras_fondo_vis.append(muestra)

            if i % 100 == 0:
                transcurrido = time.time() - t0
                resto = transcurrido / i * (n_minar - i)
                print(f"  {i}/{n_minar}  (~{resto/60:.1f} min restantes)")

    with open(SALIDA_DATASET, "w") as f:
        json.dump(dataset, f)
    print(f"\nDataset guardado en {SALIDA_DATASET}")

    print("\n=== MUESTRAS POR SPLIT ===")
    for split in ("train", "val", "test"):
        print(f"  {split:6} {len(dataset[split]):7}")

    print("\n=== MUESTRAS POR CLASE (total) ===")
    total = sum(conteo.values())
    for c in CLASES_8:
        pct = conteo[c] / max(1, total)
        print(f"  {c:8}{conteo[c]:8}{pct:>8.1%}")

    hoja_de_contacto(muestras_fondo_vis)
    print(f"\nHoja de contacto de recortes 'fondo': {SALIDA_MUESTRA}")
    print("REVISALA antes de entrenar: si ves celulas claras ahi dentro,")
    print("el dataset tiene particulas sin anotar y hay que subir IOU_FONDO_MAX")
    print("o reducir --max-fondo.")


if __name__ == "__main__":
    main()