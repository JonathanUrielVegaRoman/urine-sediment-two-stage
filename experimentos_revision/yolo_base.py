"""
yolo_base.py — Linea base de una etapa (YOLO) con la MISMA particion por imagen
que el detector de dos etapas (particion.json), para la revision del articulo.

  python experimentos_revision/yolo_base.py --preparar   # dataset YOLO (enlaces a las imagenes)
  python experimentos_revision/yolo_base.py --entrenar   # YOLO11s preentrenado en COCO

No modifica el dataset ni el resto del proyecto: todo queda en experimentos_revision/.
"""
import argparse
import json
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

from propuestas import cargar_gt, CARPETA_IMAGENES, CARPETA_ANOTACIONES, CLASES  # noqa: E402

OFICIAL = os.environ.get("PARTICION") == "oficial"  # particion distribuida con USE
DIR = os.path.join(RAIZ, "experimentos_revision", "yolo_dataset_oficial" if OFICIAL else "yolo_dataset")
PART_FILE = os.path.join(RAIZ, "experimentos_revision", "particion_oficial.json") if OFICIAL else "particion.json"
NOMBRE_RUN = "yolo11s_use_oficial" if OFICIAL else "yolo11s_use"
YAML = os.path.join(DIR, "use.yaml")
RUNS = os.path.join(RAIZ, "experimentos_revision", "yolo_runs")
ANCHO, ALTO = 800, 600


def preparar():
    particion = json.load(open(PART_FILE))
    for split in ("train", "val", "test"):
        di, dl = os.path.join(DIR, split, "images"), os.path.join(DIR, split, "labels")
        os.makedirs(di, exist_ok=True)
        os.makedirs(dl, exist_ok=True)
        n_cajas = 0
        for nombre in particion[split]:
            src = os.path.abspath(os.path.join(CARPETA_IMAGENES, nombre + ".jpg"))
            dst = os.path.join(di, nombre + ".jpg")
            if not os.path.exists(dst):
                os.link(src, dst)  # enlace duro: mismo archivo, sin copiar
            lineas = []
            for o in cargar_gt(os.path.join(CARPETA_ANOTACIONES, nombre + ".xml")):
                x1, y1, x2, y2 = o["bbox"]
                x1, x2 = max(0, x1), min(ANCHO, x2)
                y1, y2 = max(0, y1), min(ALTO, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                c = CLASES.index(o["clase"])
                lineas.append(f"{c} {(x1 + x2) / 2 / ANCHO:.6f} {(y1 + y2) / 2 / ALTO:.6f} "
                              f"{(x2 - x1) / ANCHO:.6f} {(y2 - y1) / ALTO:.6f}")
                n_cajas += 1
            open(os.path.join(dl, nombre + ".txt"), "w").write("\n".join(lineas) + ("\n" if lineas else ""))
        print(f"{split}: {len(particion[split])} imagenes, {n_cajas} cajas")
    with open(YAML, "w", encoding="utf-8") as f:
        f.write(f"path: {DIR.replace(os.sep, '/')}\ntrain: train/images\nval: val/images\ntest: test/images\n")
        f.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASES)))
    print("yaml:", YAML)


def entrenar(epocas, lote, imgsz):
    from ultralytics import YOLO
    modelo = YOLO("yolo11s.pt")
    modelo.train(data=YAML, epochs=epocas, imgsz=imgsz, batch=lote, seed=0, deterministic=True,
                 workers=2, project=RUNS, name=NOMBRE_RUN, exist_ok=True, patience=15,
                 flipud=0.5, fliplr=0.5, degrees=180, plots=False, verbose=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preparar", action="store_true")
    ap.add_argument("--entrenar", action="store_true")
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=800)
    a = ap.parse_args()
    if a.preparar:
        preparar()
    if a.entrenar:
        entrenar(a.epocas, a.lote, a.imgsz)
