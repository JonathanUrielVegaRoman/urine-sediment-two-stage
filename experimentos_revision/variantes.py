"""
variantes.py — Reentrenamientos del ViT para atender los comentarios #16, #20 y #22 del asesor.

  python experimentos_revision/variantes.py --preparar-iou
      Corre la etapa 1 en las imagenes de train y val y etiqueta cada propuesta por IoU con las
      anotaciones (>= 0.5: clase de la anotacion; < 0.3 con todas: fondo; intermedias: ignoradas).
      Junto con los recortes anotados forma variantes/dataset_iou.json.

  python experimentos_revision/variantes.py --entrenar NOMBRE --aug {orig,completo} --datos {recortes,iou} --semilla S
      Mismo protocolo que train_8clases.py (ViT-B/16 ImageNet-1k, muestreo balanceado, 3 epocas de cabeza
      a 1e-3 y 12 de red completa a 1e-5 con coseno, batch 32, seleccion por F1-macro en validacion), con
      semilla fija y precision mixta bf16. Cada epoca muestrea 34,038 recortes, como el original.

  python experimentos_revision/variantes.py --evaluar NOMBRE
      Clasifica los recortes anotados de test y las propuestas guardadas de test, y calcula las metricas
      del detector completo con las mismas funciones de evaluar_revision.py -> variantes/NOMBRE.json
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "experimentos_revision"))
os.chdir(RAIZ)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from PIL import Image  # noqa: E402
from torch.optim.lr_scheduler import CosineAnnealingLR  # noqa: E402
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler  # noqa: E402

from train_8clases import (aumentar_con_opencv, transform_train, transform_val, construir_modelo,  # noqa: E402
                           f1_macro, CLASES_8, NUM_CLASES, DATASET, CARPETA_IMAGENES)

# PARTICION=oficial: misma receta con la particion distribuida con USE (ImageSets/Main), todo en variantes_oficial/
OFICIAL = os.environ.get("PARTICION") == "oficial"
SAL = os.path.join(RAIZ, "experimentos_revision")
DIR = os.path.join(SAL, "variantes_oficial" if OFICIAL else "variantes")
os.makedirs(DIR, exist_ok=True)
DATASET_IOU = os.path.join(DIR, "dataset_iou.json")
# VAR_FP=1: evaluar sin redondear la confianza (comentario #35) y escribir en DIR_fp.
FP = os.environ.get("VAR_FP") == "1"
DIR_EVAL = DIR + "_fp" if FP else DIR
os.makedirs(DIR_EVAL, exist_ok=True)
PART_FILE = os.path.join(SAL, "particion_oficial.json") if OFICIAL else "particion.json"
if OFICIAL:
    DATASET = os.path.join(SAL, "dataset_oficial.json")  # los mismos recortes, repartidos por la particion oficial
CACHE_TEST = os.path.join(DIR, "cache_test_propuestas.json") if OFICIAL else None
N_EPOCA = 34038  # recortes por epoca, igual que el entrenamiento original
IDX = {c: i for i, c in enumerate(CLASES_8)}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


# ------------------------------------------------------------------ datos por IoU
def preparar_iou():
    from propuestas import proponer, cargar_gt, CARPETA_ANOTACIONES
    base = json.load(open(DATASET))
    part = json.load(open(PART_FILE))
    out = {}
    for split in ("train", "val"):
        # recortes anotados (sin el fondo minado): siguen siendo positivos, como en R-CNN
        muestras = [m for m in base[split] if m["clase"] != "fondo"]
        t0, cnt = time.time(), Counter()
        for i, n in enumerate(part[split], 1):
            img = cv2.imread(os.path.join(CARPETA_IMAGENES, n + ".jpg"))
            if img is None:
                cnt["imagen_faltante"] += 1
                continue
            gt = cargar_gt(os.path.join(CARPETA_ANOTACIONES, n + ".xml"))
            cajas, _ = proponer(img)
            for c in cajas:
                c = [int(v) for v in c]
                mejor, cl = 0.0, None
                for o in gt:
                    v = iou(c, o["bbox"])
                    if v > mejor:
                        mejor, cl = v, o["clase"]
                if mejor >= 0.5:
                    clase = cl
                elif mejor < 0.3:
                    clase = "fondo"
                else:
                    cnt["ignorada"] += 1
                    continue
                cnt[clase] += 1
                muestras.append({"imagen": n + ".jpg", "bbox": c, "clase": clase, "etiqueta": IDX[clase]})
            if i % 500 == 0:
                print(f"  {split} {i}/{len(part[split])} ({time.time() - t0:.0f} s)", flush=True)
        print(split, len(muestras), dict(cnt), flush=True)
        out[split] = muestras
    json.dump(out, open(DATASET_IOU, "w"))
    print("guardado", DATASET_IOU)


# ------------------------------------------------------------------ aumento
def aumentar_completo(img):
    """El aumento original mas rotacion arbitraria (0-360 grados) y volteos horizontal y vertical."""
    img = aumentar_con_opencv(img)
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 0)
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), np.random.uniform(0, 360), 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


class Recortes(Dataset):
    def __init__(self, muestras, aumento, transform):
        self.m, self.aumento, self.t = muestras, aumento, transform

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        m = self.m[i]
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, m["imagen"]))
        if img is None:
            return torch.zeros(3, 224, 224), m["etiqueta"]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x1, y1, x2, y2 = m["bbox"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
        rec = cv2.resize(img[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else img, (224, 224))
        if self.aumento == "orig":
            rec = aumentar_con_opencv(rec)
        elif self.aumento == "completo":
            rec = aumentar_completo(rec)
        return self.t(Image.fromarray(rec)), m["etiqueta"]


def preparar_oficial(carpeta):
    """particion_oficial.json desde ImageSets/Main y dataset_oficial.json con los recortes repartidos por imagen."""
    disp = {f[:-4] for f in os.listdir(CARPETA_IMAGENES) if f.endswith(".jpg")}
    part = {}
    for s in ("train", "val", "test"):
        nombres = [l.strip() for l in open(os.path.join(carpeta, s + ".txt")) if l.strip()]
        part[s] = [n for n in nombres if n in disp]
        print(s, len(nombres), "en disco:", len(part[s]))
    json.dump(part, open(PART_FILE, "w"))
    base = json.load(open("dataset_particulas_filtrado.json"))
    todos = [m for v in base.values() for m in v]
    de = {n + ".jpg": s for s, ns in part.items() for n in ns}
    ds = {s: [m for m in todos if de.get(m["imagen"]) == s] for s in part}
    print({s: len(v) for s, v in ds.items()})
    json.dump(ds, open(DATASET, "w"))


def proponer_test():
    """Etapa 1 sobre las imagenes de prueba de la particion; mismo formato que cache_test_dos_etapas.json."""
    from propuestas import proponer, cargar_gt, CARPETA_ANOTACIONES
    out = []
    for n in json.load(open(PART_FILE))["test"]:
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, n + ".jpg"))
        gt = cargar_gt(os.path.join(CARPETA_ANOTACIONES, n + ".xml"))
        cajas, _ = proponer(img)
        out.append({"nombre": n, "gt": [{"clase": o["clase"], "bbox": [int(v) for v in o["bbox"]]} for o in gt],
                    "prop": [[int(v) for v in c] + [7, 0.0] for c in cajas], "t_prop": 0.0, "t_vit": 0.0})
    json.dump(out, open(CACHE_TEST, "w"))
    print("guardado", CACHE_TEST, len(out), sum(len(o["prop"]) for o in out))


def cargar_datos(datos):
    return json.load(open(DATASET_IOU if datos == "iou" else DATASET))


def priores(datos, device):
    tr = cargar_datos(datos)["train"]
    c = Counter(m["etiqueta"] for m in tr)
    p = np.array([max(c.get(i, 1), 1) / len(tr) for i in range(NUM_CLASES)])
    return torch.tensor(np.log(p), dtype=torch.float32, device=device), p


def sembrar(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def _init_worker(wid):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


# ------------------------------------------------------------------ entrenamiento
def entrenar(nombre, aug, datos, semilla):
    sembrar(semilla)
    dev = torch.device("cuda")
    D = cargar_datos(datos)
    tr, va = D["train"], D["val"]
    if datos == "iou":  # para elegir el modelo basta el 10 % del fondo de validacion (semilla fija)
        r = random.Random(0)
        va = [m for m in va if m["clase"] != "fondo" or r.random() < 0.10]
    conteo = Counter(m["etiqueta"] for m in tr)
    pesos = [1.0 / conteo[m["etiqueta"]] for m in tr]
    g = torch.Generator().manual_seed(semilla)
    tl = DataLoader(Recortes(tr, aug, transform_train), batch_size=32,
                    sampler=WeightedRandomSampler(pesos, N_EPOCA, replacement=True, generator=g),
                    num_workers=4, pin_memory=True, worker_init_fn=_init_worker, persistent_workers=True)
    vl = DataLoader(Recortes(va, None, transform_val), batch_size=64, shuffle=False, num_workers=4,
                    pin_memory=True, persistent_workers=True)
    model = construir_modelo(dev)
    crit = nn.CrossEntropyLoss()
    salida = os.path.join(DIR, f"{nombre}.pth")
    log = {"nombre": nombre, "aug": aug, "datos": datos, "semilla": semilla, "n_train": len(tr),
           "n_val": len(va), "epocas": []}
    mejor, t0 = -1.0, time.time()

    def epoca(opt):
        model.train()
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(x), y)
            loss.backward()
            opt.step()

    def validar(fase, e):
        nonlocal mejor
        model.eval()
        M = [[0] * NUM_CLASES for _ in range(NUM_CLASES)]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y in vl:
                p = model(x.to(dev)).argmax(1).cpu().tolist()
                for a, b in zip(y.tolist(), p):
                    M[a][b] += 1
        macro, _ = f1_macro(M)
        marca = ""
        if macro > mejor:
            mejor = macro
            torch.save(model.state_dict(), salida)
            marca = " <- guardado"
        log["epocas"].append({"fase": fase, "e": e, "f1_macro": macro, "t": time.time() - t0})
        print(f"{nombre} {fase}{e:02d} | F1-macro val {macro:.4f} | {time.time() - t0:.0f} s{marca}", flush=True)

    for p in model.parameters():
        p.requires_grad = False
    for p in model.heads.parameters():
        p.requires_grad = True
    opt = optim.AdamW(model.heads.parameters(), lr=1e-3)
    for e in range(1, 4):
        epoca(opt)
        validar("F1-", e)
    for p in model.parameters():
        p.requires_grad = True
    opt = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    sch = CosineAnnealingLR(opt, T_max=12)
    for e in range(1, 13):
        epoca(opt)
        validar("F2-", e)
        sch.step()
    log["mejor_f1_val"] = mejor
    log["tiempo_total_s"] = time.time() - t0
    log["gpu"] = torch.cuda.get_device_name(0)
    json.dump(log, open(os.path.join(DIR, f"{nombre}_entrenamiento.json"), "w"), indent=1)
    print(f"{nombre}: mejor F1-macro val {mejor:.4f} | {log['tiempo_total_s'] / 60:.0f} min", flush=True)


# ------------------------------------------------------------------ evaluacion
def evaluar(nombre):
    import evaluar_revision as ER
    dev = torch.device("cuda")
    cfg = json.load(open(os.path.join(DIR, f"{nombre}_entrenamiento.json")))
    model = construir_modelo(dev)
    model.load_state_dict(torch.load(os.path.join(DIR, f"{nombre}.pth"), map_location=dev))
    model.eval()
    lp, pri = priores(cfg["datos"], dev)
    res = {"cfg": cfg, "priores": pri.tolist()}

    # recortes anotados de test (los mismos 5,879 del articulo)
    test = json.load(open(DATASET))["test"]
    dl = DataLoader(Recortes(test, None, transform_val), batch_size=64, shuffle=False, num_workers=4)
    y, p = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, t in dl:
            p += model(x.to(dev)).argmax(1).cpu().tolist()
            y += t.tolist()
    M = [[0] * NUM_CLASES for _ in range(NUM_CLASES)]
    for a, b in zip(y, p):
        M[a][b] += 1
    res["recortes_exactitud"] = sum(a == b for a, b in zip(y, p)) / len(y)
    res["recortes_f1_macro"], f1s = f1_macro(M)
    res["recortes_f1"] = dict(zip(CLASES_8, f1s))
    json.dump([{"imagen": m["imagen"], "y": a, "p": b} for m, a, b in zip(test, y, p)],
              open(os.path.join(DIR_EVAL, f"{nombre}_rec.json"), "w"))

    # propuestas guardadas de test (las mismas 168,776 de la etapa 1)
    imgs = json.load(open(CACHE_TEST or ER.CACHE))
    t0 = time.time()
    for i, im in enumerate(imgs, 1):
        img = cv2.cvtColor(cv2.imread(os.path.join(CARPETA_IMAGENES, im["nombre"] + ".jpg")), cv2.COLOR_BGR2RGB)
        buf = []
        for q in im["prop"]:
            x1, y1, x2, y2 = q[:4]
            r = img[max(0, y1):y2, max(0, x1):x2]
            buf.append(transform_val(Image.fromarray(cv2.resize(r, (224, 224)))) if r.size else torch.zeros(3, 224, 224))
        nuevos = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(0, len(buf), 128):
                lg = model(torch.stack(buf[k:k + 128]).to(dev)).float() + lp
                cf, pr = torch.softmax(lg, 1).max(1)
                nuevos += list(zip(pr.cpu().tolist(), cf.cpu().tolist()))
        im["prop"] = [q[:4] + [int(c), float(s) if FP else round(float(s), 5)] for q, (c, s) in zip(im["prop"], nuevos)]
        if i % 200 == 0:
            print(f"  {nombre} {i}/{len(imgs)} ({time.time() - t0:.0f} s)", flush=True)

    os.makedirs(DIR_EVAL, exist_ok=True)
    json.dump(imgs, open(os.path.join(DIR_EVAL, f"{nombre}_cache.json"), "w"))
    out = []
    fn = lambda im, u: ER.finales(im["prop"], u)  # noqa: E731
    res["detector"] = ER.evaluar_detector(imgs, fn, nombre, out, con_etapas=False)
    res["ap"] = ER.ap_por_clase(imgs, fn, nombre, out)
    json.dump(res, open(os.path.join(DIR_EVAL, f"{nombre}.json"), "w"), indent=1, default=float)
    print("\n".join(out))
    print(f"{nombre}: recortes {res['recortes_exactitud']:.4f} | mAP {res['ap']['mAP']:.4f} | "
          f"exh. {res['detector']['TOTAL']['recall']:.4f} | prec. {res['detector']['TOTAL']['precision']:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preparar-iou", action="store_true")
    ap.add_argument("--preparar-oficial", type=str, help="carpeta ImageSets/Main de USE")
    ap.add_argument("--proponer-test", action="store_true")
    ap.add_argument("--entrenar", type=str)
    ap.add_argument("--evaluar", type=str)
    ap.add_argument("--aug", choices=["orig", "completo"], default="orig")
    ap.add_argument("--datos", choices=["recortes", "iou"], default="recortes")
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    if a.preparar_oficial:
        preparar_oficial(a.preparar_oficial)
    if a.proponer_test:
        proponer_test()
    if a.preparar_iou:
        preparar_iou()
    if a.entrenar:
        entrenar(a.entrenar, a.aug, a.datos, a.semilla)
    if a.evaluar:
        evaluar(a.evaluar)
