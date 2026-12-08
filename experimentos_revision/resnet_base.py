"""
resnet_base.py — Clasificador CNN de referencia (ResNet-50) para la revision del articulo.
Mismo protocolo que train_8clases.py (recortes, muestreo balanceado, aumento, dos fases,
hiperparametros y seleccion por F1-macro en validacion); solo cambia la red.

  python experimentos_revision/resnet_base.py --entrenar
  python experimentos_revision/resnet_base.py --propuestas   # reclasifica las propuestas de test guardadas
"""
import argparse
import json
import os
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from torch.optim.lr_scheduler import CosineAnnealingLR  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision.models import resnet50, ResNet50_Weights  # noqa: E402

from train_8clases import (DatasetParticulas, transform_train, transform_val, sampler_balanceado,  # noqa: E402
                           evaluar, entrenar_epoca, CLASES_8, NUM_CLASES, DATASET)

SAL = os.path.join(RAIZ, "experimentos_revision")
PESOS = os.path.join(SAL, "resnet50_8clases.pth")
CACHE = os.path.join(SAL, "cache_test_dos_etapas.json")
# RES_FP=1: confianzas sin redondear (comentario #35), en precision_completa/.
FP = os.environ.get("RES_FP") == "1"
_D = os.path.join(SAL, "precision_completa") if FP else SAL
CACHE_RES = os.path.join(_D, "cache_test_resnet.json")
CACHE_REC = os.path.join(_D, "cache_test_recortes_resnet.json")


def construir(device):
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASES)
    return m.to(device)


def entrenar():
    torch.manual_seed(0)
    device = torch.device("cuda")
    datos = json.load(open(DATASET))
    tl = DataLoader(DatasetParticulas(datos["train"], True, transform_train), batch_size=32,
                    sampler=sampler_balanceado(datos["train"]), num_workers=2, pin_memory=True)
    vl = DataLoader(DatasetParticulas(datos["val"], False, transform_val), batch_size=32, shuffle=False,
                    num_workers=2, pin_memory=True)
    model, crit, mejor, t0 = construir(device), nn.CrossEntropyLoss(), 0.0, time.time()

    def registrar(et, e, tr, va, macro):
        nonlocal mejor
        marca = ""
        if macro > mejor:
            mejor = macro
            torch.save(model.state_dict(), PESOS)
            marca = " <- guardado"
        print(f"{et} {e:02d} | train {tr:.4f} | val {va:.4f} | F1-macro {macro:.4f} | {time.time() - t0:.0f} s{marca}",
              flush=True)

    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    opt = optim.AdamW(model.fc.parameters(), lr=1e-3)
    for e in range(1, 4):
        _, tr = entrenar_epoca(model, tl, opt, crit, device)
        va, macro, _, _ = evaluar(model, vl, device)
        registrar("F1", e, tr, va, macro)
    for p in model.parameters():
        p.requires_grad = True
    opt = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    sch = CosineAnnealingLR(opt, T_max=12)
    for e in range(1, 13):
        _, tr = entrenar_epoca(model, tl, opt, crit, device)
        va, macro, _, _ = evaluar(model, vl, device)
        sch.step()
        registrar("F2", e, tr, va, macro)
    print(f"mejor F1-macro val {mejor:.4f} | tiempo total {time.time() - t0:.0f} s")


def propuestas():
    """Recortes anotados de test y todas las propuestas de test guardadas, clasificados con la ResNet."""
    import cv2
    from PIL import Image
    from detectar import calcular_priores
    from propuestas import CARPETA_IMAGENES
    device = torch.device("cuda")
    model = construir(device)
    model.load_state_dict(torch.load(PESOS, map_location=device))
    model.eval()
    datos = json.load(open(DATASET))["test"]
    dl = DataLoader(DatasetParticulas(datos, False, transform_val), batch_size=64, shuffle=False)
    preds = []
    with torch.no_grad():
        for x, _ in dl:
            preds += model(x.to(device)).argmax(1).cpu().tolist()
    json.dump([{"imagen": m["imagen"], "y": m["etiqueta"], "p": p} for m, p in zip(datos, preds)], open(CACHE_REC, "w"))
    lp = calcular_priores(device)
    imgs = json.load(open(CACHE))
    t0 = time.time()
    for i, im in enumerate(imgs, 1):
        img = cv2.cvtColor(cv2.imread(os.path.join(CARPETA_IMAGENES, im["nombre"] + ".jpg")), cv2.COLOR_BGR2RGB)
        nuevos, buf = [], []
        for p in im["prop"]:
            x1, y1, x2, y2 = p[:4]
            rec = img[max(0, y1):y2, max(0, x1):x2]
            buf.append(transform_val(Image.fromarray(cv2.resize(rec, (224, 224)))) if rec.size else torch.zeros(3, 224, 224))
        with torch.no_grad():
            for k in range(0, len(buf), 64):
                lg = model(torch.stack(buf[k:k + 64]).to(device)) + lp
                cf, pr = torch.softmax(lg, 1).max(1)
                nuevos += list(zip(pr.cpu().tolist(), cf.cpu().tolist()))
        im["prop"] = [p[:4] + [int(c), float(s) if FP else round(float(s), 5)] for p, (c, s) in zip(im["prop"], nuevos)]
        if i % 200 == 0:
            print(f"  {i}/{len(imgs)} ({time.time() - t0:.0f} s)", flush=True)
    json.dump(imgs, open(CACHE_RES, "w"))
    print("guardado", CACHE_RES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrenar", action="store_true")
    ap.add_argument("--propuestas", action="store_true")
    a = ap.parse_args()
    if a.entrenar:
        entrenar()
    if a.propuestas:
        propuestas()
