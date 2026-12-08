"""
train_8clases.py — Etapa 2c: reentrenar el ViT con la clase 'fondo'.

Diferencias respecto a src/train.py:

  - Lee dataset_particulas_filtrado.json, que ya trae la particion POR IMAGEN
    hecha con semilla fija. No vuelve a barajar ni a repartir nada.

  - Parte de pesos ImageNet, NO del checkpoint de 7 clases. Ese checkpoint se
    entreno con la particion vieja a nivel de particula, que repartia celulas
    de una misma imagen entre train y test. Heredarlo contaminaria el
    conjunto de test actual.

  - Muestreo balanceado con WeightedRandomSampler. El desbalance es fuerte
    (eryth ~40%, epithn ~1.2%) y sin esto el modelo aprende a decir 'eryth'.

  - Selecciona el mejor checkpoint por F1-MACRO, no por accuracy. Con dos
    clases acaparando la mayoria de las muestras, la accuracy premiaria a un
    modelo que ignore las clases raras.

Salida: modelo/modelo_8clases.pth

Uso:
    python train_8clases.py
    python train_8clases.py --epocas-cabeza 3 --epocas-full 12 --batch 32
"""

import argparse
import json
import os
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights

DATASET = "dataset_particulas_filtrado.json"
CARPETA_IMAGENES = "dataset/images"
CARPETA_MODELO = "modelo"
SALIDA = "modelo/modelo_8clases.pth"

CLASES_8 = ["eryth", "leuko", "mycete", "epith", "epithn", "cast", "cryst",
            "fondo"]
NUM_CLASES = len(CLASES_8)


# -------------------------------------------------------
# Aumento con OpenCV — igual que en src/train.py
# -------------------------------------------------------
def aumentar_con_opencv(img):
    opcion = np.random.randint(0, 4)
    if opcion == 0:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    elif opcion == 1:
        alpha = np.random.uniform(0.8, 1.2)
        img = cv2.convertScaleAbs(img, alpha=alpha)
    elif opcion == 2:
        angulo = np.random.uniform(-20, 20)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angulo, 1.0)
        img = cv2.warpAffine(img, M, (w, h))
    elif opcion == 3:
        img = cv2.flip(img, 1)
    return img


transform_train = transforms.Compose([
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


class DatasetParticulas(Dataset):
    """Recorta el bbox exacto y lo lleva a 224x224, igual que el entrenamiento
    original, para que la geometria de los recortes no cambie."""

    def __init__(self, muestras, aumentar, transform):
        self.muestras = muestras
        self.aumentar = aumentar
        self.transform = transform

    def __len__(self):
        return len(self.muestras)

    def __getitem__(self, idx):
        m = self.muestras[idx]
        ruta = os.path.join(CARPETA_IMAGENES, m["imagen"])
        img = cv2.imread(ruta)
        if img is None:
            return torch.zeros(3, 224, 224), m["etiqueta"]

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x1, y1, x2, y2 = m["bbox"]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(img.shape[1], x2); y2 = min(img.shape[0], y2)

        if x2 <= x1 or y2 <= y1:
            recorte = cv2.resize(img, (224, 224))
        else:
            recorte = cv2.resize(img[y1:y2, x1:x2], (224, 224))

        if self.aumentar:
            recorte = aumentar_con_opencv(recorte)

        return self.transform(Image.fromarray(recorte)), m["etiqueta"]


def construir_modelo(device):
    """ViT-B/16 con 8 salidas, desde pesos ImageNet.

    No hereda modelo/mejor_modelo.pth a proposito: ese checkpoint se entreno
    con la particion vieja a nivel de particula, que mezclaba imagenes entre
    train y test. Heredarlo contaminaria el conjunto de test actual.
    """
    model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    dim = model.heads.head.in_features
    model.heads.head = nn.Linear(dim, NUM_CLASES)
    return model.to(device)


def sampler_balanceado(muestras):
    conteo = Counter(m["etiqueta"] for m in muestras)
    pesos_clase = {c: 1.0 / n for c, n in conteo.items()}
    pesos = [pesos_clase[m["etiqueta"]] for m in muestras]
    return WeightedRandomSampler(pesos, num_samples=len(muestras),
                                 replacement=True)


def f1_macro(matriz):
    f1s = []
    for i in range(NUM_CLASES):
        tp = matriz[i][i]
        fp = sum(matriz[j][i] for j in range(NUM_CLASES)) - tp
        fn = sum(matriz[i][j] for j in range(NUM_CLASES)) - tp
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * p * r / (p + r) if (p + r) else 0.0)
    return sum(f1s) / NUM_CLASES, f1s


def evaluar(model, loader, device):
    model.eval()
    matriz = [[0] * NUM_CLASES for _ in range(NUM_CLASES)]
    correctas = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            preds = model(imgs).argmax(1).cpu()
            for real, pred in zip(labels.tolist(), preds.tolist()):
                matriz[real][pred] += 1
                total += 1
                if real == pred:
                    correctas += 1
    macro, f1s = f1_macro(matriz)
    return correctas / max(1, total), macro, f1s, matriz


def entrenar_epoca(model, loader, optimizer, criterion, device):
    model.train()
    perdida = correctas = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        salidas = model(imgs)
        loss = criterion(salidas, labels)
        loss.backward()
        optimizer.step()
        perdida += loss.item()
        correctas += (salidas.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return perdida / max(1, len(loader)), correctas / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas-cabeza", type=int, default=3)
    ap.add_argument("--epocas-full", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    with open(DATASET) as f:
        datos = json.load(f)

    print("\n=== MUESTRAS ===")
    for split in ("train", "val", "test"):
        conteo = Counter(m["clase"] for m in datos[split])
        print(f"  {split:6}{len(datos[split]):8}   " +
              "  ".join(f"{c}:{conteo.get(c,0)}" for c in CLASES_8))

    ds_train = DatasetParticulas(datos["train"], True, transform_train)
    ds_val = DatasetParticulas(datos["val"], False, transform_val)

    train_loader = DataLoader(ds_train, batch_size=args.batch,
                              sampler=sampler_balanceado(datos["train"]),
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(ds_val, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    model = construir_modelo(device)
    criterion = nn.CrossEntropyLoss()
    os.makedirs(CARPETA_MODELO, exist_ok=True)
    mejor_f1 = 0.0

    def registrar(etiqueta, epoca, train_acc, val_acc, macro, f1s):
        nonlocal mejor_f1
        marca = ""
        if macro > mejor_f1:
            mejor_f1 = macro
            torch.save(model.state_dict(), SALIDA)
            marca = "  <- guardado"
        print(f"{etiqueta} {epoca:02d} | train {train_acc:.4f} | "
              f"val {val_acc:.4f} | F1-macro {macro:.4f}{marca}")
        print("        " + "  ".join(f"{c}:{f:.2f}"
                                     for c, f in zip(CLASES_8, f1s)))

    print("\n=== FASE 1: solo la cabeza ===")
    for p in model.parameters():
        p.requires_grad = False
    for p in model.heads.parameters():
        p.requires_grad = True
    opt = optim.AdamW(model.heads.parameters(), lr=1e-3)

    for e in range(1, args.epocas_cabeza + 1):
        _, tr = entrenar_epoca(model, train_loader, opt, criterion, device)
        va, macro, f1s, _ = evaluar(model, val_loader, device)
        registrar("F1", e, tr, va, macro, f1s)

    print("\n=== FASE 2: fine-tuning completo ===")
    for p in model.parameters():
        p.requires_grad = True
    opt = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    sched = CosineAnnealingLR(opt, T_max=args.epocas_full)

    for e in range(1, args.epocas_full + 1):
        _, tr = entrenar_epoca(model, train_loader, opt, criterion, device)
        va, macro, f1s, matriz = evaluar(model, val_loader, device)
        sched.step()
        registrar("F2", e, tr, va, macro, f1s)

    print(f"\nMejor F1-macro en validacion: {mejor_f1:.4f}")
    print(f"Modelo guardado en: {SALIDA}")

    print("\n=== MATRIZ DE CONFUSION (ultima epoca, validacion) ===")
    print(f"{'':10}" + "".join(f"{c[:6]:>8}" for c in CLASES_8))
    for i, c in enumerate(CLASES_8):
        print(f"{c:10}" + "".join(f"{matriz[i][j]:>8}"
                                  for j in range(NUM_CLASES)))


if __name__ == "__main__":
    main()