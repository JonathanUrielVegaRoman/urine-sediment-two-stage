"""
tiempos.py — Mide el tiempo por imagen de la etapa 1, del ViT y de YOLO con la GPU libre.
  python experimentos_revision/tiempos.py <best.pt> [n_imagenes]
Escribe experimentos_revision/tiempos.json; evaluar_revision.py --analizar lo usa si existe.
"""
import json, os, sys, time
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ); os.chdir(RAIZ)
import cv2, numpy as np, torch
from propuestas import proponer, CARPETA_IMAGENES
from detectar import calcular_priores, clasificar
from train_8clases import construir_modelo, SALIDA

pesos = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
dev = torch.device("cuda")
m = construir_modelo(dev); m.load_state_dict(torch.load(SALIDA, map_location=dev)); m.eval()
lp = calcular_priores(dev)
from ultralytics import YOLO
y = YOLO(pesos)
nombres = json.load(open("particion.json"))["test"][:N + 5]
imgs = [cv2.imread(os.path.join(CARPETA_IMAGENES, n + ".jpg")) for n in nombres]
tp, tv, ty, npr = [], [], [], []
for i, img in enumerate(imgs):
    t1 = time.perf_counter(); cajas, _ = proponer(img); t2 = time.perf_counter()
    if cajas:
        clasificar(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cajas, m, dev, lp)
    torch.cuda.synchronize(); t3 = time.perf_counter()
    y.predict(img, imgsz=800, conf=0.25, verbose=False); torch.cuda.synchronize(); t4 = time.perf_counter()
    if i >= 5:  # calentamiento
        tp.append(t2 - t1); tv.append(t3 - t2); ty.append(t4 - t3); npr.append(len(cajas))
r = {"n": len(tp), "gpu": torch.cuda.get_device_name(0),
     "t_prop": float(np.mean(tp)), "t_vit": float(np.mean(tv)), "t_yolo": float(np.mean(ty)),
     "prop_por_imagen": float(np.mean(npr))}
json.dump(r, open(os.path.join(RAIZ, "experimentos_revision", "tiempos.json"), "w"), indent=1)
print(r)
