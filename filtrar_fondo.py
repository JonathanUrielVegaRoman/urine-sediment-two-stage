"""
filtrar_fondo.py — Etapa 2b: depurar la clase 'fondo'. Version 2.

Correccion respecto a v1: la varianza laplaciana se calculaba sobre el recorte
ya redimensionado a 224x224. Un recorte de ~25 px escalado nueve veces queda
interpolado y sin alta frecuencia, asi que la señal medía ruido de
interpolacion y no textura real. Ahora todas las señales de apariencia se
calculan sobre el recorte en RESOLUCION NATIVA.

Tambien cambia el metodo: en v1 el umbral se elegia a ojo. Aqui se etiqueta a
mano una muestra estratificada y se MIDE que tan bien separa cada señal, con
un criterio operativo explicito: conservar el maximo de fondo admitiendo como
mucho un 5% de celulas reales.

Flujo:

  1) python filtrar_fondo.py --puntuar
     Calcula confianza del ViT + señales de apariencia. Genera hojas de
     contacto.

  2) python filtrar_fondo.py --etiquetar 300
     Muestra recortes uno por uno. Teclas:
         f = fondo (vacio)      c = celula      d = dudoso
         z = deshacer           q = guardar y salir
     La muestra esta estratificada por confianza para cubrir todo el rango.

  3) python filtrar_fondo.py --analizar
     Mide la separacion de cada señal sobre lo etiquetado y recomienda
     umbrales.

  4) python filtrar_fondo.py --aplicar --conf-max X --lap-min Y
"""

import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import vit_b_16
from torchvision import transforms
from PIL import Image

from propuestas import CARPETA_IMAGENES, CLASES

RUTA_MODELO = 'modelo/mejor_modelo.pth'
ENTRADA = "dataset_particulas.json"
PUNTUADO = "dataset_particulas_puntuado.json"
ETIQUETAS = "etiquetas_fondo.json"
SALIDA = "dataset_particulas_filtrado.json"

LOTE = 64

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


def clave(m):
    return f"{m['imagen']}|{m['bbox'][0]},{m['bbox'][1]},{m['bbox'][2]},{m['bbox'][3]}"


def cargar_vit(device):
    model = vit_b_16(weights=None)
    model.heads.head = nn.Linear(model.heads.head.in_features, len(CLASES))
    model.load_state_dict(torch.load(RUTA_MODELO, map_location=device))
    return model.to(device).eval()


def recorte_nativo(img, bbox):
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(img.shape[1], x2); y2 = min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2]


def señales_apariencia(rec_bgr):
    """
    Todas sobre el recorte en resolucion nativa.

      laplaciano  varianza del laplaciano: energia de bordes. Un trozo de
                  fondo plano da valores bajos; una celula con membrana, altos.
      desv        desviacion estandar del gris: contraste interno.
      bordes      fraccion de pixeles de borde segun Canny. Una celula tiene
                  contorno cerrado; el fondo, casi nada.
    """
    gris = cv2.cvtColor(rec_bgr, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(gris, cv2.CV_64F).var())
    desv = float(gris.std())
    canny = cv2.Canny(gris, 50, 150)
    bordes = float(np.count_nonzero(canny)) / max(1, canny.size)
    return lap, desv, bordes


def histograma(valores, titulo, bins=10):
    if not valores:
        return
    print(f"\n  {titulo}")
    conteo, bordes = np.histogram(valores, bins=bins)
    pico = max(1, conteo.max())
    for i, c in enumerate(conteo):
        print(f"    {bordes[i]:9.3f}-{bordes[i+1]:9.3f} {c:7} {'#'*int(50*c/pico)}")


def hoja_de_contacto(muestras, ruta, lado=64, cols=8, filas=8):
    seleccion = muestras[:cols * filas]
    if not seleccion:
        return
    lienzo = np.full((filas * lado, cols * lado, 3), 30, np.uint8)
    for i, m in enumerate(seleccion):
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, m["imagen"]))
        if img is None:
            continue
        rec = recorte_nativo(img, m["bbox"])
        if rec is None or rec.size == 0:
            continue
        f, c = divmod(i, cols)
        lienzo[f*lado:(f+1)*lado, c*lado:(c+1)*lado] = cv2.resize(rec, (lado, lado))
    cv2.imwrite(ruta, lienzo)
    print(f"  Guardado: {ruta}")


# =======================================================
# 1 — puntuar
# =======================================================
def puntuar():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo: {device}")
    model = cargar_vit(device)

    with open(ENTRADA) as f:
        dataset = json.load(f)

    candidatos = [m for s in ("train", "val", "test")
                  for m in dataset[s] if m["clase"] == "fondo"]
    print(f"Candidatos a fondo: {len(candidatos)}")

    por_imagen = defaultdict(list)
    for m in candidatos:
        por_imagen[m["imagen"]].append(m)

    buf_t, buf_r = [], []

    def vaciar():
        nonlocal buf_t, buf_r
        if not buf_t:
            return
        lote = torch.stack(buf_t).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(lote), dim=1)
            conf, pred = probs.max(dim=1)
        for ref, c, p in zip(buf_r, conf.cpu().tolist(), pred.cpu().tolist()):
            ref["confianza"] = round(float(c), 4)
            ref["prediccion"] = CLASES[p]
        buf_t, buf_r = [], []

    for n, (nombre_img, grupo) in enumerate(por_imagen.items(), 1):
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, nombre_img))
        if img is None:
            continue
        for m in grupo:
            rec = recorte_nativo(img, m["bbox"])
            if rec is None or rec.size == 0:
                m["confianza"] = 1.0
                m["laplaciano"] = 0.0
                m["desv"] = 0.0
                m["bordes"] = 0.0
                m["prediccion"] = "n/a"
                continue
            lap, desv, bor = señales_apariencia(rec)
            m["laplaciano"] = round(lap, 2)
            m["desv"] = round(desv, 2)
            m["bordes"] = round(bor, 4)
            rec_rgb = cv2.cvtColor(cv2.resize(rec, (224, 224)), cv2.COLOR_BGR2RGB)
            buf_t.append(transform(Image.fromarray(rec_rgb)))
            buf_r.append(m)
            if len(buf_t) >= LOTE:
                vaciar()
        if n % 300 == 0:
            print(f"  {n}/{len(por_imagen)} imagenes...")

    vaciar()

    with open(PUNTUADO, "w") as f:
        json.dump(dataset, f)
    print(f"Guardado: {PUNTUADO}")

    puntuados = [m for m in candidatos if "confianza" in m]
    print("\n=== DISTRIBUCIONES (resolucion nativa) ===")
    histograma([m["confianza"] for m in puntuados], "Confianza maxima del ViT")
    histograma([min(m["laplaciano"], 2000) for m in puntuados],
               "Varianza laplaciana (recortada a 2000)")
    histograma([m["desv"] for m in puntuados], "Desviacion estandar del gris")
    histograma([m["bordes"] for m in puntuados], "Fraccion de pixeles de borde")

    print("\n=== HOJAS DE CONTACTO ===")
    por_lap = sorted(puntuados, key=lambda m: m["laplaciano"])
    hoja_de_contacto(por_lap, "fondo_lap_baja.png")
    hoja_de_contacto(por_lap[::-1], "fondo_lap_alta.png")
    print("  lap_baja deberia ser fondo plano; lap_alta, celulas sin anotar")
    print("\nSiguiente: python filtrar_fondo.py --etiquetar 300")


# =======================================================
# 2 — etiquetar a mano
# =======================================================
def etiquetar(n):
    with open(PUNTUADO) as f:
        dataset = json.load(f)
    candidatos = [m for s in ("train", "val", "test")
                  for m in dataset[s] if m["clase"] == "fondo" and "confianza" in m]

    etiquetas = {}
    if os.path.exists(ETIQUETAS):
        with open(ETIQUETAS) as f:
            etiquetas = json.load(f)
        print(f"Retomando: {len(etiquetas)} ya etiquetados")

    # Muestra estratificada: recorre todo el rango de confianza en pasos
    # regulares, para no sesgar hacia ninguna zona.
    ordenados = sorted(candidatos, key=lambda m: m["confianza"])
    paso = max(1, len(ordenados) // n)
    muestra = [m for m in ordenados[::paso] if clave(m) not in etiquetas][:n]

    print(f"A etiquetar: {len(muestra)}")
    print("Teclas:  f=fondo   c=celula   d=dudoso   z=deshacer   q=salir\n")

    historial = []
    i = 0
    while i < len(muestra):
        m = muestra[i]
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, m["imagen"]))
        rec = recorte_nativo(img, m["bbox"]) if img is not None else None
        if rec is None or rec.size == 0:
            i += 1
            continue

        vista = cv2.resize(rec, (320, 320), interpolation=cv2.INTER_NEAREST)
        panel = np.full((380, 320, 3), 20, np.uint8)
        panel[:320] = vista
        cv2.putText(panel, f"{i+1}/{len(muestra)}  conf={m['confianza']:.2f}",
                    (8, 344), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        cv2.putText(panel, f"lap={m['laplaciano']:.0f} borde={m['bordes']:.3f}",
                    (8, 366), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)

        cv2.imshow("etiquetar", panel)
        k = cv2.waitKey(0) & 0xFF

        if k == ord('q'):
            break
        if k == ord('z'):
            if historial:
                etiquetas.pop(historial.pop(), None)
                i = max(0, i - 1)
            continue
        if k in (ord('f'), ord('c'), ord('d')):
            etiquetas[clave(m)] = {'f': 'fondo', 'c': 'celula',
                                   'd': 'dudoso'}[chr(k)]
            historial.append(clave(m))
            i += 1

    cv2.destroyAllWindows()
    with open(ETIQUETAS, "w") as f:
        json.dump(etiquetas, f, indent=2)

    conteo = defaultdict(int)
    for v in etiquetas.values():
        conteo[v] += 1
    print(f"\nGuardado: {ETIQUETAS}  (total {len(etiquetas)})")
    for k2, v in conteo.items():
        print(f"  {k2:8}{v:6}")
    print("\nSiguiente: python filtrar_fondo.py --analizar")


# =======================================================
# 3 — analizar separacion
# =======================================================
def mejor_umbral(valores_fondo, valores_celula, menor_es_fondo, max_fuga=0.05):
    """
    Busca el umbral que conserva mas fondo admitiendo como mucho max_fuga de
    celulas. Devuelve (umbral, cobertura_fondo, fuga_celulas).
    """
    todos = sorted(set(valores_fondo + valores_celula))
    mejor = (None, 0.0, 0.0)
    for u in todos:
        if menor_es_fondo:
            cob = sum(1 for v in valores_fondo if v <= u) / max(1, len(valores_fondo))
            fuga = sum(1 for v in valores_celula if v <= u) / max(1, len(valores_celula))
        else:
            cob = sum(1 for v in valores_fondo if v >= u) / max(1, len(valores_fondo))
            fuga = sum(1 for v in valores_celula if v >= u) / max(1, len(valores_celula))
        if fuga <= max_fuga and cob > mejor[1]:
            mejor = (u, cob, fuga)
    return mejor


def analizar():
    with open(PUNTUADO) as f:
        dataset = json.load(f)
    with open(ETIQUETAS) as f:
        etiquetas = json.load(f)

    indice = {}
    for s in ("train", "val", "test"):
        for m in dataset[s]:
            if m["clase"] == "fondo" and "confianza" in m:
                indice[clave(m)] = m

    fondo, celula, dudoso = [], [], 0
    for k, v in etiquetas.items():
        m = indice.get(k)
        if m is None:
            continue
        if v == "fondo":
            fondo.append(m)
        elif v == "celula":
            celula.append(m)
        else:
            dudoso += 1

    print(f"Etiquetados utiles: fondo={len(fondo)}  celula={len(celula)}  "
          f"dudoso={dudoso}")
    if not fondo or not celula:
        print("Hacen falta ejemplos de ambas clases. Etiqueta mas.")
        return

    prop_celulas = len(celula) / (len(fondo) + len(celula))
    print(f"\nProporcion de celulas sin anotar entre los candidatos: "
          f"{prop_celulas:.1%}")
    print("(extrapolado a los 12,753 candidatos: "
          f"~{int(prop_celulas*12753)} celulas mal etiquetadas si no se filtra)")

    señales = [
        ("confianza", True),
        ("laplaciano", True),
        ("desv", True),
        ("bordes", True),
    ]

    print("\n=== SEPARACION POR SEÑAL ===")
    print(f"  {'señal':12}{'med.fondo':>12}{'med.celula':>12}"
          f"{'umbral':>10}{'cobertura':>11}{'fuga':>8}")
    for nombre, menor in señales:
        vf = [m[nombre] for m in fondo]
        vc = [m[nombre] for m in celula]
        u, cob, fuga = mejor_umbral(vf, vc, menor)
        u_txt = f"{u:.3f}" if u is not None else "—"
        cob_txt = f"{cob:.1%}" if u is not None else "—"
        fuga_txt = f"{fuga:.1%}" if u is not None else "—"
        print(f"  {nombre:12}{np.median(vf):>12.3f}{np.median(vc):>12.3f}"
              f"{u_txt:>10}{cob_txt:>11}{fuga_txt:>8}")

    print("\n  cobertura = cuanto fondo real se conserva")
    print("  fuga      = cuantas celulas reales se colarian como 'fondo'")
    print("\n  Si ninguna señal supera ~40% de cobertura, no vale la pena:")
    print("  conviene entrenar 'fondo' solo con lo verificado a mano.")


# =======================================================
# 4 — aplicar
# =======================================================
def aplicar(conf_max, lap_max, bordes_max):
    with open(PUNTUADO) as f:
        dataset = json.load(f)

    salida = {}
    conservados = descartados = 0
    for split in ("train", "val", "test"):
        nuevas = []
        for m in dataset[split]:
            if m["clase"] != "fondo":
                nuevas.append(m)
                continue
            if (m.get("confianza", 1.0) <= conf_max
                    and m.get("laplaciano", 1e9) <= lap_max
                    and m.get("bordes", 1e9) <= bordes_max):
                nuevas.append(m)
                conservados += 1
            else:
                descartados += 1
        salida[split] = nuevas

    with open(SALIDA, "w") as f:
        json.dump(salida, f)

    print(f"Filtro: conf<={conf_max}  lap<={lap_max}  bordes<={bordes_max}")
    print(f"  Fondo conservado: {conservados}")
    print(f"  Fondo descartado: {descartados}")

    conteo = defaultdict(int)
    for split in ("train", "val", "test"):
        for m in salida[split]:
            conteo[m["clase"]] += 1
    total = sum(conteo.values())
    print("\n=== MUESTRAS POR CLASE ===")
    for c in CLASES + ["fondo"]:
        print(f"  {c:8}{conteo[c]:8}{conteo[c]/max(1,total):>8.1%}")
    print(f"\nGuardado: {SALIDA}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puntuar", action="store_true")
    ap.add_argument("--etiquetar", type=int, default=None)
    ap.add_argument("--analizar", action="store_true")
    ap.add_argument("--aplicar", action="store_true")
    ap.add_argument("--conf-max", type=float, default=0.60)
    ap.add_argument("--lap-max", type=float, default=1e9)
    ap.add_argument("--bordes-max", type=float, default=1e9)
    args = ap.parse_args()

    if args.puntuar:
        puntuar()
    elif args.etiquetar:
        etiquetar(args.etiquetar)
    elif args.analizar:
        analizar()
    elif args.aplicar:
        aplicar(args.conf_max, args.lap_max, args.bordes_max)
    else:
        print("Indica --puntuar, --etiquetar N, --analizar o --aplicar")


if __name__ == "__main__":
    main()