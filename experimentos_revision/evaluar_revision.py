"""
evaluar_revision.py — Evaluacion del detector de dos etapas en el split de TEST para la
revision del articulo (comentarios del asesor #23, #24, #25, #28).

  python experimentos_revision/evaluar_revision.py --recolectar   # guarda propuestas y predicciones
  python experimentos_revision/evaluar_revision.py --recortes     # predicciones del ViT en recortes anotados
  python experimentos_revision/evaluar_revision.py --analizar     # tablas, IC 95 % por bootstrap, AP@0.5

Usa las mismas funciones que la API (proponer, clasificar con priores, nms) y el mismo
emparejamiento que evaluar_conteo.py. No escribe nada fuera de experimentos_revision/.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import numpy as np  # noqa: E402

SAL = os.path.join(RAIZ, "experimentos_revision")
# Variables de entorno opcionales para analizar otro modelo u otra particion sin tocar los archivos originales
E = os.environ.get
CACHE = E("ER_CACHE") or os.path.join(SAL, "cache_test_dos_etapas.json")
CACHE_REC = E("ER_CACHE_REC") or os.path.join(SAL, "cache_test_recortes.json")
CACHE_YOLO = E("ER_CACHE_YOLO") or os.path.join(SAL, "cache_test_yolo.json")
REPORTE = E("ER_REPORTE") or os.path.join(SAL, "reporte_revision.md")
RESULTADOS = E("ER_RESULTADOS") or os.path.join(SAL, "resultados_revision.json")
PART_FILE = os.path.join(SAL, "particion_oficial.json") if E("PARTICION") == "oficial" else "particion.json"
CON_RESNET = not E("ER_SIN_RESNET")

CLASES_POR_AUMENTO = {"alto": ["eryth", "leuko", "mycete", "epithn", "cryst"], "bajo": ["epith", "cast"]}
AUMENTO_DE = {c: a for a, cs in CLASES_POR_AUMENTO.items() for c in cs}
CLASES = ["eryth", "leuko", "mycete", "epith", "epithn", "cast", "cryst"]
CLASES_8 = CLASES + ["fondo"]
UMBRAL = 0.80
CONF_MIN_AP = 0.05
B = 1000
rng = np.random.default_rng(0)


def aumento(nombre):
    return "alto" if nombre.startswith("nh") else "bajo"


# ------------------------------------------------------------------ recoleccion
def recolectar():
    import cv2
    import torch
    from propuestas import proponer, cargar_gt, CARPETA_IMAGENES, CARPETA_ANOTACIONES
    from detectar import calcular_priores, clasificar
    from train_8clases import construir_modelo, SALIDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = construir_modelo(device)
    model.load_state_dict(torch.load(SALIDA, map_location=device))
    model.eval()
    lp = calcular_priores(device)
    nombres = json.load(open(PART_FILE))["test"]
    out, t0 = [], time.time()
    for i, n in enumerate(nombres, 1):
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, n + ".jpg"))
        gt = cargar_gt(os.path.join(CARPETA_ANOTACIONES, n + ".xml"))
        t1 = time.time()
        cajas, _ = proponer(img)
        t2 = time.time()
        preds = clasificar(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cajas, model, device, lp) if cajas else []
        t3 = time.time()
        out.append({"nombre": n, "gt": [{"clase": o["clase"], "bbox": [int(v) for v in o["bbox"]]} for o in gt],
                    "prop": [[int(v) for v in c] + [int(p), float(cf) if E("ER_DECIMALES") == "completo" else round(float(cf), 5)] for c, (p, cf) in zip(cajas, preds)],
                    "t_prop": t2 - t1, "t_vit": t3 - t2})
        if i % 100 == 0:
            print(f"  {i}/{len(nombres)} ({time.time() - t0:.0f} s)", flush=True)
    json.dump(out, open(CACHE, "w"))
    print("guardado", CACHE)


def recortes():
    import torch
    from torch.utils.data import DataLoader
    from train_8clases import DatasetParticulas, transform_val, construir_modelo, SALIDA, DATASET
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = construir_modelo(device)
    model.load_state_dict(torch.load(SALIDA, map_location=device))
    model.eval()
    datos = json.load(open(DATASET))["test"]
    dl = DataLoader(DatasetParticulas(datos, False, transform_val), batch_size=64, shuffle=False)
    preds = []
    with torch.no_grad():
        for x, _ in dl:
            preds += model(x.to(device)).argmax(1).cpu().tolist()
    json.dump([{"imagen": m["imagen"], "y": m["etiqueta"], "p": p} for m, p in zip(datos, preds)],
              open(CACHE_REC, "w"))
    print("guardado", CACHE_REC, len(preds))


def recolectar_yolo(pesos):
    """Detecciones de la linea base YOLO en test (confianza minima 0.05), mismo formato que la cache."""
    from ultralytics import YOLO
    from propuestas import cargar_gt, CARPETA_IMAGENES, CARPETA_ANOTACIONES
    modelo = YOLO(pesos)
    nombres = json.load(open(PART_FILE))["test"]
    out, t0 = [], time.time()
    for i, n in enumerate(nombres, 1):
        r = modelo.predict(os.path.join(CARPETA_IMAGENES, n + ".jpg"), imgsz=800, conf=CONF_MIN_AP,
                           iou=0.7, max_det=1000, verbose=False)[0]
        dets = [{"bbox": [int(round(v)) for v in b], "clase": CLASES[int(c)], "confianza": round(float(s), 5)}
                for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        gt = cargar_gt(os.path.join(CARPETA_ANOTACIONES, n + ".xml"))
        out.append({"nombre": n, "gt": [{"clase": o["clase"], "bbox": [int(v) for v in o["bbox"]]} for o in gt],
                    "dets": dets, "t": r.speed})
        if i % 200 == 0:
            print(f"  {i}/{len(nombres)} ({time.time() - t0:.0f} s)", flush=True)
    json.dump(out, open(CACHE_YOLO, "w"))
    print("guardado", CACHE_YOLO)


# ------------------------------------------------------------------ utilidades
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def ic(valores):
    v = np.array(valores, dtype=float)
    v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def boot(por_imagen, fn):
    """por_imagen: lista de dicts de conteos por imagen; fn(suma) -> metrica. IC 95 % remuestreando imagenes."""
    n = len(por_imagen)
    claves = sorted({k for d in por_imagen for k in d})
    M = np.array([[d.get(k, 0) for k in claves] for d in por_imagen], dtype=float)
    res = []
    for _ in range(B):
        s = M[rng.integers(0, n, n)].sum(0)
        res.append(fn(dict(zip(claves, s))))
    return ic(res)


def finales(prop, umbral):
    from detectar import nms, IOU_NMS
    crudas = [{"bbox": p[:4], "clase": CLASES_8[p[4]], "confianza": p[5]}
              for p in prop if p[4] != 7 and p[5] >= umbral]
    return nms(crudas, IOU_NMS)


def emparejar_conteo(dets, gt):
    from evaluar_conteo import clasificar_detecciones
    return clasificar_detecciones(dets, gt)


def ap_voc(dets_por_img, gt_por_img, clase):
    """AP@0.5 (interpolacion en todos los puntos), emparejamiento uno a uno por clase."""
    lista, n_gt = [], 0
    for k, (dets, gt) in enumerate(zip(dets_por_img, gt_por_img)):
        g = [o["bbox"] for o in gt if o["clase"] == clase]
        n_gt += len(g)
        for d in dets:
            if d["clase"] == clase:
                lista.append((d["confianza"], k, d["bbox"]))
    if n_gt == 0:
        return np.nan
    lista.sort(key=lambda x: -x[0])
    usados = defaultdict(set)
    tp = []
    for _, k, b in lista:
        g = [o["bbox"] for o in gt_por_img[k] if o["clase"] == clase]
        mejor, mj = 0.5, None
        for j, gb in enumerate(g):
            v = iou(b, gb)
            if v >= mejor and j not in usados[k]:
                mejor, mj = v, j
        if mj is None:
            tp.append(0)
        else:
            usados[k].add(mj)
            tp.append(1)
    tp = np.array(tp)
    if not len(tp):
        return 0.0
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def fmt(x, a, b, pct=True):
    return f"{x*100:.1f} ({a*100:.1f}–{b*100:.1f})" if pct else f"{x:.3f} ({a:.3f}–{b:.3f})"


# ------------------------------------------------------------------ analisis
def evaluar_detector(imgs, dets_fn, nombre, out, con_etapas=False, umbral=None):
    """imgs: lista con nombre y gt (y prop si con_etapas). dets_fn(img, umbral) -> detecciones."""
    UMBRAL = umbral if umbral is not None else globals()["UMBRAL"]
    por_img = []  # conteos por imagen para el bootstrap
    etapas = Counter()
    mae = defaultdict(list)
    for im in imgs:
        a = aumento(im["nombre"])
        clases_a = CLASES_POR_AUMENTO[a]
        gt = [o for o in im["gt"] if o["clase"] in clases_a]
        dets = [d for d in dets_fn(im, UMBRAL) if d["clase"] in clases_a]
        cont = Counter()
        for o in gt:
            cont[f"gt_{o['clase']}"] += 1
        for d in dets:
            cont[f"det_{d['clase']}"] += 1
        for d, cub in emparejar_conteo(dets, im["gt"]):
            if cub == "acierto":
                cont[f"tp_{d['clase']}"] += 1
        if con_etapas:
            for o in gt:
                cubren = [p for p in im["prop"] if iou(p[:4], o["bbox"]) >= 0.5]
                if cubren:
                    cont[f"s1_{o['clase']}"] += 1
        por_img.append(cont)
        for c in clases_a:
            mae[c].append(abs(cont[f"det_{c}"] - cont[f"gt_{c}"]))
    tot = Counter()
    for c in por_img:
        tot.update(c)
    out.append(f"\n### {nombre}: por clase, en su aumento (confianza ≥ {UMBRAL}, IoU ≥ 0.5)\n")
    cab = "| clase | anotadas |" + (" exh. etapa 1 (IC 95 %) |" if con_etapas else "") + \
          " exhaustividad (IC 95 %) | precisión (IC 95 %) | EAM del conteo por imagen |"
    out.append(cab)
    out.append("|" + "---|" * (cab.count("|") - 1))
    filas = {}
    for c in CLASES + ["TOTAL"]:
        ks = CLASES if c == "TOTAL" else [c]
        g = sum(tot[f"gt_{k}"] for k in ks)
        t = sum(tot[f"tp_{k}"] for k in ks)
        dd = sum(tot[f"det_{k}"] for k in ks)
        r = t / g if g else np.nan
        p = t / dd if dd else np.nan
        rl, rh = boot(por_img, lambda s: sum(s.get(f"tp_{k}", 0) for k in ks) / max(1, sum(s.get(f"gt_{k}", 0) for k in ks)))
        pl, ph = boot(por_img, lambda s: sum(s.get(f"tp_{k}", 0) for k in ks) / max(1, sum(s.get(f"det_{k}", 0) for k in ks)))
        fila = f"| {c} | {g:,} |"
        if con_etapas:
            s1 = sum(tot[f"s1_{k}"] for k in ks)
            sl, sh = boot(por_img, lambda s: sum(s.get(f"s1_{k}", 0) for k in ks) / max(1, sum(s.get(f"gt_{k}", 0) for k in ks)))
            fila += f" {fmt(s1 / g, sl, sh)} |"
            filas[c] = {"s1": s1 / g}
        m = np.mean([x for k in ks for x in mae[k]]) if c != "TOTAL" else np.nan
        fila += f" {fmt(r, rl, rh)} | {fmt(p, pl, ph)} | {'' if c == 'TOTAL' else f'{m:.2f}'} |"
        out.append(fila)
        filas.setdefault(c, {}).update({"recall": r, "precision": p, "ic_r": (rl, rh), "ic_p": (pl, ph),
                                        "mae": None if c == "TOTAL" else m})
    return filas


def ap_por_clase(imgs, dets_fn, nombre, out):
    out.append(f"\n### {nombre}: AP@0.5 por clase, en su aumento (confianza mínima {CONF_MIN_AP})\n")
    out.append("| clase | AP@0.5 |")
    out.append("|---|---|")
    aps = {}
    for c in CLASES:
        sel = [im for im in imgs if aumento(im["nombre"]) == AUMENTO_DE[c]]
        dets = [[d for d in dets_fn(im, CONF_MIN_AP) if d["clase"] == c] for im in sel]
        gts = [[o for o in im["gt"] if o["clase"] == c] for im in sel]
        aps[c] = ap_voc(dets, gts, c)
        out.append(f"| {c} | {aps[c]*100:.1f} |")
    m = np.nanmean(list(aps.values()))
    out.append(f"| **mAP@0.5** | **{m*100:.1f}** |")
    aps["mAP"] = m
    return aps


def analizar():
    out = ["# Evaluación para la revisión del artículo (split de prueba)\n"]
    res = {}
    # ---- clasificador en recortes anotados, con IC por imagen
    if os.path.exists(CACHE_REC):
        rec = json.load(open(CACHE_REC))
        por_img = defaultdict(Counter)
        for r in rec:
            por_img[r["imagen"]][f"n_{r['y']}"] += 1
            por_img[r["imagen"]][f"pred_{r['p']}"] += 1
            if r["y"] == r["p"]:
                por_img[r["imagen"]][f"ok_{r['y']}"] += 1
        lista = list(por_img.values())
        tot = Counter()
        for c in lista:
            tot.update(c)
        out.append("\n## Clasificador ViT sobre recortes anotados (IC 95 %, bootstrap por imagen)\n")
        out.append("| clase | precisión | exhaustividad | F1 | n |")
        out.append("|---|---|---|---|---|")
        res["recortes"] = {}
        for i, c in enumerate(CLASES_8):
            n, ok, pr = tot[f"n_{i}"], tot[f"ok_{i}"], tot[f"pred_{i}"]
            P, R = ok / pr, ok / n
            F = 2 * P * R / (P + R)
            pl, ph = boot(lista, lambda s, i=i: s.get(f"ok_{i}", 0) / max(1, s.get(f"pred_{i}", 0)))
            rl, rh = boot(lista, lambda s, i=i: s.get(f"ok_{i}", 0) / max(1, s.get(f"n_{i}", 0)))
            fl, fh = boot(lista, lambda s, i=i: (lambda p, r: 2 * p * r / (p + r) if p + r else 0)(
                s.get(f"ok_{i}", 0) / max(1, s.get(f"pred_{i}", 0)), s.get(f"ok_{i}", 0) / max(1, s.get(f"n_{i}", 0))))
            out.append(f"| {c} | {fmt(P, pl, ph, False)} | {fmt(R, rl, rh, False)} | {fmt(F, fl, fh, False)} | {n:,} |")
            res["recortes"][c] = {"P": (P, pl, ph), "R": (R, rl, rh), "F1": (F, fl, fh), "n": n}
        acc = sum(tot[f"ok_{i}"] for i in range(8)) / sum(tot[f"n_{i}"] for i in range(8))
        al, ah = boot(lista, lambda s: sum(s.get(f"ok_{i}", 0) for i in range(8)) / max(1, sum(s.get(f"n_{i}", 0) for i in range(8))))
        out.append(f"\nExactitud: {fmt(acc, al, ah)} % · recortes: {sum(tot[f'n_{i}'] for i in range(8)):,}")
        res["recortes"]["exactitud"] = (acc, al, ah)

    if os.path.exists(CACHE):
        imgs = json.load(open(CACHE))
        # ---- clasificador sobre TODAS las propuestas de prueba (matriz 8x8)
        conf = np.zeros((8, 8), dtype=int)
        ignoradas = 0
        for im in imgs:
            for p in im["prop"]:
                mejor, cls = 0.0, None
                for o in im["gt"]:
                    v = iou(p[:4], o["bbox"])
                    if v > mejor:
                        mejor, cls = v, o["clase"]
                if mejor >= 0.5:
                    y = CLASES_8.index(cls)
                elif mejor < 0.3:
                    y = 7
                else:
                    ignoradas += 1
                    continue
                conf[y, p[4]] += 1
        n_prop = sum(len(im["prop"]) for im in imgs)
        out.append(f"\n## Clasificador sobre todas las propuestas de prueba ({n_prop:,} propuestas; "
                   f"IoU ≥ 0.5 → clase de la anotación, IoU < 0.3 → fondo, intermedias ignoradas: {ignoradas:,})\n")
        out.append("Filas = etiqueta, columnas = predicción del ViT (con priores, sin umbral de confianza).\n")
        out.append("| | " + " | ".join(CLASES_8) + " | exhaustividad |")
        out.append("|---|" + "---|" * 9)
        for i, c in enumerate(CLASES_8):
            out.append(f"| {c} | " + " | ".join(f"{v:,}" for v in conf[i]) + f" | {conf[i, i] / max(1, conf[i].sum()):.1%} |")
        out.append("| precisión | " + " | ".join(f"{conf[j, j] / max(1, conf[:, j].sum()):.1%}" for j in range(8)) + " | |")
        fondo_frac = conf[7].sum() / conf.sum()
        out.append(f"\nFracción de fondo entre las propuestas etiquetadas: {fondo_frac:.1%}")
        res["matriz"] = conf.tolist()
        res["fondo_frac"] = fondo_frac
        res["n_prop"] = n_prop
        res["ignoradas"] = ignoradas
        tp = np.mean([im["t_prop"] for im in imgs])
        tv = np.mean([im["t_vit"] for im in imgs])
        out.append(f"\nTiempo medio por imagen: etapa 1 {tp*1000:.0f} ms, ViT {tv*1000:.0f} ms "
                   f"({n_prop / len(imgs):.0f} propuestas por imagen)")
        res["tiempos"] = (tp, tv, n_prop / len(imgs))
        ft = os.path.join(SAL, "tiempos.json")
        if os.path.exists(ft):  # medidos con la GPU libre (tiempos.py)
            T = json.load(open(ft))
            res["tiempos"] = (T["t_prop"], T["t_vit"], n_prop / len(imgs))
            res["t_yolo"] = T["t_yolo"]
            res["gpu"] = T["gpu"]
            out.append(f"Tiempos con GPU libre ({T['gpu']}, {T['n']} imagenes): etapa 1 {T['t_prop']*1000:.0f} ms, "
                       f"ViT {T['t_vit']*1000:.0f} ms, YOLO {T['t_yolo']*1000:.0f} ms")
        # ---- detector completo
        dets_fn = lambda im, u: finales(im["prop"], u)
        res["dos_etapas"] = evaluar_detector(imgs, dets_fn, "Detector de dos etapas (ViT)", out, con_etapas=True)
        # perdida en la etapa 2: categorias para las anotaciones que la etapa 1 si cubrio
        out.append("\n### Dónde se pierden las partículas que la etapa 1 sí propuso (confianza ≥ 0.80)\n")
        out.append("| clase | cubiertas por la etapa 1 | detectadas | → fondo | → otra clase | confianza < 0.80 | caja o NMS |")
        out.append("|---|---|---|---|---|---|---|")
        res["perdidas"] = {}
        for c in CLASES:
            cnt = Counter()
            for im in imgs:
                if aumento(im["nombre"]) != AUMENTO_DE[c]:
                    continue
                dets = [d for d in finales(im["prop"], UMBRAL) if d["clase"] in CLASES_POR_AUMENTO[aumento(im["nombre"])]]
                aciertos = [d for d, cub in emparejar_conteo(dets, im["gt"]) if cub == "acierto" and d["clase"] == c]
                for o in im["gt"]:
                    if o["clase"] != c:
                        continue
                    cubren = sorted([p for p in im["prop"] if iou(p[:4], o["bbox"]) >= 0.5], key=lambda p: -iou(p[:4], o["bbox"]))
                    if not cubren:
                        continue
                    cnt["cub"] += 1
                    if any(iou(d["bbox"], o["bbox"]) >= 0.5 for d in aciertos):
                        cnt["det"] += 1
                        continue
                    p = cubren[0]
                    if p[4] == 7:
                        cnt["fondo"] += 1
                    elif CLASES_8[p[4]] != c:
                        cnt["otra"] += 1
                    elif p[5] < UMBRAL:
                        cnt["conf"] += 1
                    else:
                        cnt["nms"] += 1
            k = max(1, cnt["cub"])
            out.append(f"| {c} | {cnt['cub']:,} | {cnt['det']/k:.0%} | {cnt['fondo']/k:.0%} | {cnt['otra']/k:.0%} | "
                       f"{cnt['conf']/k:.0%} | {cnt['nms']/k:.0%} |")
            res["perdidas"][c] = dict(cnt)
        res["ap_dos_etapas"] = ap_por_clase(imgs, dets_fn, "Detector de dos etapas (ViT)", out)

    _dr = E("ER_DIR_RESNET") or SAL
    cres = os.path.join(_dr, "cache_test_resnet.json")
    crec = os.path.join(_dr, "cache_test_recortes_resnet.json")
    if CON_RESNET and os.path.exists(crec):
        rr = json.load(open(crec))
        ok = sum(r["y"] == r["p"] for r in rr)
        f1s = []
        for i in range(8):
            tp = sum(1 for r in rr if r["y"] == i and r["p"] == i)
            pp = sum(1 for r in rr if r["p"] == i)
            nn_ = sum(1 for r in rr if r["y"] == i)
            P, R = (tp / pp if pp else 0), (tp / nn_ if nn_ else 0)
            f1s.append(2 * P * R / (P + R) if P + R else 0)
        out.append(f"\n## ResNet-50 sobre recortes anotados: exactitud {ok / len(rr):.2%}, F1 macro {np.mean(f1s):.3f} "
                   f"(" + ", ".join(f"{c} {f:.3f}" for c, f in zip(CLASES_8, f1s)) + ")")
        res["resnet_recortes"] = {"exactitud": ok / len(rr), "f1_macro": float(np.mean(f1s)),
                                  "f1": dict(zip(CLASES_8, f1s))}
    if CON_RESNET and os.path.exists(cres):
        rimgs = json.load(open(cres))
        fnr = lambda im, u: finales(im["prop"], u)
        res["resnet"] = evaluar_detector(rimgs, fnr, "Dos etapas con ResNet-50", out, con_etapas=False)
        res["ap_resnet"] = ap_por_clase(rimgs, fnr, "Dos etapas con ResNet-50", out)

    if os.path.exists(CACHE_YOLO):
        yimgs = json.load(open(CACHE_YOLO))
        fn = lambda im, u: [d for d in im["dets"] if d["confianza"] >= u]
        res["yolo_025"] = evaluar_detector(yimgs, fn, "YOLO11s (umbral 0.25, el predeterminado)", out, umbral=0.25)
        res["yolo_080"] = evaluar_detector(yimgs, fn, "YOLO11s (umbral 0.80, el del detector de dos etapas)", out, umbral=0.80)
        res["ap_yolo"] = ap_por_clase(yimgs, fn, "YOLO11s", out)
        ty = [im["t"] for im in yimgs]
        out.append(f"\nTiempo medio YOLO por imagen: {np.mean([t['preprocess'] + t['inference'] + t['postprocess'] for t in ty]):.0f} ms")

    open(REPORTE, "w", encoding="utf-8").write("\n".join(out) + "\n")
    json.dump(res, open(RESULTADOS, "w"), indent=1, default=float)
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolectar", action="store_true")
    ap.add_argument("--recortes", action="store_true")
    ap.add_argument("--analizar", action="store_true")
    ap.add_argument("--yolo", type=str, default=None, help="pesos best.pt de la linea base")
    a = ap.parse_args()
    if a.yolo:
        recolectar_yolo(a.yolo)
    if a.recolectar:
        recolectar()
    if a.recortes:
        recortes()
    if a.analizar:
        analizar()
