"""
caja_nms.py — Comentario #38 (ronda 2): ¿cuanto de la perdida despues de la etapa 1 se debe a la caja
expandida (x1.25) y a la NMS final? Sin reentrenar: reusa las predicciones guardadas.

  python experimentos_revision/caja_nms.py CACHE.json [SALIDA.json]

Para cada configuracion (caja devuelta: expandida o reducida a la original; NMS: IoU y contencion)
calcula exhaustividad, precision y mAP@0.5 con el mismo protocolo, y la exhaustividad de la etapa 1
midiendo la cobertura con la caja expandida y con la original.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluar_revision as ER  # noqa: E402
from propuestas import fraccion_contenida  # noqa: E402

EXP = 1.25


def reducir(b):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w, h = (b[2] - b[0]) / EXP / 2, (b[3] - b[1]) / EXP / 2
    return [int(round(cx - w)), int(round(cy - h)), int(round(cx + w)), int(round(cy + h))]


def nms(dets, t_iou, t_cont):
    fin = []
    for d in sorted(dets, key=lambda x: -x["confianza"]):
        if all(ER.iou(d["bbox"], f["bbox"]) <= t_iou and fraccion_contenida(d["bbox"], f["bbox"]) <= t_cont
               and fraccion_contenida(f["bbox"], d["bbox"]) <= t_cont for f in fin):
            fin.append(d)
    return fin


def main():
    imgs = json.load(open(sys.argv[1]))
    res = {}
    for caja in ("expandida", "original"):
        f = (lambda b: b) if caja == "expandida" else reducir
        for t_iou, t_cont in [(0.2, 0.5), (0.3, 0.7), (0.4, 1.01), (0.5, 1.01)]:
            def fn(im, u, f=f, t_iou=t_iou, t_cont=t_cont):
                crudas = [{"bbox": f(p[:4]), "clase": ER.CLASES_8[p[4]], "confianza": p[5]}
                          for p in im["prop"] if p[4] != 7 and p[5] >= u]
                return nms(crudas, t_iou, t_cont)
            out = []
            d = ER.evaluar_detector(imgs, fn, "x", out)
            ap = ER.ap_por_clase(imgs, fn, "x", out)
            k = f"{caja}|nms {t_iou}/{'sin' if t_cont > 1 else t_cont}"
            res[k] = {"recall": d["TOTAL"]["recall"], "precision": d["TOTAL"]["precision"], "mAP": ap["mAP"],
                      "recall_clase": {c: d[c]["recall"] for c in ER.CLASES}, "ap": ap}
            print(f"{k:28} exh {d['TOTAL']['recall']:.3f} prec {d['TOTAL']['precision']:.3f} mAP {ap['mAP']:.3f}", flush=True)
    # cobertura de la etapa 1 con cada caja
    for caja, f in (("expandida", lambda b: b), ("original", reducir)):
        g = c = 0
        for im in imgs:
            cl = ER.CLASES_POR_AUMENTO[ER.aumento(im["nombre"])]
            cajas = [f(p[:4]) for p in im["prop"]]
            for o in im["gt"]:
                if o["clase"] in cl:
                    g += 1
                    c += any(ER.iou(b, o["bbox"]) >= 0.5 for b in cajas)
        res[f"etapa1_{caja}"] = c / g
        print(f"etapa 1, caja {caja}: {c / g:.3f}")
    if len(sys.argv) > 2:
        json.dump(res, open(sys.argv[2], "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
