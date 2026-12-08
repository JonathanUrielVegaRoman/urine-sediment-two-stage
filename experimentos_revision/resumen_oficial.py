"""resumen_oficial.py — Metricas de YOLO11s y de la variante (d) en la particion oficial de USE
(268 imagenes de prueba), con el mismo protocolo. Escribe variantes_oficial/resumen.json."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluar_revision as ER  # noqa: E402

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "variantes_oficial")
res = {}
y = json.load(open(os.path.join(O, "cache_yolo.json")))
fy = lambda im, u: [d for d in im["dets"] if d["confianza"] >= u]  # noqa: E731
out = []
res["yolo"] = {"det": ER.evaluar_detector(y, fy, "YOLO11s oficial", out, umbral=0.25),
               "ap": ER.ap_por_clase(y, fy, "YOLO11s oficial", out)}
OD = O + "_fp" if os.environ.get("VAR_FP") == "1" else O  # confianzas sin redondear
d = json.load(open(os.path.join(OD, "comb_s0_cache.json")))
fd = lambda im, u: ER.finales(im["prop"], u)  # noqa: E731
res["d"] = {"det": ER.evaluar_detector(d, fd, "(d) oficial", out, con_etapas=True),
            "ap": ER.ap_por_clase(d, fd, "(d) oficial", out)}
res["n_img"] = len(d)
res["n_gt"] = sum(1 for im in d for o in im["gt"] if o["clase"] in ER.CLASES_POR_AUMENTO[ER.aumento(im["nombre"])])
json.dump(res, open(os.path.join(OD, "resumen.json"), "w"), indent=1, default=float)
print("\n".join(out))
