"""
evaluar_conteo.py — ¿Cuenta bien el detector? Conteo por imagen contra las
anotaciones del split de validacion.

Las reglas de ITU (api.py, REGLAS_ITU) no usan la exactitud de clasificacion:
usan CONTEOS por campo. Un detector que clasifica bien pero cuenta de mas
dispara el riesgo igual. Este script mide justo eso, por clase y para varios
umbrales de confianza, y cuanto cambia el riesgo que calcula la API.

Cada clase en su aumento
------------------------
Segun los autores del dataset (Kang et al., 2018, arXiv:1803.02699, §4.1),
eritrocitos, leucocitos, cristales, hongos y nucleos epiteliales se anotan solo
en campo de alto poder (archivos nh*), y celulas epiteliales y cilindros solo
en campo de bajo poder (nl*). Cada clase se califica solo en su aumento; las
detecciones de una clase en el otro aumento se reportan aparte.

Dos referencias, porque el XML no anota todo
--------------------------------------------
La auditoria a ciegas (auditar_fp.py + validar_etiquetado.py, 100 imagenes de
test a conf 0.80) encontro que ~63% de las detecciones huerfanas (sin ninguna
anotacion cerca) son particulas completas que el dataset no anoto. Por eso:

  * XML         conteo anotado. Es una cota INFERIOR del conteo real.
  * XML + aud.  XML mas las huerfanas que la auditoria estima completas, con
                la tasa de su clase predicha. Supone que esas particulas son de
                la clase predicha, asi que es una cota SUPERIOR optimista.

El conteo real queda entre las dos. Lo que esta fuera de discusion es el
sobreconteo por duplicados y fragmentos: esas cajas no son particulas nuevas.

Equivalencia con la API
-----------------------
La API detecta a conf 0.5 y el navegador recorta al umbral del deslizador
(80% para el riesgo). Recortar despues del NMS da lo mismo que detectar con
ese umbral: el NMS recorre por confianza descendente, asi que una caja bajo el
umbral nunca suprime a una que lo supera.

Uso:
    python evaluar_conteo.py --recolectar            # ~15-30 min con GPU
    python evaluar_conteo.py --recolectar --limite 50
    python evaluar_conteo.py --analizar              # rapido, sobre el cache
    python evaluar_conteo.py --analizar --umbral-riesgo 0.9
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from statistics import mean

import cv2
import torch

try:  # api.py is the web platform, not included in this repository
    from api import NOMBRES_ES, REGLAS_ITU, puntuar
except ImportError:
    NOMBRES_ES, REGLAS_ITU, puntuar = {}, {}, None
from auditar_fp import centro_dentro
from detectar import calcular_priores, detectar, CONTENCION_NMS, IOU_NMS
from propuestas import cargar_gt, iou, CARPETA_IMAGENES, CARPETA_ANOTACIONES
from train_8clases import construir_modelo, SALIDA, CLASES_8

PARTICION = "particion.json"
CACHE = "conteo_val.json"
REPORTE = os.path.join("reportes", "conteo_val.md")

# Auditoria a ciegas de los falsos positivos (ver validar_etiquetado.py).
CANDIDATOS = "fp_candidatos.json"
REETIQUETAS = "etiquetas_fp_v2.json"

CONF_RECOLECCION = 0.5          # la misma con la que detecta la API
UMBRALES = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
IOU_EMPAREJAR = 0.5
IOU_ROZA = 0.10                 # igual que auditar_fp.py

CLASES = [c for c in CLASES_8 if c != "fondo"]

# El dataset anota cada clase en un solo aumento (Kang et al., 2018, §4.1):
# celulas pequenas en campo de alto poder (archivos nh*), celulas epiteliales y
# cilindros en campo de bajo poder (nl*). Una clase fuera de su aumento nunca
# aparece en el XML, asi que ahi no se puede calificar.
CLASES_POR_AUMENTO = {
    "alto": ["eryth", "leuko", "mycete", "epithn", "cryst"],
    "bajo": ["epith", "cast"],
}
AUMENTO_DE = {c: a for a, cs in CLASES_POR_AUMENTO.items() for c in cs}
ORDEN_RIESGO = ["SIN RIESGO", "BAJO", "MODERADO", "ALTO"]


# =======================================================
# 1 — recolectar
# =======================================================
def recolectar(limite):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = construir_modelo(device)
    model.load_state_dict(torch.load(SALIDA, map_location=device))
    model.eval()
    log_priores = calcular_priores(device)

    with open(PARTICION) as f:
        nombres = json.load(f)["val"]
    if limite:
        nombres = nombres[:limite]

    print(f"\nDetectando sobre {len(nombres)} imagenes de val "
          f"(conf>={CONF_RECOLECCION}, NMS IoU {IOU_NMS} contencion {CONTENCION_NMS}), dispositivo {device}\n")
    imagenes = []
    for i, nombre in enumerate(nombres, 1):
        img = cv2.imread(os.path.join(CARPETA_IMAGENES, nombre + ".jpg"))
        if img is None:
            continue
        dets = detectar(img, model, device, log_priores,
                        umbral_conf=CONF_RECOLECCION, umbral_nms=IOU_NMS)
        imagenes.append({
            "nombre": nombre,
            "dimensiones": [img.shape[1], img.shape[0]],
            "gt": cargar_gt(os.path.join(CARPETA_ANOTACIONES, nombre + ".xml")),
            "dets": [{"clase": d["clase"], "bbox": [int(v) for v in d["bbox"]],
                      "confianza": d["confianza"]} for d in dets],
        })
        if i % 50 == 0:
            print(f"  {i}/{len(nombres)}")

    with open(CACHE, "w") as f:
        json.dump({"modelo": SALIDA, "conf": CONF_RECOLECCION, "nms": IOU_NMS, "contencion": CONTENCION_NMS,
                   "imagenes": imagenes}, f)
    print(f"\nGuardado: {CACHE}. Siguiente: python evaluar_conteo.py --analizar")


# =======================================================
# 2 — analizar
# =======================================================
def tasas_auditoria():
    """Fraccion de huerfanas que son particulas completas, por clase predicha.
    Misma cuenta que validar_etiquetado.py: dudosos fuera del denominador."""
    if not (os.path.exists(CANDIDATOS) and os.path.exists(REETIQUETAS)):
        return None
    with open(CANDIDATOS) as f:
        falsos = json.load(f)["falsos"]
    with open(REETIQUETAS) as f:
        etiquetas = json.load(f)
    indice = {f"{m['imagen']}|{','.join(map(str, m['bbox']))}": m for m in falsos}
    por_clase = defaultdict(Counter)
    for k, v in etiquetas.items():
        if k in indice:
            por_clase[indice[k]["clase_pred"]][v] += 1
    tasas = {}
    for c, cnt in por_clase.items():
        decididas = cnt["completa"] + cnt["fragmento"] + cnt["fondo"]
        if decididas:
            tasas[c] = cnt["completa"] / decididas
    return tasas


def clasificar_detecciones(dets, gt):
    """Cubeta de cada deteccion, con el emparejamiento de auditar_fp.py:
    uno a uno, la mas segura elige primero, IoU >= 0.5 sin mirar la clase.

    A diferencia de auditar_fp.py, separa dos casos que alli caen juntos en
    "duplicado": la caja sobre una anotacion que YA tomo otra deteccion
    (duplicado real) y la caja sobre una anotacion que nadie tomo pero con
    IoU < 0.5 (localizacion). Solo el primero es sobreconteo."""
    tomadas = set()
    cubetas = []
    for d in sorted(dets, key=lambda x: -x["confianza"]):
        mejor, mejor_iou, iou_max = None, 0.0, 0.0
        toca_tomada = toca_libre = False
        for j, o in enumerate(gt):
            v = iou(d["bbox"], o["bbox"])
            iou_max = max(iou_max, v)
            if v >= IOU_EMPAREJAR or centro_dentro(d["bbox"], o["bbox"]):
                if j in tomadas:
                    toca_tomada = True
                else:
                    toca_libre = True
            if v >= IOU_EMPAREJAR and j not in tomadas and v > mejor_iou:
                mejor, mejor_iou = j, v
        if mejor is not None:
            tomadas.add(mejor)
            if gt[mejor]["clase"] == d["clase"]:
                cubetas.append((d, "acierto"))
            else:
                cubetas.append((d, "otra_clase"))
        elif toca_tomada:
            # Otra deteccion ya conto esa particula: sobreconteo seguro.
            cubetas.append((d, "duplicado"))
        elif toca_libre:
            # Particula anotada que nadie mas tomo, con la caja corrida
            # (IoU < 0.5). Se cuenta una sola vez: no es sobreconteo.
            cubetas.append((d, "localizacion"))
        elif iou_max >= IOU_ROZA:
            cubetas.append((d, "geometria"))
        else:
            cubetas.append((d, "huerfana"))
    return cubetas


def conteo(lista):
    return Counter(x["clase"] for x in lista)


def a_espanol(conteos):
    return {NOMBRES_ES[c]: n for c, n in conteos.items() if c in NOMBRES_ES}


def aumento(nombre):
    """nh = campo de alto poder, nl = campo de bajo poder (prefijo del archivo)."""
    return "alto" if nombre.startswith("nh") else "bajo"


def analizar(umbral_riesgo):
    with open(CACHE) as f:
        datos = json.load(f)
    imagenes = datos["imagenes"]
    tasas = tasas_auditoria()
    lineas = []

    def out(texto=""):
        print(texto)
        lineas.append(texto)

    por_aumento = defaultdict(list)
    for im in imagenes:
        por_aumento[aumento(im["nombre"])].append(im)

    out("# Conteo del detector contra las anotaciones (split de validación)")
    out()
    out(f"- Imágenes: {len(imagenes)} ({len(por_aumento['alto'])} de alto poder `nh`, "
        f"{len(por_aumento['bajo'])} de bajo poder `nl`) · modelo `{datos['modelo']}` · "
        f"NMS IoU {datos['nms']}, contención {datos.get('contencion', 0.7)}")
    out(f"- Cada clase se evalúa solo en el aumento en que el dataset la anota "
        f"(Kang et al., 2018, §4.1): alto poder {', '.join(CLASES_POR_AUMENTO['alto'])}; "
        f"bajo poder {', '.join(CLASES_POR_AUMENTO['bajo'])}.")
    if tasas:
        out("- Tasa de huérfanas completas (auditoría a ciegas, test, conf 0.80): "
            + ", ".join(f"{c} {tasas[c]:.0%}" for c in CLASES if c in tasas))
    else:
        out("- Sin auditoría: solo se reporta la referencia XML.")

    # --- Detecciones fuera de su aumento -----------------------------------
    t = umbral_riesgo
    out()
    out(f"## Detecciones en un aumento donde su clase no se anota (conf {t:.2f})")
    out()
    out("No se pueden calificar con el XML: el dataset no anota esa clase en ese "
        "aumento. En la aplicación habría que ignorarlas o saber el aumento de la foto.")
    out()
    out("| aumento | detecciones/img | de clases anotadas | de clases no anotadas | detalle de las no anotadas |")
    out("|---|---:|---:|---:|---|")
    for a, ims in por_aumento.items():
        dentro = fuera = 0
        detalle = Counter()
        for im in ims:
            for d in im["dets"]:
                if d["confianza"] < t:
                    continue
                if d["clase"] in CLASES_POR_AUMENTO[a]:
                    dentro += 1
                else:
                    fuera += 1
                    detalle[d["clase"]] += 1
        n = len(ims)
        out(f"| {a} | {(dentro + fuera)/n:.1f} | {dentro/n:.1f} | {fuera/n:.1f} | "
            + ", ".join(f"{c} {k/n:.1f}" for c, k in detalle.most_common()) + " |")

    # --- Resumen por umbral, solo clases evaluables -------------------------
    out()
    out("## Totales por umbral de confianza (solo clases anotadas en cada aumento)")
    out()
    out("| aumento | conf | detectadas/img | XML/img | XML+aud./img | aciertos | duplicado | localización | geometría | huérfana |")
    out("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a, ims in por_aumento.items():
        n = len(ims)
        gt_img = sum(len(im["gt"]) for im in ims) / n
        for u in UMBRALES:
            cub = Counter()
            extra = 0.0
            total = 0
            for im in ims:
                dets = [d for d in im["dets"] if d["confianza"] >= u and d["clase"] in CLASES_POR_AUMENTO[a]]
                total += len(dets)
                for d, c in clasificar_detecciones(dets, im["gt"]):
                    cub[c] += 1
                    if c == "huerfana" and tasas:
                        extra += tasas.get(d["clase"], 0)
            tot = max(1, total)
            out(f"| {a} | {u:.2f} | {total/n:.1f} | {gt_img:.1f} | {gt_img + extra/n:.1f} | "
                + " | ".join(f"{cub[k]/tot:.0%}" for k in
                             ("acierto", "duplicado", "localizacion", "geometria", "huerfana"))
                + " |")

    # --- Por clase, al umbral del riesgo ----------------------------------
    out()
    out(f"## Por clase, en su aumento, a confianza {t:.2f} (la que usa el riesgo)")
    out()
    out("Error por imagen = detectadas − anotadas. Sesgo = error medio; "
        "EAM = error absoluto medio. Con «XML+aud.» la referencia incluye las "
        "huérfanas que la auditoría estima completas.")
    out()
    out("| clase | aumento | imágenes | det/img | XML/img | sesgo XML | EAM XML | XML+aud./img | sesgo XML+aud. | recall | precisión estricta |")
    out("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    resumen = {}   # nombre de imagen -> (conteo modelo, conteo XML, conteo XML+aud., aciertos)
    for a, ims in por_aumento.items():
        for im in ims:
            dets = [d for d in im["dets"] if d["confianza"] >= t and d["clase"] in CLASES_POR_AUMENTO[a]]
            ref_aud = defaultdict(float, conteo(im["gt"]))
            aciertos = Counter()
            for d, c in clasificar_detecciones(dets, im["gt"]):
                if c == "huerfana" and tasas:
                    ref_aud[d["clase"]] += tasas.get(d["clase"], 0)
                if c == "acierto":
                    aciertos[d["clase"]] += 1
            resumen[im["nombre"]] = (conteo(dets), conteo(im["gt"]), ref_aud, aciertos)

    for c in CLASES:
        a = AUMENTO_DE[c]
        filas = [resumen[im["nombre"]] for im in por_aumento[a]]
        det = [m[c] for m, _, _, _ in filas]
        xml = [g[c] for _, g, _, _ in filas]
        aud = [x[c] for _, _, x, _ in filas]
        ac = sum(x[c] for _, _, _, x in filas)
        err = [d - x for d, x in zip(det, xml)]
        err_aud = [d - x for d, x in zip(det, aud)]
        out(f"| {c} | {a} | {len(filas)} | {mean(det):.2f} | {mean(xml):.2f} | {mean(err):+.2f} | "
            f"{mean(abs(e) for e in err):.2f} | {mean(aud):.2f} | {mean(err_aud):+.2f} | "
            f"{ac/sum(xml) if sum(xml) else 0:.0%} | {ac/sum(det) if sum(det) else 0:.0%} |")

    # --- Reglas de ITU ------------------------------------------------------
    out()
    out(f"## Reglas de ITU de la API, cada una en su aumento, a confianza {t:.2f}")
    out()
    out("| regla | aumento | dispara (modelo) | dispara (XML) | dispara (XML+aud.) | concordancia con XML | modelo sí / XML no | modelo no / XML sí |")
    out("|---|---|---:|---:|---:|---:|---:|---:|")
    codigo = {v: k for k, v in NOMBRES_ES.items()}
    for nombre, regla in REGLAS_ITU.items():
        c = codigo[nombre]
        a = AUMENTO_DE[c]
        u = regla["umbral"]
        filas = [resumen[im["nombre"]] for im in por_aumento[a]]
        n = len(filas)
        m = [mo[c] >= u for mo, _, _, _ in filas]
        x = [g[c] >= u for _, g, _, _ in filas]
        au = [r[c] >= u for _, _, r, _ in filas]
        out(f"| {nombre} ≥ {u} | {a} | {sum(m)/n:.0%} | {sum(x)/n:.0%} | {sum(au)/n:.0%} | "
            f"{sum(mi == xi for mi, xi in zip(m, x))/n:.0%} | "
            f"{sum(mi and not xi for mi, xi in zip(m, x))} | "
            f"{sum(xi and not mi for mi, xi in zip(m, x))} |")

    ims = por_aumento["alto"]
    n = len(ims)
    out()
    out(f"## Riesgo de la API en alto poder: modelo (filas) contra XML (columnas), a confianza {t:.2f}")
    out()
    out("Solo con las reglas de alto poder (Leucocito, Hongo, Eritrocito). La de "
        "Cilindro se evalúa en bajo poder, en otra imagen: la API las suma como si "
        "fueran el mismo campo, y no lo son.")
    out()
    matriz = Counter()
    for im in ims:
        mo, g, _, _ = resumen[im["nombre"]]
        matriz[(puntuar(a_espanol(mo))[0], puntuar(a_espanol(g))[0])] += 1
    out("| modelo \\ XML | " + " | ".join(ORDEN_RIESGO) + " | total |")
    out("|---|" + "---:|" * (len(ORDEN_RIESGO) + 1))
    for r in ORDEN_RIESGO:
        fila = [matriz[(r, x)] for x in ORDEN_RIESGO]
        out(f"| **{r}** | " + " | ".join(map(str, fila)) + f" | {sum(fila)} |")
    col = [sum(matriz[(r, x)] for r in ORDEN_RIESGO) for x in ORDEN_RIESGO]
    out("| total | " + " | ".join(map(str, col)) + f" | {n} |")
    iguales = sum(matriz[(r, r)] for r in ORDEN_RIESGO)
    arriba = sum(v for (r, x), v in matriz.items() if ORDEN_RIESGO.index(r) > ORDEN_RIESGO.index(x))
    out()
    out(f"Mismo nivel: {iguales/n:.0%} · modelo más alto que el XML: {arriba/n:.0%} · "
        f"modelo más bajo: {(n - iguales - arriba)/n:.0%}")

    os.makedirs(os.path.dirname(REPORTE), exist_ok=True)
    with open(REPORTE, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    print(f"\nGuardado: {REPORTE}")


def main():
    # La consola de Windows (cp1252) no imprime algunos caracteres del reporte.
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolectar", action="store_true")
    ap.add_argument("--analizar", action="store_true")
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--umbral-riesgo", type=float, default=0.8)
    args = ap.parse_args()

    if args.recolectar:
        recolectar(args.limite)
    if args.analizar:
        analizar(args.umbral_riesgo)
    if not (args.recolectar or args.analizar):
        print("Indica --recolectar y/o --analizar")


if __name__ == "__main__":
    main()
