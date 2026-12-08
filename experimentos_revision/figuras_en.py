"""Figuras en ingles para el articulo: flujo del detector (fig_pipeline_en.png) y ejemplos
cualitativos de aciertos, falsos positivos y omisiones (fig_ejemplos_en.png)."""
import json
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

SAL = os.path.join(RAIZ, "experimentos_revision")
FONDO, BORDE, RESALTE, AZUL = "#eef1f7", "#222222", "#b0cff7", "#1f5ba8"


def caja(ax, x, y, w, h, titulo, texto, color=FONDO, borde=BORDE, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=color, ec=borde, lw=lw))
    ax.text(x + w / 2, y + h * 0.72, titulo, ha="center", va="center", fontsize=11.5, weight="bold")
    ax.text(x + w / 2, y + h * 0.31, texto, ha="center", va="center", fontsize=9.6, linespacing=1.25)


def flecha(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=1.4, color=BORDE))


def pipeline(prop_por_imagen):
    fig, ax = plt.subplots(figsize=(12, 5.4), dpi=200)
    ax.set_xlim(0, 4.2)
    ax.set_ylim(0, 1.95)
    ax.axis("off")
    w, h, xs = 0.86, 0.42, [0.05, 1.10, 2.15, 3.20]
    y1, y2, y3 = 1.42, 0.78, 0.14
    fila1 = [("Input image", "microscope field\n(800 px, longer side)"),
             ("Binarization", "grayscale · CLAHE ·\nGaussian blur · Otsu ·\nopening and closing"),
             ("Three detectors", "connected components ·\nwatershed · MSER"),
             ("Proposal fusion", "NMS (IoU 0.55) ·\nbox expansion × 1.25")]
    for x, (t, s) in zip(xs, fila1):
        caja(ax, x, y1, w, h, t, s)
    for i in range(3):
        flecha(ax, (xs[i] + w, y1 + h / 2), (xs[i + 1], y1 + h / 2))
    fila2 = [("Filter", "discard background and\nconfidence < 0.80"),
             ("Logit adjustment", "logits + log π(class)\n→ softmax"),
             ("ViT-B/16", "16 × 16 patches ·\n12 layers · 8-way head"),
             ("Crop per proposal", "resize to 224 × 224\nand normalize")]
    for x, (t, s) in zip(xs, fila2):
        es_vit = t.startswith("ViT")
        caja(ax, x, y2, w, h, t, s, color=RESALTE if es_vit else FONDO, borde=AZUL if es_vit else BORDE,
             lw=3.2 if es_vit else 1.6)
    flecha(ax, (xs[3] + w / 2, y1), (xs[3] + w / 2, y2 + h))
    for i in (3, 2, 1):
        flecha(ax, (xs[i], y2 + h / 2), (xs[i - 1] + w, y2 + h / 2))
    fila3 = [("Final NMS", "IoU 0.20 ·\ncontainment 0.50"),
             ("Detections", "box · class · confidence"),
             ("Counts", "per class and field")]
    for x, (t, s) in zip(xs, fila3):
        caja(ax, x, y3, w, h, t, s)
    flecha(ax, (xs[0] + w / 2, y2), (xs[0] + w / 2, y3 + h))
    for i in range(2):
        flecha(ax, (xs[i] + w, y3 + h / 2), (xs[i + 1], y3 + h / 2))
    ax.text(2.1, 1.31, f"Stage 1 (OpenCV): about {prop_por_imagen:.0f} proposals per image are passed to Stage 2 (ViT)",
            ha="center", va="center", fontsize=10.5, style="italic")
    fig.savefig(os.path.join(SAL, "fig_pipeline_en.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ejemplos(nombres):
    import cv2
    sys.path.insert(0, os.path.join(RAIZ, "experimentos_revision"))
    from evaluar_revision import finales, iou, CLASES_POR_AUMENTO, aumento
    from evaluar_conteo import clasificar_detecciones
    cache = os.environ.get("FIG_CACHE") or os.path.join(SAL, "cache_test_dos_etapas.json")
    imgs = {im["nombre"]: im for im in json.load(open(cache))}
    fig, axs = plt.subplots(1, len(nombres), figsize=(6.2 * len(nombres), 4.9), dpi=200)
    for ax, n in zip(axs, nombres):
        im = imgs[n]
        a = aumento(n)
        img = cv2.cvtColor(cv2.imread(os.path.join("dataset/images", n + ".jpg")), cv2.COLOR_BGR2RGB)
        dets = [d for d in finales(im["prop"], 0.80) if d["clase"] in CLASES_POR_AUMENTO[a]]
        gt = [o for o in im["gt"] if o["clase"] in CLASES_POR_AUMENTO[a]]
        cub = clasificar_detecciones(dets, im["gt"])
        aciertos = [d for d, c in cub if c == "acierto"]
        ax.imshow(img)
        for d, c in cub:
            x1, y1, x2, y2 = d["bbox"]
            col = "#2ca02c" if c == "acierto" else "#d62728"
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=1.6))
            ax.text(x1, y1 - 3, d["clase"], color=col, fontsize=7, weight="bold")
        for o in gt:
            if not any(iou(d["bbox"], o["bbox"]) >= 0.5 and d["clase"] == o["clase"] for d in aciertos):
                x1, y1, x2, y2 = o["bbox"]
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#ffbf00", lw=1.8, ls="--"))
        ax.set_title(f"{n} ({'high-power' if a == 'alto' else 'low-power'} field)", fontsize=11)
        ax.axis("off")
    h = [plt.Line2D([], [], color="#2ca02c", lw=2, label="correct detection"),
         plt.Line2D([], [], color="#d62728", lw=2, label="detection without matching annotation"),
         plt.Line2D([], [], color="#ffbf00", lw=2, ls="--", label="missed annotation")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(SAL, "fig_ejemplos_en.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "pipeline":
        pipeline(float(sys.argv[2]))
    else:
        ejemplos(sys.argv[2:])
