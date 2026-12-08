# Classical region proposals with a ViT versus a one-stage detector for urine sediment particles

Code and data split for the paper *"Classical Region Proposals with a Vision Transformer versus a One-Stage
Detector for Urine Sediment Particles under Incomplete Annotations"* (Vega-Román et al.).

The two-stage detector proposes regions with classical image processing (CLAHE, Otsu, connected components,
watershed, MSER) and classifies each crop with a ViT-B/16 into seven particle classes or background, with a
logit adjustment for class imbalance. It is compared with YOLO11s and with a ResNet-50 classifier on the
Urinary Sediment Dataset (USE).

Source comments and identifiers are in Spanish.

## Data split

- `split/train.txt` (3,763 images), `split/val.txt` (806), `split/test.txt` (807): one image name per line,
  without extension, as in the `Annotations` and `JPEGImages` folders of USE. The split is by image, drawn with
  a fixed seed.
- `particion.json`: the same split in the format read by the code.
- `etiquetas_fondo.json`: the 300 hand-labeled background candidates used to choose the background filter
  thresholds.
- The official split distributed with USE (`ImageSets/Main`) was also used (`variantes.py --preparar-oficial`).

USE is available at https://github.com/yxliang/Urinary-Sediment-Dataset. Place the images in `dataset/images`
and the VOC annotations in `dataset/annotations`.

## Pipeline

| File | Role |
|---|---|
| `propuestas.py` | Stage 1: classical region proposals |
| `detectar.py` | Complete detector: proposals, ViT with logit adjustment, threshold, final NMS |
| `preparar_datos.py` | Image-level split and annotated / mined-background crops |
| `filtrar_fondo.py` | Filtering of the mined background (Laplacian variance, edge fraction) |
| `train_8clases.py` | ViT-B/16 classifier (crop training) |
| `evaluar_conteo.py`, `auditar_fp.py` | Matching and counting helpers |
| `experimentos_revision/variantes.py` | Training variants (a)-(d), IoU-labeled proposals, seeds, official split |
| `experimentos_revision/evaluar_revision.py` | Evaluation protocol: per-magnification scoring, AP@0.5, bootstrap CIs, per-stage losses |
| `experimentos_revision/yolo_base.py`, `resnet_base.py` | YOLO11s and ResNet-50 baselines |
| `experimentos_revision/caja_nms.py` | Returned box and final NMS test, without retraining |
| `experimentos_revision/tiempos.py`, `figuras_en.py`, `resumen_oficial.py` | Timing, figures, official-split summary |

## Reproducing the main results

Run from the repository root (Python 3, CUDA GPU recommended):

```bash
pip install -r requirements.txt

# crops and mined background, then the background filter (thresholds in the paper)
python preparar_datos.py
python filtrar_fondo.py --puntuar
python filtrar_fondo.py --aplicar --lap-max 70 --bordes-max 0.06

# first model (crop training); its test run also caches the Stage 1 proposals used by every variant
python train_8clases.py

# Stage 1 proposals on the test images and IoU-labeled proposals for training
python experimentos_revision/evaluar_revision.py --recolectar --recortes
python experimentos_revision/variantes.py --preparar-iou

# main model, variant (d): IoU-labeled proposals + full augmentation, seeds 0-2
python experimentos_revision/variantes.py --entrenar comb_s0 --aug completo --datos iou --semilla 0
python experimentos_revision/variantes.py --evaluar comb_s0

# baselines
python experimentos_revision/yolo_base.py --preparar
python experimentos_revision/yolo_base.py --entrenar --epocas 30
python experimentos_revision/evaluar_revision.py --yolo experimentos_revision/yolo_runs/yolo11s_use/weights/best.pt
python experimentos_revision/resnet_base.py --entrenar --propuestas

# tables (per-class recall, precision, AP@0.5, per-stage losses)
ER_CACHE=experimentos_revision/variantes/comb_s0_cache.json \
ER_CACHE_REC=experimentos_revision/variantes/comb_s0_rec.json \
python experimentos_revision/evaluar_revision.py --analizar
```

Set `PARTICION=oficial` to run `variantes.py` and `yolo_base.py` on the official USE split, and `VAR_FP=1` to
store confidences without rounding (the paper reports unrounded confidences: rounding before the final NMS
creates ties at 1.0 and changes which box is kept).

## Notes

Annotations in USE are incomplete, so precision against them is a lower bound. Each class is scored only in the
magnification in which USE annotates it (high-power or low-power images).
