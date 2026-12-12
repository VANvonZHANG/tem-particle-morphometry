# Synthetic bright-field TEM example

The [synthetic TEM generator](../../scripts/generate_synthetic_tem.py) produced these four 768 × 768, 16-bit grayscale views at 16 nm per pixel. The set contains two membrane views, one copper-edge view, and an empty membrane control.

| File | Contents |
| --- | --- |
| `fields/` | Original synthetic TIFFs |
| `instances.coco.json` | Reference masks in the original image coordinates |
| `particles.truth.csv` | Reference annotations and their projected area and diameter |

The reference masks contain 56 annotated particles. The category names describe the synthetic generator's shapes and intensity models. The dataset is suited to checks of coordinates, calibration, and measurement. Performance on experimental specimens requires a separate evaluation.
