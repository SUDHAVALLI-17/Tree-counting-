# Automatic Tree Detection and Counting using Deep Learning
Kinshu Keshri, AD24B1034

Detects tree crowns in top-down RGB images, counts them, records positions, draws a
distribution map and, for GeoTIFFs, writes latitude/longitude as GeoJSON.

## Requirements
Python 3.11 to 3.13, internet on the first run, about 2 GB of free disk. A GPU is optional.

## Install (once)
    python -m venv .venv
    .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

## Run (single command)
    python main.py
On Windows you can instead double-click `run.bat` after installing (it uses the Python on PATH).

This runs both sample datasets and writes to `outputs/`: boxes and distribution plot (PNG),
tree table (CSV), GeoJSON for sample 1, and `sample_metrics.csv`.

## Model files (not in the ZIP because of size)
Downloaded automatically on the first run:
- Fine-tuned weights: https://huggingface.co/kinnnnnn11/tree-counter
- DeepForest base weights (Hugging Face) and ResNet-50 weights (download.pytorch.org)

## Other commands
    python main.py --input path/to/image.png
    python main.py --model pretrained
    python main.py --full        # all 194 test images; slow without a GPU

## Sample datasets (shipped with the DeepForest package, NEON imagery)
| Folder | Image | Labelled trees |
|---|---|---|
| data/sample1_OSBS | 400 x 400 GeoTIFF, UTM 17N, 0.1 m | 61 |
| data/sample2_SOAP | 400 x 400 PNG | 37 |

They demonstrate execution. The pretrained model may have seen them, so they are not an
independent accuracy test.

## Results on 194 test images (IoU 0.4)
| Method | Precision | Recall | F1 | Count MAE |
|---|---|---|---|---|
| Published DeepForest* | 0.659 | 0.790 | 0.719 | - |
| Pretrained | 0.781 | 0.609 | 0.684 | 9.18 |
| Fine-tuned (used here) | 0.788 | 0.614 | 0.690 | 9.13 |
| Fine-tuned, tuned thresholds | 0.858 | 0.539 | 0.662 | 12.93 |

*Weinstein et al., 2021; F1 calculated from its precision and recall. Settings differ.

## Training
`notebooks/training_experiments.ipynb` (Google Colab, T4 GPU) contains data preparation,
fine-tuning (8 epochs, batch 8, learning rate 0.0005) and the tuning experiments.
It is a record of experiments and is not needed to run the project.
Dataset: https://huggingface.co/datasets/CanopyRS/NeonTreeEvaluation

## Files
`main.py` entry point; `treecount/detector.py` model and inference; `treecount/metrics.py`
evaluation; `treecount/io_utils.py` reading and outputs.

## Limitations
Missed trees in dense or shaded canopy; top-down images only; boxes, not crown masks.

## Credits
Weinstein et al., DeepForest and the NeonTreeEvaluation benchmark.
