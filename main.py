"""Tree detection and counting.

python main.py                    run both sample datasets
python main.py --input my.png     run your own top-down image
python main.py --model pretrained use the unchanged DeepForest model
python main.py --full             evaluate on all 194 test images (internet, GPU advised)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from treecount import detector, io_utils, metrics

ROOT = Path(__file__).parent


def run_image(model, path, name, out, labels=None):
    image, geo = io_utils.read(path)
    boxes, scores = detector.detect(model, image)
    io_utils.save(out, name, image, boxes, scores, geo)
    print(f"\n[{name}] trees detected: {len(boxes)}")
    if geo:
        res = abs(geo[0].a)
        ha = image.shape[0] * image.shape[1] * res ** 2 / 10000
        print(f"  CRS {geo[1]}, {res} m/pixel, {ha:.2f} ha, {len(boxes) / ha:.0f} trees/ha")
    if labels is None:
        return None
    truth = pd.read_csv(labels)[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
    result = (len(metrics.match(boxes, scores, truth)), len(boxes), len(truth))
    s = metrics.summarize([result])
    print(f"  labelled: {result[2]}, matched: {result[0]}, precision {s['precision']:.2f}, "
          f"recall {s['recall']:.2f}, F1 {s['f1']:.2f}")
    return {"dataset": name, "labelled": result[2], "detected": result[1], "matched": result[0],
            "precision": s["precision"], "recall": s["recall"], "f1": s["f1"]}


def full_evaluation(model):
    from datasets import load_dataset
    results = []
    for r in load_dataset("CanopyRS/NeonTreeEvaluation", split="test", streaming=True):
        image = np.array(r["image"].convert("RGB"))
        ann = r["annotations"]
        truth = np.array(ann["bbox"], float).reshape(-1, 4)
        if len(truth):   # boxes may be stored as x, y, width, height
            area = np.array(ann["area"], float)
            wh = np.median(np.abs(truth[:, 2] * truth[:, 3] - area))
            xy = np.median(np.abs((truth[:, 2] - truth[:, 0]) * (truth[:, 3] - truth[:, 1]) - area))
            if wh < xy:
                truth[:, 2:] += truth[:, :2]
        boxes, scores = detector.detect(model, image)
        results.append((len(metrics.match(boxes, scores, truth)), len(boxes), len(truth)))
        if len(results) % 25 == 0:
            print(f"  {len(results)} images done")
    print(f"\nTest images: {len(results)}")
    for key, value in metrics.summarize(results).items():
        print(f"  {key}: {value:.3f}")


def main():
    p = argparse.ArgumentParser(description="Tree detection and counting")
    p.add_argument("--model", choices=["finetuned", "pretrained"], default="finetuned")
    p.add_argument("--input")
    p.add_argument("--output", default=str(ROOT / "outputs"))
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    try:
        model = detector.load(a.model)
    except Exception as e:
        sys.exit(f"Could not load the {a.model} model: {e}\nCheck your internet and that "
                 f"https://huggingface.co/{detector.REPO} is public. See README.md.")
    print(f"Model: {a.model}")
    if a.full:
        return full_evaluation(model)
    if a.input:
        run_image(model, a.input, Path(a.input).stem, a.output)
    else:
        rows = [run_image(model, ROOT / "data" / d / img, d, a.output, ROOT / "data" / d / "labels.csv")
                for d, img in [("sample1_OSBS", "image.tif"), ("sample2_SOAP", "image.png")]]
        pd.DataFrame(rows).to_csv(Path(a.output) / "sample_metrics.csv", index=False)
    print(f"\nResults saved in {a.output}")


if __name__ == "__main__":
    main()
