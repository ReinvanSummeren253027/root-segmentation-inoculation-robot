"""Score the trained model on the held-out validation patches.

    uv run python scripts/evaluate.py

Reports pixel precision, recall, F1 and IoU at a range of thresholds, so the number in
the README can be checked rather than taken on trust. The counts are summed over every
patch and the metrics computed once at the end: averaging per-patch F1 instead would let
the many near-empty patches dominate a score that is supposed to be about roots.

This reads the same validation split `train.py` used, which is recorded in
`data/patches/dataset.json`. It is a held-out split, not a separate test set, so treat
the numbers as what they are.
"""

import argparse
import json
from pathlib import Path

import torch

import _bootstrap  # noqa: F401  (puts src/ on the path)
from rootcv.s2_segmentation import load_model
from train import PairedPatchDataset, confusion_from_logits

from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]

#: Thresholds reported. 0.5 is what the pipeline runs; the rest are there to show how
#: sharp the trade-off is, because a model whose F1 collapses off 0.5 is a fragile one.
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def score(patches_dir, checkpoint=None, batch_size=16, thresholds=THRESHOLDS):
    """Pixel metrics per threshold, as a list of dicts."""
    model, patch_size, device = load_model(checkpoint)
    val = Path(patches_dir) / "val"
    loader = DataLoader(PairedPatchDataset(val / "images", val / "masks", patch_size),
                        batch_size=batch_size, shuffle=False, num_workers=0)

    counts = {t: [0, 0, 0] for t in thresholds}
    with torch.inference_mode():
        for images, masks in loader:
            logits = model(images.to(device))
            masks = masks.to(device)
            for t in thresholds:
                counts[t] = [a + b for a, b in
                             zip(counts[t], confusion_from_logits(logits, masks, t))]

    rows = []
    for t, (tp, fp, fn) in counts.items():
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        rows.append({"threshold": t, "precision": round(precision, 4),
                     "recall": round(recall, 4), "f1": round(f1, 4),
                     "iou": round(iou, 4), "tp": tp, "fp": fp, "fn": fn})
    return rows, len(loader.dataset)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--patches", default=str(REPO / "data" / "patches"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("-o", "--out", default=str(REPO / "models" / "evaluation.json"))
    args = parser.parse_args(argv)

    rows, n_patches = score(args.patches, args.checkpoint)
    print(f"{n_patches} validation patches\n")
    print(f"{'thr':>5} {'precision':>10} {'recall':>8} {'F1':>8} {'IoU':>8}")
    for row in rows:
        print(f"{row['threshold']:>5} {row['precision']:>10.4f} {row['recall']:>8.4f} "
              f"{row['f1']:>8.4f} {row['iou']:>8.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"patches": n_patches, "thresholds": rows}, indent=1))
    print(f"\n-> {out}")
    return rows


if __name__ == "__main__":
    main()
