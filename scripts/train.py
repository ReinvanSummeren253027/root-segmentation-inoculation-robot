"""Train the root segmentation model on the prepared patches.

    uv run python scripts/prepare_data.py data/Binary.zip
    uv run python scripts/train.py

Writes two files to `models/`:

    root_segmentation.pt     weights, model_config and patch_size
    root_segmentation.json   what this run trained on and what it scored

The second file is the point of the first. A checkpoint on its own says nothing about
where it came from, so every number this project reports could be traced to a model but
not to the run behind it. `rootcv.s2_segmentation` reads the record back, checks the
checkpoint's SHA-256 against it, and exposes it as `TRAINING`.

The loss is plain BCE and the reported score is pixel F1, summed over whole epochs rather
than averaged per patch: patches hold wildly different amounts of root, so a per-patch
mean is dominated by the near-empty ones.

Early stopping is on validation loss, and the weights saved at the end are the best ones
seen, not the last ones.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import _bootstrap  # noqa: F401  (puts src/ on the path)
from rootcv.s2_segmentation import pick_device
from rootcv.segmentation_model import build_model

REPO = Path(__file__).resolve().parents[1]

#: Defaults. A run overrides what it changes on the command line, and the whole resolved
#: config goes into the training record, so a run always says what it was.
DEFAULTS = {
    "model_config": {"in_channels": 1, "base": 16, "depth": 4},
    "patch_size": 256,
    "batch_size": 16,
    "learning_rate": 1e-3,
    "max_epochs": 100,
    "patience": 2,
}


class PairedPatchDataset(Dataset):
    """Grayscale image patches and their binarised masks, read from two folders.

    An image patch and its mask patch share a filename; `prepare_data.py` writes them
    that way, and this class refuses to start if the two folders disagree.
    """

    def __init__(self, image_dir, mask_dir, patch_size):
        self.image_dir, self.mask_dir = Path(image_dir), Path(mask_dir)
        self.patch_size = patch_size
        images = {p.name for p in self.image_dir.glob("*.png")}
        masks = {p.name for p in self.mask_dir.glob("*.png")}
        if not images:
            raise FileNotFoundError(
                f"no patches in {self.image_dir}. Run scripts/prepare_data.py first.")
        if images != masks:
            raise ValueError(f"image and mask filenames differ in {self.image_dir.parent}")
        self.names = sorted(images)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        image = cv2.imread(str(self.image_dir / name), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(self.mask_dir / name), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(f"could not read patch pair {name}")
        size = (self.patch_size, self.patch_size)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        # /255.0 and nothing else: this is the normalisation inference uses, and a
        # mismatch between the two degrades every mask without raising anything.
        return (torch.from_numpy(image.copy()).float().unsqueeze(0) / 255.0,
                torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0))


def confusion_from_logits(logits, targets, threshold=0.5):
    """True positive, false positive and false negative root pixels."""
    predicted = torch.sigmoid(logits) >= threshold
    actual = targets >= 0.5
    return ((predicted & actual).sum().item(),
            (predicted & ~actual).sum().item(),
            (~predicted & actual).sum().item())


def f1_from_counts(tp, fp, fn):
    """Pixel F1 from counts summed over all patches of an epoch."""
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def train(patches_dir, out_path, device=None, **overrides):
    """Train one model, save its checkpoint and its record. Returns (path, record)."""
    config = {**DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}
    device = device or pick_device()
    patch_size = config["patch_size"]
    patches_dir, out_path = Path(patches_dir), Path(out_path)

    train_dir, val_dir = patches_dir / "train", patches_dir / "val"
    train_loader = DataLoader(
        PairedPatchDataset(train_dir / "images", train_dir / "masks", patch_size),
        batch_size=config["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(
        PairedPatchDataset(val_dir / "images", val_dir / "masks", patch_size),
        batch_size=config["batch_size"], shuffle=False, num_workers=0)

    model = build_model(**config["model_config"]).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    print(f"training on {device}: {len(train_loader.dataset)} patches, "
          f"validating on {len(val_loader.dataset)}")

    history = {key: [] for key in ("loss", "f1", "val_loss", "val_f1")}
    best_val_loss, best_val_f1, best_weights, stale_epochs = float("inf"), 0.0, None, 0
    started = time.time()

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        loss_sum, counts = 0.0, [0, 0, 0]
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, masks)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            counts = [a + b for a, b in
                      zip(counts, confusion_from_logits(logits.detach(), masks))]

        model.eval()
        val_loss_sum, val_counts = 0.0, [0, 0, 0]
        with torch.inference_mode():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                val_loss_sum += loss_fn(logits, masks).item()
                val_counts = [a + b for a, b in
                              zip(val_counts, confusion_from_logits(logits, masks))]

        metrics = {"loss": loss_sum / len(train_loader), "f1": f1_from_counts(*counts),
                   "val_loss": val_loss_sum / len(val_loader),
                   "val_f1": f1_from_counts(*val_counts)}
        for key, value in metrics.items():
            history[key].append(value)
        print(f"epoch {epoch}/{config['max_epochs']}: " +
              "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

        if metrics["val_loss"] < best_val_loss:
            best_val_loss, best_val_f1 = metrics["val_loss"], metrics["val_f1"]
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config["patience"]:
                print("early stopping: validation loss did not improve")
                break

    model.load_state_dict(best_weights)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(),
                "model_config": config["model_config"],
                "patch_size": patch_size}, out_path)

    dataset_record = patches_dir / "dataset.json"
    record = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "minutes": round((time.time() - started) / 60, 1),
        "device": str(device),
        "epochs_run": len(history["loss"]),
        "val_loss": round(best_val_loss, 6),
        "val_f1": round(best_val_f1, 4),
        "history": {k: [round(v, 6) for v in values] for k, values in history.items()},
        "config": config,
        "dataset": json.loads(dataset_record.read_text()) if dataset_record.exists() else None,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
    }
    # The per-video lists are long; the counts and split settings beside them are what a
    # reader needs. They stay in data/patches/dataset.json for anyone auditing the split.
    if record["dataset"]:
        for key in ("train_video_names", "val_video_names"):
            record["dataset"].pop(key, None)
    out_path.with_suffix(".json").write_text(json.dumps(record, indent=1))

    print(f"saved {out_path} ({record['size_mb']} MB), "
          f"best val_loss {best_val_loss:.4f}, val_f1 {best_val_f1:.4f}")
    return out_path, record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--patches", default=str(REPO / "data" / "patches"),
                        help="the directory scripts/prepare_data.py wrote")
    parser.add_argument("-o", "--out", default=str(REPO / "models" / "root_segmentation.pt"))
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    args = parser.parse_args(argv)

    return train(args.patches, args.out,
                 patch_size=args.patch_size, batch_size=args.batch_size,
                 learning_rate=args.learning_rate, max_epochs=args.max_epochs,
                 patience=args.patience)


if __name__ == "__main__":
    main()
