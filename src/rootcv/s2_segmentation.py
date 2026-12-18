"""Step 2 of 4: the root segmentation model and its inference.

A small U-Net, run patch by patch over the dish crop and stitched back into a root
probability map for the whole image. The architecture is in `segmentation_model.py`; this
module only loads it and runs it, and contains no training code at all, so the pipeline
can be read start to finish without a training loop in the way.

The weights shipped in `models/` are trained by `scripts/train.py` on a public dataset
(see README.md, "Data"). What that run measured is recorded beside the checkpoint in
`models/root_segmentation.json` and surfaced here as `TRAINING`, so any result this
pipeline produces can be traced back to the run that produced the model.

`load_model` checks the checkpoint's SHA-256 against the digest recorded by that run, so a
replaced or truncated weights file fails loudly instead of quietly scoring differently.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .s1_preprocessing import (crop, find_petri_dish, load_gray, pad, patchify, restore,
                               unpatchify)
from .segmentation_model import build_model


def pick_device():
    """CUDA if this PyTorch build really runs on this GPU, else MPS, else CPU.

    `torch.cuda.is_available()` is not enough: a build can report a GPU it has no
    compiled code for, and the first real operation then raises at runtime. So the
    compute capability is checked against the build's architecture list, and one tiny
    tensor operation is run to be sure.
    """
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        for arch in torch.cuda.get_arch_list():
            kind, version = arch.split("_")
            arch_major, arch_minor = divmod(int(version.rstrip("af")), 10)
            if (kind == "sm" and arch_major == major and arch_minor <= minor) or (
                kind == "compute" and (arch_major, arch_minor) <= (major, minor)
            ):
                try:
                    torch.ones(1, device="cuda").add_(1)
                    torch.cuda.synchronize()
                    return torch.device("cuda")
                except RuntimeError:
                    break
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


#: The weights this pipeline runs, written by `scripts/train.py`.
CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "root_segmentation.pt"

#: What the run that produced those weights trained on and measured. Written by
#: `scripts/train.py` beside the checkpoint, never edited by hand: a checkpoint stores
#: only weights, model_config and patch_size, so without this file a result could be
#: traced to a model but not to the run, the data or the score behind it.
TRAINING_RECORD = CHECKPOINT.with_suffix(".json")

THRESHOLD = 0.5   # root probability above which a pixel is root
BATCH_SIZE = 16   # patches per forward pass; speed only, never the result


def training_record(path=None):
    """The training record beside the checkpoint, or None when there is none yet."""
    path = Path(path or TRAINING_RECORD)
    return json.loads(path.read_text()) if path.exists() else None


#: Convenience: the record as a dict at import time, so callers can log what they ran.
TRAINING = training_record()

def load_model(checkpoint_path=None, device=None):
    """Rebuild the model from the checkpoint's model_config and load its weights.

    Returns (model, patch_size, device). The checkpoint is written by `scripts/train.py`;
    nothing here trains.

    The checkpoint is verified against the digest in the training record unless the caller
    names another file, which is the "try a model that is not the shipped one yet" path.
    """
    device = device or pick_device()
    path = Path(checkpoint_path or CHECKPOINT)
    if checkpoint_path is None:
        verify(path)
    checkpoint = torch.load(str(path), map_location=device, weights_only=True)
    model = build_model(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, int(checkpoint["patch_size"]), device


def verify(path=CHECKPOINT):
    """Raise unless `path` is the checkpoint the training record describes.

    Without a record there is nothing to check against, so the file is accepted as is: a
    freshly trained checkpoint is a legitimate thing to run, and refusing it would just
    make `--checkpoint` the only usable path.
    """
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    record = training_record()
    expected = (record or {}).get("sha256")
    if expected and digest != expected:
        raise ValueError(
            f"{path} is not the checkpoint {TRAINING_RECORD.name} describes: "
            f"sha256 {digest[:16]} but it should be {expected[:16]}. "
            f"Results from this model would not match the reported scores.")
    return digest


def predict_probabilities(padded, model, patch_size, device, batch_size=BATCH_SIZE):
    """Root probability map for a padded dish crop: same shape, float in [0, 1]."""
    patches, grid = patchify(padded, patch_size, patch_size)
    batch = torch.from_numpy(patches).float().unsqueeze(1) / 255.0   # (N, 1, p, p)
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(batch), batch_size):
            logits = model(batch[start:start + batch_size].to(device))
            probabilities.append(torch.sigmoid(logits).squeeze(1).cpu())
    return unpatchify(torch.cat(probabilities).numpy(), grid, patch_size)


def predict_root_mask(path, model, patch_size, device,
                      threshold=THRESHOLD, batch_size=BATCH_SIZE):
    """Binary root mask (uint8, 0/255) in original image coordinates, plus the dish box.

    Returns (mask, box) with box = (u0, v0, W, H): the robot needs it to report the root
    tip in original-image pixels, and stage 3 needs it to place the sowing slots.
    """
    image = load_gray(path)
    box = find_petri_dish(image)
    padded = pad(crop(image, box), patch_size)
    probabilities = predict_probabilities(padded, model, patch_size, device, batch_size)
    binary = (probabilities >= threshold).astype(np.uint8) * 255
    return restore(binary, box, image.shape), box
