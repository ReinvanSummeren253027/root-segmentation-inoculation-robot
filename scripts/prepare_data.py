"""Turn the downloaded public dataset into the image/mask patches the model trains on.

    uv run python scripts/prepare_data.py data/Binary.zip

The dataset is not committed to this repository (see README.md, "Data"): it is published
under research-only terms, so this script takes the archive you downloaded yourself and
builds everything else from it.

What it does, per (image, mask) pair:

1. Read the image as 8-bit grayscale and binarise the mask to {0, 255}.
2. Optionally crop to the detected Petri dish, exactly as inference does.
3. Pad to a whole number of patches and cut it into `--patch-size` tiles.
4. Throw away most patches with no root in them.

Step 2 matters more than it looks. The patches are cut with `rootcv.s1_preprocessing`,
the same code inference uses, so a training patch is by construction the thing the model
will later be shown. Cutting them any other way shifts the input distribution silently,
with no error raised anywhere and a worse model as the only symptom.

Step 4 matters too: most of a plate is empty medium, so keeping every background patch
makes the data overwhelmingly background, and a model that predicts "no root" everywhere
scores well on the loss while being useless.

The split is by image, never by patch. Patches from one image overlap and look alike, so
splitting patches at random puts near-copies of the same root on both sides and the
validation score flatters the model by several points.
"""

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

import _bootstrap  # noqa: F401  (puts src/ on the path)
from rootcv.s1_preprocessing import crop, find_petri_dish, load_gray, pad

REPO = Path(__file__).resolve().parents[1]

#: Directory-name fragments that mark the mask side of a pair, lowercased. The public
#: root datasets are not consistent about this, so several spellings are accepted.
MASK_HINTS = ("mask", "label", "groundtruth", "ground_truth", "gt", "annotation", "seg")

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def unpack(archive, into):
    """Extract `archive` into `into` unless it is already a directory. Returns the root."""
    archive = Path(archive)
    if archive.is_dir():
        return archive
    into = Path(into)
    if into.exists() and any(into.iterdir()):
        print(f"{into} already holds an extracted copy; using it")
        return into
    into.mkdir(parents=True, exist_ok=True)
    print(f"extracting {archive.name} -> {into} (this takes a while)")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(into)
    return into


def is_mask_path(path, root):
    """Whether `path` is on the mask side of the dataset, judged by its directory names."""
    parts = [part.lower() for part in path.relative_to(root).parts[:-1]]
    return any(hint in part for part in parts for hint in MASK_HINTS)


def find_pairs(root):
    """Every (image, mask) pair under `root`, matched by filename.

    The public datasets differ in how they lay this out, so the rule is deliberately
    loose: everything under a directory whose name looks like "masks" is a mask, and an
    image is paired with the mask that has the same filename stem. Anything unpaired is
    reported rather than silently dropped -- a dataset that pairs up 3 images out of 900
    means the layout assumption is wrong, and that has to be visible.
    """
    root = Path(root)
    files = [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
    masks, images = {}, {}
    for path in files:
        (masks if is_mask_path(path, root) else images)[path.stem] = path

    shared = sorted(set(images) & set(masks))
    pairs = [(images[stem], masks[stem]) for stem in shared]
    return pairs, len(images) - len(pairs), len(masks) - len(pairs)


def read_pair(image_path, mask_path):
    """One pair as (grayscale uint8 image, binary uint8 mask), shapes checked."""
    image = load_gray(image_path)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"could not read mask {mask_path}")
    if mask.shape != image.shape:
        # Resizing here would quietly move every root by a few pixels, so this is fatal.
        raise ValueError(f"{image_path.name}: image {image.shape} but mask {mask.shape}")
    return image, ((mask > 0) * 255).astype(np.uint8)


def iter_patches(pairs, size, stride, dish):
    """Yield (name, image_patch, mask_patch) for every patch of every pair."""
    for image_path, mask_path in pairs:
        image, mask = read_pair(image_path, mask_path)
        if dish:
            box = find_petri_dish(image)
            image, mask = crop(image, box), crop(mask, box)
        image, mask = pad(image, size), pad(mask, size)
        for y in range(0, image.shape[0] - size + 1, stride):
            for x in range(0, image.shape[1] - size + 1, stride):
                yield (f"{image_path.stem}_{y}_{x}",
                       image[y:y + size, x:x + size], mask[y:y + size, x:x + size])


def write_patches(pairs, out_dir, size, stride, dish, keep_empty, seed):
    """Cut `pairs` into `out_dir/images` and `out_dir/masks`. Returns how many were kept.

    An image patch and its mask patch share a filename, which is how the dataset in
    `train.py` pairs them back up.
    """
    rng = random.Random(seed)
    images_dir, masks_dir = Path(out_dir) / "images", Path(out_dir) / "masks"
    for folder in (images_dir, masks_dir):
        folder.mkdir(parents=True, exist_ok=True)

    kept = 0
    for name, image, mask in iter_patches(pairs, size, stride, dish):
        if not mask.any() and rng.random() > keep_empty:
            continue
        cv2.imwrite(str(images_dir / f"{name}.png"), image)
        cv2.imwrite(str(masks_dir / f"{name}.png"), mask)
        kept += 1
    return kept


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", help="the downloaded .zip, or an already-extracted directory")
    parser.add_argument("-o", "--out", default=str(REPO / "data" / "patches"),
                        help="where the patches go (gitignored)")
    parser.add_argument("--extract-to", default=str(REPO / "data" / "raw"),
                        help="where the archive is extracted")
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--val-frac", type=float, default=0.2,
                        help="fraction of IMAGES held out for validation")
    parser.add_argument("--keep-empty", type=float, default=0.1,
                        help="fraction of root-free training patches kept (1.0 keeps all)")
    parser.add_argument("--max-images", type=int, default=None,
                        help="use only the first N pairs; for a quick end-to-end check")
    parser.add_argument("--dish", action="store_true",
                        help="crop to the detected Petri dish first, as plate photos need")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    root = unpack(args.archive, args.extract_to)
    pairs, lone_images, lone_masks = find_pairs(root)
    if not pairs:
        raise SystemExit(
            f"no (image, mask) pairs found under {root}. Expected masks in a directory "
            f"whose name contains one of {MASK_HINTS}.")
    print(f"{len(pairs)} pairs found ({lone_images} images and {lone_masks} masks unpaired)")

    if args.max_images:
        pairs = pairs[:args.max_images]
        print(f"using the first {len(pairs)} of them (--max-images)")

    # Shuffled once, with a fixed seed, then split: the pairs come back from rglob in
    # directory order, which on these datasets groups the same plant over time, so an
    # unshuffled tail would hold whole plants back rather than a cross-section.
    random.Random(args.seed).shuffle(pairs)
    n_val = max(1, round(len(pairs) * args.val_frac))
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)     # a half-written set from an interrupted run must not survive
    print(f"cutting {len(train_pairs)} training and {len(val_pairs)} validation images")

    n_train = write_patches(train_pairs, out / "train", args.patch_size, args.stride,
                            args.dish, args.keep_empty, args.seed)
    # Every validation patch is kept, including the empty ones, so the score is stable
    # from run to run and is not a function of which background tiles were sampled.
    n_val_patches = write_patches(val_pairs, out / "val", args.patch_size, args.stride,
                                  args.dish, keep_empty=1.0, seed=args.seed)

    record = {
        "source": str(root), "patch_size": args.patch_size, "stride": args.stride,
        "dish_crop": args.dish, "keep_empty": args.keep_empty, "seed": args.seed,
        "val_frac": args.val_frac,
        "train_images": len(train_pairs), "val_images": len(val_pairs),
        "train_patches": n_train, "val_patches": n_val_patches,
        "train_stems": sorted(p.stem for p, _ in train_pairs),
        "val_stems": sorted(p.stem for p, _ in val_pairs),
    }
    (out / "dataset.json").write_text(json.dumps(record, indent=1))
    print(f"{n_train} training and {n_val_patches} validation patches -> {out}")
    return out


if __name__ == "__main__":
    main()
