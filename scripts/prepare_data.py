"""Turn the downloaded public dataset into the image/mask patches the model trains on.

    uv run python scripts/prepare_data.py data/Binary.zip

The dataset is not committed to this repository (see README.md, "Data"): it is published
under research-only terms, so this script takes the archive you downloaded yourself and
builds everything else from it.

The dataset's own layout, which this script is built around: images and annotations live
in the *same* directory, one directory per plant per experiment, and they are paired by
filename stem.

    Binary/experiment5/2/2020-01-19_00-00.png      the frame      (2464 x 3280, RGB)
    Binary/experiment5/2/2020-01-19_00-00.nii.gz   its annotation (3280 x 2464, NIfTI)

Two traps in that, both of which fail silently rather than loudly:

- **The annotation is transposed** relative to the image, because NIfTI stores the axes
  the other way round. It is `.T`-ed on load. Getting this wrong does not raise anything;
  it just trains the model against masks that do not line up with their images.
- **Most frames are not annotated.** The archive holds time-lapse videos, around 1540
  frames, of which only around 200 carry a mask. The rest are skipped.

What it does, per annotated pair:

1. Read the image as 8-bit grayscale and the NIfTI annotation as a {0, 255} mask.
2. Optionally crop to the detected Petri dish (`--dish`), exactly as inference does.
3. Pad to a whole number of patches and cut it into `--patch-size` tiles.
4. Throw away most patches with no root in them.

Step 3 matters more than it looks. The patches are cut with `rootcv.s1_preprocessing`,
the same code inference uses, so a training patch is by construction the thing the model
will later be shown. Cutting them any other way shifts the input distribution silently,
with no error raised anywhere and a worse model as the only symptom.

Step 4 matters too: roots cover about 0.1 % of a frame here, so keeping every background
patch makes the data overwhelmingly background, and a model that predicts "no root"
everywhere scores well on the loss while being useless.

**The split is by video, not by frame.** Every frame in one directory is the same plant
photographed hours apart, so two frames from one video are near-copies. Splitting frames
at random puts those copies on both sides of the split and the validation score becomes a
measure of memorisation. Whole videos go to one side or the other.
"""

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np

import _bootstrap  # noqa: F401  (puts src/ on the path)
from rootcv.s1_preprocessing import crop, find_petri_dish, load_gray, pad

REPO = Path(__file__).resolve().parents[1]

#: Annotation suffix. NIfTI, because the dataset was annotated in ITK-SNAP.
MASK_SUFFIX = ".nii.gz"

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


def relative(path):
    """`path` written relative to the repository, so records are machine-independent.

    An absolute path in a committed record pins it to one machine and publishes the
    layout of that machine's disk, neither of which is any use to a reader.
    """
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def find_pairs(root):
    """Every annotated (image, mask) pair under `root`, matched by filename stem.

    Images and annotations share a directory, so an image is paired with the `.nii.gz`
    beside it carrying the same stem. Unannotated frames -- the large majority -- are
    counted and skipped. The count is reported rather than swallowed: if it ever comes
    back as "3 of 1542 annotated", the layout assumption here is wrong, and that has to
    be visible instead of quietly producing a tiny training set.

    The key is **(directory, stem)**, not the stem alone. Filenames here are timestamps
    and repeat across experiments, so keying on the stem silently collapses frames from
    different plants onto each other -- and pairs an image from one plant with another
    plant's annotation, which trains the model on nonsense without raising anything.
    """
    root = Path(root)
    masks = {(p.parent, p.name[:-len(MASK_SUFFIX)]): p for p in root.rglob(f"*{MASK_SUFFIX}")}
    images = {(p.parent, p.stem): p for p in root.rglob("*")
              if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()}

    pairs = [(images[key], masks[key]) for key in sorted(set(images) & set(masks))]
    return pairs, len(images) - len(pairs), len(masks) - len(pairs)


def video_of(image_path, root):
    """Which time-lapse video a frame belongs to: its directory, relative to the root.

    This is the unit the split works in. Frames in one directory are the same plant
    hours apart, so they must never be separated.
    """
    return str(image_path.parent.relative_to(root))


def read_mask(mask_path):
    """A NIfTI annotation as a 2D {0, 255} uint8 array in *image* orientation.

    The stored array is (width, height, 1) with the axes the other way round from the
    PNG, so it is squeezed and transposed. This was checked by overlaying the result on
    its image, not inferred from the header: an undetected transpose trains the model
    against masks that do not line up with their images and raises nothing anywhere.
    """
    array = np.asanyarray(nib.load(str(mask_path)).dataobj)
    if array.ndim == 3:
        array = array[:, :, 0]
    return ((array.T > 0) * 255).astype(np.uint8)


def read_pair(image_path, mask_path):
    """One pair as (grayscale uint8 image, binary uint8 mask), shapes checked."""
    image = load_gray(image_path)
    mask = read_mask(mask_path)
    if mask.shape != image.shape:
        # Resizing here would quietly move every root by a few pixels, so this is fatal.
        raise ValueError(f"{image_path.name}: image {image.shape} but mask {mask.shape}")
    return image, mask


def iter_patches(pairs, size, stride, dish, skipped=None):
    """Yield (name, image_patch, mask_patch) for every patch of every pair.

    A pair whose annotation does not match its image is skipped with a warning rather
    than killing the run: a handful of frames in this dataset ship an annotation of a
    different width than the frame, and losing two of ~200 pairs beats losing the run.
    Anything skipped is counted into `skipped`, so it ends up in the dataset record
    instead of only in the console.
    """
    for image_path, mask_path in pairs:
        try:
            image, mask = read_pair(image_path, mask_path)
        except ValueError as problem:
            print(f"  skipping {image_path.name}: {problem}")
            if skipped is not None:
                skipped.append(relative(image_path))
            continue
        if dish:
            box = find_petri_dish(image)
            image, mask = crop(image, box), crop(mask, box)
        image, mask = pad(image, size), pad(mask, size)
        # The video has to be in the patch name. Frame stems are timestamps and repeat
        # across experiments, so naming patches after the stem alone makes two plants'
        # patches overwrite each other in the output directory.
        stem = f"{image_path.parent.parent.name}-{image_path.parent.name}_{image_path.stem}"
        for y in range(0, image.shape[0] - size + 1, stride):
            for x in range(0, image.shape[1] - size + 1, stride):
                yield (f"{stem}_{y}_{x}",
                       image[y:y + size, x:x + size], mask[y:y + size, x:x + size])


def write_patches(pairs, out_dir, size, stride, dish, keep_empty, seed, skipped=None):
    """Cut `pairs` into `out_dir/images` and `out_dir/masks`. Returns how many were kept.

    An image patch and its mask patch share a filename, which is how the dataset in
    `train.py` pairs them back up. That filename carries the video the patch came from,
    so a patch can always be traced back to its plant.
    """
    rng = random.Random(seed)
    images_dir, masks_dir = Path(out_dir) / "images", Path(out_dir) / "masks"
    for folder in (images_dir, masks_dir):
        folder.mkdir(parents=True, exist_ok=True)

    kept = 0
    for name, image, mask in iter_patches(pairs, size, stride, dish, skipped):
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
    pairs, unannotated, lone_masks = find_pairs(root)
    if not pairs:
        raise SystemExit(
            f"no annotated pairs found under {root}. Expected a {MASK_SUFFIX} beside each "
            f"image, sharing its filename stem.")
    print(f"{len(pairs)} annotated frames "
          f"({unannotated} frames without an annotation, {lone_masks} annotations without a frame)")

    if args.max_images:
        pairs = pairs[:args.max_images]
        print(f"using the first {len(pairs)} of them (--max-images)")

    # Split whole videos, never frames. Frames in one directory are the same plant
    # photographed hours apart, so splitting frames would put near-copies on both sides
    # and the validation score would measure memorisation rather than generalisation.
    videos = {}
    for image_path, mask_path in pairs:
        videos.setdefault(video_of(image_path, root), []).append((image_path, mask_path))
    names = sorted(videos)
    random.Random(args.seed).shuffle(names)

    n_val_videos = round(len(names) * args.val_frac)
    if args.val_frac > 0:
        # A validation set of zero videos is silently useless, so round up to one.
        n_val_videos = max(1, min(n_val_videos, len(names) if args.val_frac >= 1 else len(names) - 1))
    val_names, train_names = names[:n_val_videos], names[n_val_videos:]
    val_pairs = [p for name in val_names for p in videos[name]]
    train_pairs = [p for name in train_names for p in videos[name]]
    print(f"{len(names)} videos -> {len(train_names)} train / {len(val_names)} validation")

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)     # a half-written set from an interrupted run must not survive
    print(f"cutting {len(train_pairs)} training and {len(val_pairs)} validation images")

    skipped = []
    n_train = write_patches(train_pairs, out / "train", args.patch_size, args.stride,
                            args.dish, args.keep_empty, args.seed, skipped)
    # Every validation patch is kept, including the empty ones, so the score is stable
    # from run to run and is not a function of which background tiles were sampled.
    n_val_patches = write_patches(val_pairs, out / "val", args.patch_size, args.stride,
                                  args.dish, 1.0, args.seed, skipped)

    record = {
        "source": relative(root), "patch_size": args.patch_size, "stride": args.stride,
        "dish_crop": args.dish, "keep_empty": args.keep_empty, "seed": args.seed,
        "val_frac": args.val_frac, "split_by": "video",
        "train_videos": len(train_names), "val_videos": len(val_names),
        "train_images": len(train_pairs), "val_images": len(val_pairs),
        "train_patches": n_train, "val_patches": n_val_patches,
        "skipped_pairs": skipped,
        # The video lists are what make the split auditable: anyone can check that no
        # plant appears on both sides.
        "train_video_names": sorted(train_names),
        "val_video_names": sorted(val_names),
    }
    (out / "dataset.json").write_text(json.dumps(record, indent=1))
    print(f"{n_train} training and {n_val_patches} validation patches -> {out}")
    return out


if __name__ == "__main__":
    main()
