"""Step 0: the four steps above, applied to a directory. The entry point.

This is the only module here that is not a step. It composes them, walks a directory of
raw plate photographs and writes a CSV of primary root lengths, one row per plant:

    Plant ID,Length (px)
    plate_01_plant_1,1043.2

`Plant ID` is `<image stem>_plant_<K>` with K = 1..N_PLANTS from left to right. Every slot
gets a row whether or not a plant was found in it, so a plate where one seed failed still
reports N rows in sowing order and nothing downstream silently renumbers. A row the
pipeline could not measure is marked `measured=False`, so a placeholder can never be
mistaken for a measurement.

    uv run python -m rootcv.run <directory of images> -o lengths.csv

Nothing here trains, loads a dataset or knows about a train/test split: a directory of
images in, a CSV out. That separation is what lets the same four stages run unchanged
inside the robot's control loop (`rootbot/integration.py`).
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import s2_segmentation, s3_instances, s4_rsa
from .s1_preprocessing import crop, load_gray, pad, restore

HEADER = ["Plant ID", "Length (px)"]

#: Seeds sown per plate, and so rows per image. Override it on the command line for a
#: dataset plated differently.
N_PLANTS = 5

#: What a plant the pipeline could not measure reports. Zero, not a guess at a typical
#: root: a placeholder that looks like a plausible measurement is the one that gets
#: averaged into a result by mistake.
FALLBACK_LENGTH = 0.0


def plant_id(stem, k):
    """The `Plant ID` of plant k (1-based, left to right) of image `stem`."""
    return f"{stem}_plant_{k}"


def mask_and_probabilities(path, model, patch_size, device, dish=True):
    """Steps 1 and 2 for one image, keeping the probability map step 3 needs.

    `s2_segmentation.predict_root_mask` computes the probability map and throws it away on
    the next line, and stage 3's rescue pass needs it, so the steps are repeated here.
    The binary mask is built with the same `THRESHOLD` and the same `restore`, so it is
    the array `predict_root_mask` would have returned; the rescue costs no extra forward
    pass.

    The detected dish is used for two different things, and `dish` separates them:

    - **The returned box** is always the detected dish. It is the plate, so it is the
      scale (150 mm across) and the frame the sowing slots are laid out in. Stage 3 and
      the robot's coordinate transform both need it, whatever the model was run on.
    - **The inference window** is that same crop when `dish=True`, and the whole frame
      when `dish=False`.

    Run on the dish crop for a photograph of a whole plate: it keeps the bench and the
    label out of the model's input. Run on the whole frame for imagery already cropped to
    the growing area, where the detected square can cut the bottom off the longest root --
    and **match how the model was trained**, because `scripts/prepare_data.py` takes the
    same flag and cutting training patches one way while running inference the other
    shifts the input distribution with nothing raised anywhere.

    Returns (mask, box, probabilities), all three in original image coordinates.
    """
    image = load_gray(path)
    box = s2_segmentation.find_petri_dish(image)
    window = box if dish else (0, 0, image.shape[1], image.shape[0])
    u0, v0, W, H = window
    predicted = s2_segmentation.predict_probabilities(
        pad(crop(image, window), patch_size), model, patch_size, device)

    mask = restore((predicted >= s2_segmentation.THRESHOLD).astype(np.uint8) * 255,
                   window, image.shape)
    # `restore` returns uint8, which would quantise a probability to 0 or 1, so the float
    # map is placed by hand. Outside the window is 0.0: step 2 never looked there.
    probabilities = np.zeros(image.shape, np.float32)
    probabilities[v0:v0 + H, u0:u0 + W] = predicted[:H, :W]
    return mask, box, probabilities


def analyse_image(path, model, patch_size, device, n_plants=N_PLANTS, dish=True):
    """One image through every step -> (mask, box, columns, plants).

    The stages without the CSV formatting, so that a caller which needs the mask and the
    dish box can have them: `measure_image` turns the result into rows and throws both
    away, while the robot's `integration.predict()` hands them straight on.

    `mask` is the root mask of the whole image (0/255, the image's shape), `box` the dish
    crop (u0, v0, W, H), `columns` the mean column of each plant and `plants` one step-4
    measurement dict per plant, left to right.
    """
    mask, box, probabilities = mask_and_probabilities(path, model, patch_size, device, dish)
    labels = s3_instances.segment(mask, box, n_plants=n_plants, probabilities=probabilities)
    plant_masks = s3_instances.instance_masks(labels, n_plants)
    return mask, box, s3_instances.columns_of(labels, n_plants), s4_rsa.measure(plant_masks)


def measure_image(path, model, patch_size, device, n_plants=N_PLANTS, dish=True):
    """One image -> exactly n_plants rows, left to right.

    Each row has the two reported columns plus the diagnostics of the steps that made it:
    `verticality` and `parts` from step 4, `column` from step 3, and `measured`, which
    is False for a row the pipeline filled in because no instance was found for it.
    """
    _, _, columns, plants = analyse_image(path, model, patch_size, device, n_plants, dish)

    rows = []
    for k in range(1, n_plants + 1):
        row = {"Plant ID": plant_id(path.stem, k), "image": path.stem, "plant": k}
        # `parts` is 0 only for an instance with no pixels, which is how step 3 reports
        # a slot it found nothing for.
        if k <= len(plants) and plants[k - 1]["parts"]:
            plant = plants[k - 1]
            rows.append({**row, "Length (px)": round(plant["length"], 1), "measured": True,
                         "tip_x": plant["tip_x"], "tip_y": plant["tip_y"],
                         "verticality": round(plant["verticality"], 3),
                         "parts": plant["parts"], "column": round(columns[k - 1], 1)})
        else:
            # The row still has to exist, so it gets FALLBACK_LENGTH. It is a
            # placeholder, not a measurement, and `measured` says so.
            rows.append({**row, "Length (px)": FALLBACK_LENGTH, "measured": False,
                         "tip_x": 0, "tip_y": 0, "verticality": 0.0,
                         "parts": 0, "column": 0.0})
    return rows


def run(image_dir, pattern="*.png", checkpoint=None, n_plants=N_PLANTS, dish=True):
    """Every image in a directory -> one row per plant, in image and then plant order.

    `checkpoint` overrides the shipped weights, which is how a model that has just been
    trained is tried before it replaces them.
    """
    paths = sorted(Path(image_dir).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no images matching {pattern} in {image_dir}")

    model, patch_size, device = s2_segmentation.load_model(checkpoint)
    rows = []
    for path in paths:
        rows += measure_image(path, model, patch_size, device, n_plants, dish)
    return rows


def write_lengths(rows, out_path):
    """Write the two reported columns of `rows` to a CSV. The diagnostics are dropped."""
    out_path = Path(out_path)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def write_details(rows, out_path):
    """Write every column, including the diagnostics, so a result can be inspected."""
    out_path = Path(out_path)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Root lengths for a directory of raw images.")
    parser.add_argument("image_dir", help="directory with the raw images")
    parser.add_argument("-o", "--out", default="root_lengths.csv", help="output CSV")
    parser.add_argument("-p", "--pattern", default="*.png", help="which files to read")
    parser.add_argument("-n", "--n-plants", type=int, default=N_PLANTS,
                        help="seeds sown per plate, and so rows per image")
    parser.add_argument("--no-dish", dest="dish", action="store_false",
                        help="run on the whole frame instead of a detected Petri dish; "
                             "use it when the images are already cropped to the plate")
    parser.add_argument("--checkpoint", default=None,
                        help="weights to run instead of models/root_segmentation.pt")
    parser.add_argument("--details", action="store_true",
                        help="also write <out>_details.csv with the per-stage diagnostics")
    args = parser.parse_args(argv)

    rows = run(args.image_dir, args.pattern, args.checkpoint, args.n_plants, args.dish)
    out = write_lengths(rows, Path(args.out))

    filled = sum(1 for row in rows if not row["measured"])
    print(f"{len(rows)} rows -> {out}")
    if filled:
        print(f"{filled} row(s) are filled-in placeholders, not measurements")
    if args.details:
        details = out.with_name(f"{out.stem}_details.csv")
        print(f"diagnostics -> {write_details(rows, details)}")
    return out


if __name__ == "__main__":
    main()
