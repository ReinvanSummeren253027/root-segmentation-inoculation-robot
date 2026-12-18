"""Step 3 of 4: the root mask split into one mask per plant.

Segmentation gives one mask for the whole plate. Measuring a plant needs its own pixels,
and the naive split -- keep the N largest or tallest components -- renumbers every plant
to the right of a gap, so a plate where one seed failed reports four plants shifted one
place and every row after it is wrong.

The fix uses what is known before anything is segmented: the seeds are sown in one evenly
spaced row, so plant k sits at the centre of the k-th 1/N of the dish. This stage assigns
components to those **sowing slots** rather than ranking them, so a missing plant leaves
an empty slot instead of shifting its neighbours.

Two rules decide what a slot gets:

- **A plant hangs from its seed.** A slot keeps one component, and that component must
  start inside `SEED_BAND`, 0.08-0.25 of the dish height. Without the rule a condensation
  streak on the rim, 2000 px below the seedling, joins the plant it happens to share a
  column with -- and when the real root is small the streak wins, so the plant's length
  becomes a measurement of a water mark. Adding this rule roughly halved the error of the
  measured lengths.
- **A slot the floors leave empty gets one second look**, re-examined once on the
  probability map at `RESCUE_THRESHOLD` under the same rules. Only an empty slot is
  re-examined, so no already-measured row can move, and a rescued component touching an
  already-filled slot is skipped rather than split.

Both constants were set on held-out plates and never on the images used to report a
score. `SEED_BAND` comes from 474 annotated plates, where the tallest root component
starts between 0.087 and 0.235 of the dish height on all 412 Arabidopsis plates. The
alternatives that were tried and rejected -- an aspect-ratio floor, lower area floors, a
confidence rule on the probability map -- all cost more than they bought.
"""

import cv2
import numpy as np

MIN_AREA = 100     # pixels; smaller components are segmenter speckle, not roots
BRIDGE = 25        # pixels; gaps up to about this size are closed before labelling
N_PLANTS = 5       # seeds sown per plate; a property of the protocol, not of an image,
                   # so callers working with a different plating pass their own
MIN_EXTENT = 20    # pixels of vertical extent below which a component is not a root
TOLERANCE = 0.6    # of the slot pitch; a component further than this from every slot is
                   # outside the sown row and is dropped rather than snapped to an end slot
SEED_BAND = (0.08, 0.25)   # of the dish height; where a plant's own component starts
RESCUE_THRESHOLD = 0.30    # a slot left empty is re-examined once at this probability

def clean(mask, min_area=MIN_AREA):
    """Drop connected components smaller than min_area pixels."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return np.isin(lab, keep).astype(np.uint8) * 255


def bridge(mask, k=BRIDGE):
    """Close gaps of up to about k pixels, so a root broken in pieces becomes one piece."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def extent(labels, i):
    """Vertical extent of instance i in pixels: its lowest row minus its highest row."""
    rows = np.nonzero((labels == i).any(1))[0]
    return int(rows[-1] - rows[0])


def column(labels, i):
    """Mean column of instance i, used to place it in a slot."""
    cols = np.nonzero((labels == i).any(0))[0]
    return float(cols.mean()) if len(cols) else 0.0


def bounds(labels, i):
    """Bounding box of instance i as (top, bottom, left, right), in image coordinates."""
    rows = np.nonzero((labels == i).any(1))[0]
    cols = np.nonzero((labels == i).any(0))[0]
    return int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])


def slot_columns(box, n_plants=N_PLANTS):
    """The expected column of every plant, left to right, from the dish box.

    `box` is (u0, v0, W, H) as `s1_preprocessing.find_petri_dish` returns it. The plants
    are sown in one evenly spaced row across the dish, so plant k sits at the centre of
    the k-th of n_plants equal columns of the dish: u0 + W(2k-1)/2n.

    This is the plate's geometry, not a fit to any image, so it does not move when the
    segmenter changes.
    """
    u0, _, W, _ = box
    return [u0 + W * (2 * k + 1) / (2 * n_plants) for k in range(n_plants)]


def candidates(mask, box, n_plants=N_PLANTS, min_area=MIN_AREA, k=BRIDGE,
               min_extent=MIN_EXTENT, tolerance=TOLERANCE, band=SEED_BAND,
               probabilities=None):
    """Every component with the decision this version makes about it.

    Returns (labels, decisions), where `labels` is the bridged labelling and `decisions`
    has one dict per label: its measurements, the slot it is competing for, whether it was
    kept, and the reason. `segment` and `explain` are both built on this, so the picture
    the test notebook draws cannot disagree with the labels this pipeline uses.

    The order of the tests is the order of the reasons: too short, outside the seed band,
    too far from a slot, beaten by a taller component in the same slot.

    `probabilities` is the root probability map in the coordinates of `mask`, as
    `s2_segmentation.predict_probabilities` produces it before the threshold is applied.
    It is a **diagnostic only**: when it is given, each record gains `mean_p` and `max_p`,
    and no decision here reads either. The docstring of this module records why — on 85
    held-out plates a confidence rule either costs real roots or changes no decision.
    `segment` does not pass it, so the pipeline's output cannot depend on it.
    """
    cleaned = clean(mask, min_area)
    n, lab = cv2.connectedComponents((bridge(cleaned, k) > 0).astype(np.uint8), connectivity=8)
    lab[cleaned == 0] = 0                      # the closing only joins; it adds no root pixels

    slots = slot_columns(box, n_plants)
    pitch = slots[1] - slots[0] if n_plants > 1 else float(box[2])
    _, v0, _, H = box
    top_limit, bottom_limit = v0 + band[0] * H, v0 + band[1] * H

    decisions, best = {}, {}
    for i in np.unique(lab):
        if not i:
            continue
        top, bottom, left, right = bounds(lab, i)
        height, width = bottom - top, max(right - left, 1)
        aspect = height / width
        col = column(lab, i)
        distances = [abs(col - slot) for slot in slots]
        nearest = int(np.argmin(distances))
        record = {"label": int(i), "top": top, "height": height, "width": width,
                  "aspect": aspect, "column": col, "slot": nearest + 1,
                  "distance": distances[nearest], "kept": False}
        if probabilities is not None:
            pixels = probabilities[lab == i]
            record["mean_p"] = float(pixels.mean())
            record["max_p"] = float(pixels.max())

        if height < min_extent:
            record["reason"] = f"dropped: extent {height} px < MIN_EXTENT {min_extent}"
        elif not top_limit <= top <= bottom_limit:
            where = "above" if top < top_limit else "below"
            record["reason"] = (f"dropped: starts {where} the seed band, at "
                                f"{(top - v0) / H:.3f} of the dish")
        elif distances[nearest] > tolerance * pitch:
            record["reason"] = (f"dropped: {distances[nearest]:.0f} px from slot "
                                f"{nearest + 1}, over the {tolerance * pitch:.0f} px tolerance")
        else:
            record["reason"] = f"slot {nearest + 1} candidate, {height} px tall"
            # One component per slot: the tallest candidate wins it. Height, not area,
            # because a root is measured along its length and a wide blob is not a root.
            # Not probability: see the module docstring, it picks the same winner in all
            # 67 contested slots of the held-out set, and is wrong in the same one slot.
            if nearest not in best or height > decisions[best[nearest]]["height"]:
                best[nearest] = int(i)
        decisions[int(i)] = record

    for slot, winner in best.items():
        decisions[winner]["kept"] = True
        decisions[winner]["reason"] = (f"slot {slot + 1}, {decisions[winner]['height']} px tall, "
                                       f"{decisions[winner]['distance']:.0f} px from its column")
    for slot, winner in best.items():
        for i, record in decisions.items():
            if i != winner and record["slot"] == slot + 1 and not record["kept"] \
                    and record["reason"].endswith("px tall"):
                record["reason"] = (f"dropped: slot {slot + 1} kept a taller component, "
                                    f"{decisions[winner]['height']} px against {record['height']}")

    return lab, decisions


def fill(labels, decisions, out, only_slots=None):
    """Paint every kept component of one pass into the label image.

    `only_slots` restricts the pass to those slot numbers, which is what makes the rescue
    below additive: a slot already filled by the first pass is never repainted, so the
    rescue cannot change a row that was measured.
    """
    for i, record in decisions.items():
        if not record["kept"]:
            continue
        if only_slots is not None and record["slot"] not in only_slots:
            continue
        pixels = labels == i
        # At a lower threshold two neighbouring plants can grow into one component. Such a
        # component would hand one plant's pixels to another's slot, so it is skipped
        # rather than split: a rescue that is not clearly one plant is not a measurement.
        if only_slots is not None and (out[pixels] != 0).any():
            continue
        out[pixels] = record["slot"]
    return out


def segment(mask, box, n_plants=N_PLANTS, min_area=MIN_AREA, k=BRIDGE,
            min_extent=MIN_EXTENT, tolerance=TOLERANCE, band=SEED_BAND,
            probabilities=None, rescue_threshold=RESCUE_THRESHOLD):
    """Root mask + dish box -> label image: 0 background, label j for the plant in slot j.

    At most one component carries each label. A slot with no candidate stays empty, which
    `instance_masks` returns as an empty mask and `run.py` turns into a filled-in row.

    `probabilities` is the root probability map in the coordinates of `mask`, before the
    threshold that produced `mask` was applied. When it is given, every slot still empty
    after the first pass is re-examined once on `probabilities >= rescue_threshold`, under
    the same rules. Omitting it skips that pass entirely and returns what the floors alone
    produce, so this still runs on a mask by itself.
    """
    args = (n_plants, min_area, k, min_extent, tolerance, band)
    lab, decisions = candidates(mask, box, *args)
    out = fill(lab, decisions, np.zeros_like(lab))

    if probabilities is None:
        return out
    empty = [j for j in range(1, n_plants + 1) if not (out == j).any()]
    if not empty:
        return out

    rescued = (probabilities >= rescue_threshold).astype(np.uint8) * 255
    lab_r, decisions_r = candidates(rescued, box, *args)
    return fill(lab_r, decisions_r, out, only_slots=set(empty))


def explain(mask, box, n_plants=N_PLANTS, probabilities=None):
    """Every component with the reason this version kept or dropped it.

    Not called by `run.py`: this is the debugging view. `demo.ipynb` draws the rejected
    components with the reason each was rejected, and reading those reasons from the same
    function `segment` uses is what keeps the picture honest -- a rule that changes here
    changes the drawing with it. Passing `probabilities` adds `mean_p` and `max_p` to
    every record.
    """
    return list(candidates(mask, box, n_plants, probabilities=probabilities)[1].values())


def instance_masks(labels, n_plants=N_PLANTS):
    """One binary 0/255 mask per slot, left to right. This feeds step 4, `s4_rsa`.

    Always n_plants masks. The mask of an empty slot is all zeros, which `s4_rsa` reports
    as a measurement of zero parts; `run.py` turns that into a filled-in row.
    """
    return [((labels == j) * 255).astype(np.uint8) for j in range(1, n_plants + 1)]


def columns_of(labels, n_plants=N_PLANTS):
    """Mean column of every slot's instance, left to right; 0.0 for an empty slot.

    These are the column of one component, not the mean over everything that
    shared the slot, so they say where the plant is rather than where the plant and a
    piece of rim debris are on average.
    """
    return [column(labels, j) if (labels == j).any() else 0.0
            for j in range(1, n_plants + 1)]
