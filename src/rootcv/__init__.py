"""The root measurement pipeline: a plate photograph in, a root length per plant out.

One module per step, numbered in the order they run:

    s1_preprocessing.py  find the Petri dish, crop, pad, cut into patches, restore
    s2_segmentation.py   the U-Net, patch by patch, into a root probability map
    s3_instances.py      the root mask split into one mask per sowing slot
    s4_rsa.py            skeleton, primary root, its length and its tip
    run.py               the four steps applied to a directory of images

(The `s` is there because a Python name may not start with a digit.)

**This is one pipeline, not a framework.** There is no config object, no stage registry
and no feature flags: what is here is what runs, so reading these five files tells you
exactly how a number was produced.

**No training code.** Nothing in this package imports the training script, and nothing
calls `.backward()`, an optimiser or a `DataLoader`. Training lives in `scripts/train.py`
and writes a checkpoint; this package only ever reads one.
"""
