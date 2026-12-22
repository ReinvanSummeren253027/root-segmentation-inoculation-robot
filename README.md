# Root segmentation and inoculation robot

Find every plant root in a photograph of a Petri dish, measure it, and drive a pipetting
robot to the tip of each root to inoculate it.

![Annotation against prediction on a held-out plant](media/held_out_prediction.png)

*Left: the expert annotation shipped with the frame. Right: this model's prediction.
Neither this plant nor any frame of its video was used in training.*

## The problem

Plant researchers grow seedlings on agar plates to study how roots develop. Two jobs
follow, and both are done by hand:

1. **Measuring the roots.** Someone photographs the plate and traces each primary root to
   get its length. It is slow, it does not scale to a chamber full of plates, and two
   people tracing the same root do not get the same number.
2. **Inoculating the root tips.** To study how a root responds to a micro-organism, a
   droplet has to land *on the tip of the root* — a target about the width of a hair,
   in a different place on every plant.

This project does both from a single photograph.

## Approach

```
photograph of a plate
        |
        |  1. find the plate        classical CV: blur, Otsu, close, fill, largest blob
        |  2. segment the roots     U-Net, patch by patch, stitched back together
        |  3. split into plants     components assigned to sowing slots
        |  4. measure each root     skeleton -> graph -> longest path
        v
root length + root tip, per plant
        |
        |  5. pixels -> millimetres   the plate is a known size, so it is the scale
        |  6. drive the pipette       PID, or a policy trained with reinforcement learning
        |  7. stop, then drop         the droplet leaves the tip at the tip's speed
        v
an inoculated root tip
```

Three decisions worth pointing at:

**Instances are assigned to sowing slots, not ranked.** Keeping the *N* largest components
renumbers every plant to the right of a gap, so one failed seed corrupts every row after
it. The seeds are sown in an evenly spaced row, so plant *k*'s position is known before
anything is segmented — a missing plant then leaves an empty slot instead of shifting its
neighbours.

**A plant hangs from its seed.** A component is only accepted for a slot if it starts in
the band where seeds are sown. Without that rule a condensation streak on the plate rim
merges into whichever plant shares its column, and when the real root is short the streak
wins — so the reported length becomes a measurement of a water mark.

**Stopping is part of the control task.** The droplet leaves the pipette carrying the
pipette's velocity, so arriving at the root tip at speed throws the droplet off target
however precise the arrival was. Both the arrival check and the RL reward treat position
and speed as one condition.

## Results

Trained from scratch on the public dataset below, and scored on **7 held-out videos —
plants the model never saw**, rather than on neighbouring frames of plants it trained on.
Every number here is written by `scripts/train.py` and `scripts/evaluate.py` into
`models/root_segmentation.json` and `models/evaluation.json`.

| Metric | Value |
|---|---|
| Validation pixel **F1** | **0.8935** |
| Validation IoU | 0.8075 |
| Precision / recall | 0.9319 / 0.8582 |
| Trained on | 27 videos, 167 frames, 5928 patches |
| Held out | 7 videos, 40 frames, 5200 patches |
| Training | 13 epochs, early stopped, 9.2 min on one GPU |

F1 peaks at exactly the 0.5 threshold the pipeline runs at, so the model is not balanced
on a knife edge: 0.8817 at 0.3, 0.8932 at 0.4, **0.8935 at 0.5**, 0.8866 at 0.6, 0.8734 at
0.7.

On the frame walked through in `demo.ipynb`: precision 0.9523, recall 0.9173, F1 0.9345,
with all four primary roots measured and all four tips located.

![The robot inoculating root tips in simulation](media/pid_inoculating.gif)

The robot half drives the pipette to each tip and releases a droplet, in an Opentrons OT-2
simulation. Both a hand-tuned PID controller and a policy trained with reinforcement
learning are included, behind the same two-method interface, so swapping them is a
one-argument change.

## Data

This repository contains **no images**. The demonstration uses the public
[Root Segmentation Challenge](https://sites.google.com/sinc.unl.edu.ar/root-segmentation-challenge/home)
dataset, captured with the ChronoRoot open-hardware phenotyping system: 207 expert-
annotated frames across 34 time-lapse videos of *Arabidopsis thaliana*, 2464 x 3280,
infrared, four seedlings per plate.

> **Terms of use.** The dataset is released for **research purposes only**. If used in a
> publication, cite the ChronoRoot manuscript:
>
> Gaggion, N., Ariel, F., Daric, V., Lambert, É., Legendre, S., Roulé, T., Camoirano, A.,
> Milone, D., Crespi, M., Blein, T. and Ferrante, E., 2021. *ChronoRoot: High-throughput
> phenotyping by deep segmentation networks reveals novel temporal parameters of plant
> root system architecture.* GigaScience 10(7), giab052.
> <https://doi.org/10.1093/gigascience/giab052>

**How to obtain it:** download `Binary.zip` from the challenge's
[dataset folder](https://drive.google.com/drive/folders/1_j10DXMeSprowJGVrSqqLQQ3u-JqzM0J)
and put it in `data/`. The same folder holds the unlabelled test set. Those terms are why
the images are downloaded by whoever runs this rather than redistributed here, and why
`data/` is gitignored.

Two things about the data shape the code. The annotations are NIfTI volumes **stored
transposed** relative to their images, which fails silently if unnoticed. And frames
within one video are the same plant hours apart, so the split moves **whole videos** — a
frame-level split puts near-copies on both sides and the score measures memorisation.

## Setup

[uv](https://docs.astral.sh/uv/) handles the environment and the pinned versions in the
committed `uv.lock`.

```bash
uv sync
```

```bash
# Cut the downloaded dataset into patches, splitting by video
uv run python scripts/prepare_data.py data/Binary.zip

# Train the segmentation model
uv run python scripts/train.py

# Score it on the held-out videos
uv run python scripts/evaluate.py

# Measure every root in a directory of frames
uv run python -m rootcv.run data/raw/Binary/experiment1/1 -n 4 --no-dish -o lengths.csv
```

**Start with `demo.ipynb`** — it runs the pipeline on one held-out frame and draws every
stage, and it is committed with its outputs, so it reads on GitHub without running
anything.

The robot code needs an OT-2 digital twin package that is not publicly distributable, so
it is not a dependency of this project. The controllers, the Gymnasium environment, the
coordinate transform and the trained policy are all here to read; reproducing the
simulation runs needs that package installed separately.

## Layout

```
src/rootcv/     the vision pipeline, one module per stage, no training code in it
src/rootbot/    controllers, the training environment, and the robot integration
scripts/        prepare_data.py, train.py, evaluate.py
models/         the trained segmentation model, with the record of the run that made it
demo.ipynb      the pipeline on one held-out frame, stage by stage
```

## What is deliberately not here

This is a public rewrite of a project originally built against a research partner's
proprietary dataset. Under the data agreement covering that work, none of it may be
published, so this repository contains **no partner images, masks, annotations or derived
outputs**, **no model weights trained on partner data** — the model here is trained from
scratch on the public dataset above — **no credentials or secrets**, and no partner- or
course-provided material. It was started as a new Git repository rather than a copy, so
none of that exists in its history either.

## Licence

[MIT](LICENSE). The dataset is **not** MIT licensed — see "Data" for its terms.
