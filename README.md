# Root segmentation and inoculation robot

Find every plant root in a photograph of a Petri dish, measure it, and drive a pipetting
robot to the tip of each root to inoculate it — in simulation, to sub-millimetre accuracy.

![The robot inoculating root tips under PID control](media/pid_inoculating.gif)

---

## The problem

Plant researchers grow seedlings on agar plates and study how their roots develop. Two
jobs follow, and both are done by hand today:

1. **Measure the roots.** A plate holds five seedlings. Someone photographs it and traces
   each primary root to get its length. It is slow, it does not scale to a growth chamber
   full of plates, and two people tracing the same root do not get the same number.
2. **Inoculate the root tips.** To study how a root responds to a micro-organism, a
   droplet has to land *on the tip of the root* — a target roughly the width of a hair,
   somewhere on a 150 mm plate, in a different place on every plant.

This project does both, automatically, from one photograph: a computer vision pipeline
that turns the photograph into a root length and a root tip for every plant, and a
controller that drives a pipetting robot to each of those tips and releases a droplet.

## What it does

```
photograph of a plate
        |
        |  1. find the Petri dish          classical CV: blur, Otsu, close, fill
        |  2. segment the roots            U-Net, patch by patch
        |  3. split into plants            components assigned to sowing slots
        |  4. measure each root            skeleton -> graph -> longest path
        v
root length + root tip, per plant
        |
        |  5. pixels -> robot coordinates  the dish is a 150 mm plate, so it is the scale
        |  6. drive the pipette there      PID, or a policy trained with RL
        |  7. stop, then drop              the droplet leaves the tip at the tip's speed
        v
an inoculated root tip
```

Each numbered step is one module, and the arrows are the only interface between them.

## Results

### Vision

Trained from scratch on the public dataset below by `scripts/train.py`, and scored on
**7 held-out videos — plants the model never saw**, not on neighbouring frames of plants
it trained on. Every number here comes from `models/root_segmentation.json` and
`models/evaluation.json`, which those scripts write.

| Metric | Value |
|---|---|
| Validation pixel **F1** | **0.8935** |
| Validation IoU | 0.8075 |
| Precision / recall | 0.9319 / 0.8582 |
| Trained on | 27 videos, 167 frames, 5928 patches |
| Held out | 7 videos, 40 frames, 5200 patches |
| Training time | 9.2 min on an RTX 5070 Laptop, 13 epochs, early stopped |
| Checkpoint | 7.82 MB |

The threshold curve is flat where it matters, which says the model is not balanced on a
knife edge — F1 peaks at exactly the 0.5 the pipeline runs at:

| Threshold | 0.3 | 0.4 | **0.5** | 0.6 | 0.7 |
|---|---|---|---|---|---|
| Precision | 0.8537 | 0.9019 | **0.9319** | 0.9523 | 0.9679 |
| Recall | 0.9117 | 0.8847 | **0.8582** | 0.8294 | 0.7956 |
| F1 | 0.8817 | 0.8932 | **0.8935** | 0.8866 | 0.8734 |

On the single held-out frame walked through in `demo.ipynb`: precision 0.9523, recall
0.9173, F1 0.9345, with all four primary roots measured and all four tips located.

![Annotation against prediction on a held-out plant](media/held_out_prediction.png)

Left, the annotation that ships with the frame; right, the prediction. Neither the plant
nor any frame of its video was in training.

### Control

100 goals drawn at random from the work envelope, droplet measured against the goal it was
given. The learned policy is measured at a 5 mm arrival tolerance because at the PID's
0.1 mm it never releases a droplet at all: it stops dead, but about 2 mm short.

| Metric | PID | RL policy |
|---|---|---|
| Goals | 100 | 100 |
| Droplets released | 100 | 100 |
| Missed beyond 10 mm | 0 | 0 |
| Drop error, mean [mm] | **0.086** | 2.318 |
| Drop error, 90th percentile [mm] | 0.086 | 3.714 |
| Drop error, max [mm] | 0.089 | 4.860 |
| Simulated time per goal [s] | 2.024 | **1.093** |

The PID is 27× more accurate and 1.85× slower. Its 100 droplets land within 0.003 mm of
each other, two decades inside the 1 mm the application asks for; the learned policy
spreads over 2 mm but gets there in half the time.

![Mean episode return against control steps, over 3 million steps of training](media/rl_training_curve.png)

Training the policy: mean episode return against control steps, over 3 million steps. The
return climbs out of its initial −240 within about half a million steps and then flattens
— the policy has learned to arrive and stop, and the remaining 2.5 million steps buy very
little. That flat tail is the reward design problem above, visible in the curve: there is
almost nothing left for the policy to gain by closing the last millimetre.

**The honest conclusion is that the PID wins this one.** The interesting part is why the
RL policy loses: it learned to stop, which is the hard half of the task, but the reward
stops distinguishing 0.9 mm from 0.1 mm once the episode terminates, so arrivals cluster
just inside the threshold instead of converging on the goal. That is a reward design
problem, not a training problem, and `ot2_gym_wrapper.py` documents the three reward
shapes it took to get that far.

![The learned policy inoculating a plate](media/rl_inoculating.gif)

## Data

This repository contains **no images**. The demonstration uses the public
[Root Segmentation Challenge](https://sites.google.com/sinc.unl.edu.ar/root-segmentation-challenge/home)
dataset, captured with the ChronoRoot open-hardware phenotyping system.

> **Terms of use.** The dataset is released for **research purposes only**. If you use it
> in a publication, cite the ChronoRoot manuscript:
>
> Gaggion, N., Ariel, F., Daric, V., Lambert, É., Legendre, S., Roulé, T., Camoirano, A.,
> Milone, D., Crespi, M., Blein, T. and Ferrante, E., 2021. *ChronoRoot: High-throughput
> phenotyping by deep segmentation networks reveals novel temporal parameters of plant
> root system architecture.* GigaScience 10(7), giab052.
> <https://doi.org/10.1093/gigascience/giab052>

Because of those terms the images are downloaded by whoever runs this, never redistributed
here, and `data/` is gitignored. Fill in the form linked from the challenge page to get the
download link, then point `scripts/prepare_data.py` at `Binary.zip`.

What is in it, and what that means for the pipeline:

| | |
|---|---|
| Frames | 1542, of which **207 are annotated**, across **34 time-lapse videos** |
| Image | 2464 x 3280, infrared, four seedlings per plate |
| Annotation | NIfTI `.nii.gz` beside the frame, **stored transposed** relative to it |
| Root pixels | about 0.1 % of a frame |
| Test set | `Test.zip` holds 935 frames and **no annotations** — the challenge kept the labels to score submissions |

Two consequences worth stating plainly. There is **no public test ground truth**, so every
score reported here is on a held-out validation split, and the split moves **whole videos**:
frames within one video are the same plant hours apart, so splitting frames would put
near-copies on both sides and the score would measure memorisation. And these frames are
already cropped to the growing area with no dish rim in view, so the pipeline runs with
`--no-dish`; the Petri dish detection is for the robot's own plate photographs.

## Setup

[uv](https://docs.astral.sh/uv/) handles the environment and the exact dependency
versions, which are pinned in the committed `uv.lock`.

```bash
uv sync
```

### Run the demonstration

```bash
# 1. Cut the downloaded dataset into patches, splitting by video (writes data/patches/)
uv run python scripts/prepare_data.py data/Binary.zip

# 2. Train the segmentation model (writes models/root_segmentation.pt and .json)
uv run python scripts/train.py

# 3. Score it on the held-out videos
uv run python scripts/evaluate.py

# 4. Measure every root in a directory of frames
uv run python -m rootcv.run data/raw/Binary/experiment1/1 -n 4 --no-dish -o root_lengths.csv
```

`demo.ipynb` runs the same pipeline on a single frame from a **held-out video** and draws
every intermediate step: the root probability map, the prediction against the shipped
annotation with per-frame precision/recall/F1, the per-plant instances with the reason
every rejected component was rejected, and the measured primary root with its tip. Start
there — it is committed with its outputs, so it reads on GitHub without running anything.

### Running the robot half

The robot code runs against an Opentrons OT-2 digital twin (`ot2_twin`) that is **not a
dependency of this project** and is not publicly distributable. The controllers, the
Gymnasium environment, the coordinate transform and the trained policy are all here and
can be read; reproducing the simulation runs needs that package installed separately:

```bash
uv run python -m rootbot.integration     # needs ot2_twin
```

## Layout

```
src/rootcv/              the vision pipeline — no training code anywhere in it
  s1_preprocessing.py      find the dish, crop, pad, patch, restore
  s2_segmentation.py       the U-Net, patch by patch, to a probability map
  s3_instances.py          the root mask split into one mask per sowing slot
  s4_rsa.py                skeleton, primary root, its length and its tip
  run.py                   the four steps applied to a directory
  segmentation_model.py    the U-Net architecture

src/rootbot/             the robot half
  pid_controller.py        hand-tuned PID, NumPy only
  rl_controller.py         the trained policy, same interface
  ot2_gym_wrapper.py       the environment that policy was trained in
  coordinates.py           root-tip pixels -> robot coordinates
  control.py               the control loop: arrive, stop, drop, hold
  integration.py           the two halves joined up

scripts/                 prepare_data.py, train.py, evaluate.py
models/                  the trained segmentation model and the RL policy
media/                   simulation recordings and figures
```

## Design decisions worth reading

**Training patches are cut by the inference code.** `scripts/prepare_data.py` calls
straight into `rootcv.s1_preprocessing`, so a training patch is by construction the thing
the model is later shown. Cutting them separately shifts the input distribution with no
error raised anywhere, and a worse model as the only symptom.

**Instances are assigned to sowing slots, not ranked.** Keeping the five largest
components renumbers every plant to the right of a gap, so one failed seed corrupts every
row after it. The seeds are sown in an evenly spaced row, so plant *k*'s position is known
before anything is segmented — a missing plant then leaves an empty slot instead of
shifting its neighbours.

**A plant hangs from its seed.** A component is only accepted for a slot if it starts in
the band where seeds are sown. Without that rule a condensation streak on the plate rim,
2000 px below the seedling, merges into whichever plant shares its column, and when the
real root is short the streak wins — so the reported length becomes a measurement of a
water mark. This single rule roughly halved the measurement error.

**The controller interface is two methods.** `reset()` and `act(state, goal)`, and nothing
else. `control.py` never learns which controller it is driving, so swapping a hand-tuned
PID for a neural network policy is a one-argument change with no edit to the control loop.

**Stopping is part of the task.** The droplet leaves the pipette carrying the pipette's
velocity, so arriving at the root tip at speed throws the droplet off target however
precise the arrival was. Both the arrival check and the RL reward treat position and speed
as one condition.

**Placeholders are labelled as placeholders.** A slot with no plant still produces a row,
because dropping it would renumber the rest — but the row carries `measured=False` and a
length of zero, not a plausible-looking guess that would get averaged into a result.

## What is deliberately not here

This is a public rewrite of a project originally built against a research partner's
proprietary dataset. Under the data agreement covering that work, none of it may be
published, so this repository contains:

- **no partner images, masks, annotations or sample identifiers**, and no figures,
  notebook outputs or screenshots derived from them;
- **no model weights trained on that data** — the segmentation model here is trained from
  scratch on the public dataset above;
- **no credentials, tokens or environment files**;
- **no course or partner-provided material**.

The repository was started as a new Git repository rather than a copy, so none of that
data exists in its history either. The code, the architecture and the design decisions are
my own work; the vision pipeline and the controllers are ported from the original project,
rewritten to describe what they do rather than which assignment they came from.

## Licence

[MIT](LICENSE). The dataset is **not** MIT licensed — see "Data" above for its terms.
