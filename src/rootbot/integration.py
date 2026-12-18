"""The integrated system: the vision pipeline and both controllers, joined up.

This is where the two halves of the project meet. `predict()` turns a photograph of a
plate into root-tip pixels, `coordinates.pixel_to_robot` turns those pixels into robot
coordinates, and `control.inoculate` drives the pipette there and releases a droplet.

- predict -> (root_mask, crop_box, root_tips): the root mask of the whole photo
  (uint8, 0 or 255), the detected plate crop (u0, v0, W, H), and the primary root tip
  of each plant as (u, v) pixels of the photo.
- make_controller -> a controller with reset() and act(state, goal).

Running this file inoculates the root tips on the plate under the robot, first with the
PID controller and then with the learned policy, each in its own simulation:

    uv run python -m rootbot.integration

There is no second copy of the vision code here and no settings file: the robot runs the
same four stages, through the same `analyse_image`, that the offline pipeline runs. The
two cannot drift into being different pipelines.

See README.md, "Integration approach".
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
REPO = SRC.parent

# Importable whether this file is run as a module or by path.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rootbot import control  # noqa: E402
from rootbot.coordinates import pixel_to_robot  # noqa: E402
from rootbot.pid_controller import make_controller as make_pid  # noqa: E402

from rootcv import s2_segmentation  # noqa: E402
from rootcv.run import analyse_image  # noqa: E402

#: The segmentation model, loaded on the first predict() and kept.
_MODEL = None


def _model():
    """(model, patch_size, device), loaded once. pick_device() falls back to the CPU
    when there is no CUDA device, and load_model() verifies the checkpoint's SHA-256 so a
    swapped or truncated weights file fails loudly instead of predicting nonsense."""
    global _MODEL
    if _MODEL is None:
        _MODEL = s2_segmentation.load_model()
    return _MODEL


def predict_slots(image_path):
    """One plate photo -> (root_mask, crop_box, slot_tips), all in photo pixels.

    `slot_tips` has one entry per sowing slot, left to right, and `None` for a slot the
    pipeline found no plant in. `predict()` below drops those, because the robot only
    wants tips to drive to. Measurement keeps them: a slot that lost its plant is a root
    tip that never gets inoculated, which is the most expensive failure this system has,
    and counting only the tips that were found would hide it.
    """
    mask, box, _columns, plants = analyse_image(Path(image_path), *_model())

    # A sowing slot the pipeline found nothing for is reported as zero parts with the tip
    # at (0, 0). That is a "nothing here", not a root tip in the corner of the photo.
    slots = [(p["tip_x"], p["tip_y"]) if p["parts"] else None for p in plants]

    return mask, box, slots


def predict(image_path):
    """One plate photo -> (root_mask, crop_box, root_tips), all in photo pixels."""
    mask, box, slots = predict_slots(image_path)
    return mask, box, [tip for tip in slots if tip is not None][:10]


#: The trained policy that make_controller("rl") loads.
RL_MODEL = REPO / "models" / "rl_policy.zip"

#: Name -> how to build that controller. A new variant is one more entry, and nothing
#: downstream changes: control.py only ever calls reset() and act().
CONTROLLERS = {
    "pid": make_pid,
    "rl": lambda: _make_rl(RL_MODEL),
}


def _make_rl(model_path):
    """The RL controller, imported late so the PID path needs no PyTorch."""
    from rootbot.rl_controller import make_controller

    return make_controller(model_path)


def make_controller(name):
    """The controller called `name`, ready to use: reset() and act(state, goal)."""
    try:
        factory = CONTROLLERS[name]
    except KeyError:
        raise ValueError(
            f"unknown controller {name!r}; known: {sorted(CONTROLLERS)}"
        ) from None
    return factory()


#: How close the pipette must be to the root tip before the droplet is released [m], per
#: controller. The PID converges to 0.08 mm, so it gets the tight tolerance. The learned
#: policy stops dead -- 0.000 mm/s on every goal -- but parks 1.9 to 2.7 mm short, so at
#: 0.1 mm it would never release a droplet at all and the plate would go uninoculated.
#: Each controller gets a tolerance it can actually meet; README.md reports both, and the
#: measured drop error of each is in "Benchmark results".
#:
#: The *speed* threshold is the same for both and is not negotiable: a droplet leaves the
#: pipette with the pipette's velocity, so it has to have stopped before the drop whatever
#: its position error is.
ARRIVAL = {"pid": 0.0001, "rl": 0.005}


def inoculate_plate(name, render=False):
    """Inoculate every root tip on the plate under the robot, with one controller.

    The whole integrated system in one function: photograph the plate, find the root
    tips, convert them to robot coordinates, drive to each one and drop. Returns the
    drop error per tip [m], or None for a tip the controller never settled on.

    Its own simulation, so each controller starts from the same place and neither
    inherits the other's droplets.
    """
    from ot2_twin.sim import OT2Sim          # only this path needs the physics engine

    sim = OT2Sim(num_robots=1, render=render)
    try:
        mask, box, tips = predict(sim.get_plate_image())
        print(f"{name}: {len(tips)} root tips, dish {box}, "
              f"{mask.mean() / 255:.4%} root pixels")

        controller = make_controller(name)
        state, errors = sim.state(), []
        for u, v in tips:
            goal = pixel_to_robot(u, v, box)
            state, info = control.inoculate(sim, controller, goal, state,
                                            position_threshold=ARRIVAL[name])
            errors.append(info["drop_error"])
            print(f"  tip ({u:5d},{v:5d})  steps {info['steps']:4d}  " +
                  (f"drop {1000 * info['drop_error']:7.3f} mm"
                   if info["drop_error"] is not None else "NO DROP"))

        landed = [e for e in errors if e is not None]
        print(f"{name}: {len(landed)}/{len(tips)} droplets" +
              (f", mean {1000 * sum(landed) / len(landed):.3f} mm" if landed else ""))
        return errors
    finally:
        sim.close()


def main():
    """Inoculate the plate under the robot with each controller in turn."""
    for name in ("pid", "rl"):
        inoculate_plate(name)


if __name__ == "__main__":
    main()
