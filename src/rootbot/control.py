"""The control loop of the integrated system.

One root tip, start to finish: drive the pipette to the goal, wait until it has actually
stopped, drop the inoculum, hold position while the droplet falls.

This is the integration, not a measurement of it. Everything that measures or records the
system calls this one loop, so what is benchmarked is what runs.

Both controllers go through here unchanged. The loop never learns which one it is
driving: it only calls `reset()` and `act(state, goal)`. Swapping the hand-tuned PID for
the learned policy is a one-argument change, with no edit anywhere in this file.

The thresholds below are **arguments with defaults**, not constants a caller reassigns,
so a sweep over them passes values in and stays reproducible from the code.
"""

import time

import numpy as np

#: When the pipette counts as arrived [m] and as stopped [m/s]. See README.md,
#: "Integration settings", for the measurement behind each.
POSITION_THRESHOLD = 0.0001
SPEED_THRESHOLD = 0.0005

#: Give up on a root tip after this many control steps (1000 x 10 ms = 10 s).
MAX_STEPS = 1000

#: Control steps to hold position after the drop, while the droplet falls. At 0 V the
#: z axis sinks, and the droplet is only recorded once it reaches the plate.
SETTLE_STEPS = 50


def position(state):
    """Pipette position of robot 0 relative to its base [m]."""
    return np.asarray(state.axis_position[0], dtype=float)


def velocity(state):
    """Pipette velocity of robot 0 [m/s]."""
    return np.asarray(state.axis_velocity[0], dtype=float)


def drive_to(sim, controller, goal, state=None,
             position_threshold=POSITION_THRESHOLD,
             speed_threshold=SPEED_THRESHOLD,
             max_steps=MAX_STEPS):
    """Run the controller until the pipette has reached `goal` and stopped there.

    Returns (state, info) with the error, speed and steps it ended on, and whether both
    thresholds were met. `reset()` goes here because clearing the controller is part of
    the contract for a new goal; without it the PID carries its integral over from the
    previous tip and stalls about 0.3 mm short.

    Both thresholds have to be met. Position alone is not enough: a droplet leaves the
    pipette with the pipette's velocity, so dropping while still moving lands it off
    target however close the pipette was.
    """
    goal = np.asarray(goal, dtype=float)
    state = sim.state() if state is None else state
    controller.reset()

    error = float(np.linalg.norm(goal - position(state)))
    speed = float(np.linalg.norm(velocity(state)))
    steps = 0
    for steps in range(1, max_steps + 1):
        state = sim.step(controller.act(state, goal))
        error = float(np.linalg.norm(goal - position(state)))
        speed = float(np.linalg.norm(velocity(state)))
        if error < position_threshold and speed < speed_threshold:
            break

    reached = error < position_threshold and speed < speed_threshold
    return state, {"error": error, "speed": speed, "steps": steps, "reached": reached}


def inoculate(sim, controller, goal, state=None, settle_steps=SETTLE_STEPS, **thresholds):
    """Drive to `goal`, drop there and hold position while the droplet falls.

    Adds two things to the info, both None if the pipette never settled or the droplet
    missed the plate:

    - `drop_position`: where the droplet landed, (x, y) in metres relative to the robot
      base -- the same frame `pixel_to_robot` returns goals in. The benchmark needs the
      position and not just a distance, because it measures the droplet against a
      *reference* root tip, which is not the goal the robot was driven to.
    - `drop_error`: the distance in the plate's plane between that position and the goal.

    `thresholds` is passed straight to `drive_to`.
    """
    goal = np.asarray(goal, dtype=float)
    landed_before = len(sim.droplet_positions[0])

    state, info = drive_to(sim, controller, goal, state, **thresholds)
    if not info["reached"]:
        return state, {**info, "drop_error": None, "drop_position": None}

    t0 = time.perf_counter()
    sim.drop()
    for _ in range(settle_steps):
        state = sim.step(controller.act(state, goal))
    info["drop_seconds"] = time.perf_counter() - t0

    landed = sim.droplet_positions[0][landed_before:]
    if not landed:
        return state, {**info, "drop_error": None, "drop_position": None}

    # droplet_positions are world coordinates; the goal is relative to the robot's base.
    # Only x and y: z is wherever the plate surface is.
    where = np.asarray(landed[-1], dtype=float) - np.asarray(sim.bases[0], dtype=float)
    return state, {**info,
                   "drop_position": where[:2],
                   "drop_error": float(np.linalg.norm(where[:2] - goal[:2]))}
