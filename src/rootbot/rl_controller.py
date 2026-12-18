"""A reinforcement-learning controller for the pipette of an OT-2 digital twin.

Same interface as `pid_controller.py`, so `control.py` drives either one:
`make_controller(model_path)` returns an object with `reset()` and `act(state, goal)`,
called at every control step (10 ms) with the voltages it returns applied to the motors.

- state: the `SimState` that `OT2Sim.step()` returns, for one robot. For example,
  `state.axis_position[0]` is the pipette position [x, y, z] relative to the robot
  base and `state.axis_velocity[0]` its velocity.
- goal: the target position [x, y, z] relative to the robot base, in metres.
- return: the voltages [vx, vy, vz] for the x, y and z motors (-24 V to 24 V).

`act()` does what the training environment does around the policy: it builds the same
observation as `ot2_gym_wrapper.py` and turns the policy's action into voltages the same
way its `step()` does. The two must stay in step, or the policy sees inputs it was never
trained on and quietly performs worse.
"""

import numpy as np
from stable_baselines3 import PPO, SAC, TD3

# Must match ot2_gym_wrapper.py: the action is normalised to [-1, 1] and multiplied by
# the 24 V supply. The constants are repeated here rather than imported, so that this
# file runs on its own without pulling in the wrapper and a second OT2Sim.
SUPPLY_VOLTAGE = 24.0

# Deadband compensation, for models trained against a wrapper that uses it.
#
# The twin's motors have a stiction threshold: driven from rest at the centre of the
# envelope, x does not move below 0.65 V, y below 0.55 V, and z moves at 0.30 V. A policy
# that stops while commanding less than that is at a fixed point -- the tip does not move,
# so the observation does not change, so it commands the same sub-threshold voltage
# forever. v9 ends every episode exactly there, stopped 1.9 mm from the goal on average.
#
# With compensation, an action above A_ZERO maps to at least V_DEAD on that axis, so every
# action the agent takes actually moves the tip, and an action below A_ZERO maps to a true
# 0 V so it can still choose to hold still.
V_DEAD = np.array([0.70, 0.60, 0.35], dtype=np.float32)  # [V] per axis, above measured
A_ZERO = 0.02  # |action| below this is a deliberate "hold", not a nudge

# Which mapping the policy in models/ was trained with. make_controller(model_path) is
# called with no second argument, so this default has to match that policy: False for
# anything trained against a wrapper that does not compensate for the deadband, True for
# one that does. Change it in the same commit that changes models/.
DEADBAND_DEFAULT = False


def action_to_voltage(action, deadband):
    """The action as motor voltages, exactly as the matching wrapper's step() does it."""
    action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    if not deadband:
        return action * SUPPLY_VOLTAGE
    magnitude = np.abs(action)
    # Below A_ZERO the agent is asking to stand still, which the motors do at 0 V anyway.
    # Above it, the remaining range is stretched onto [V_DEAD, SUPPLY_VOLTAGE], so the
    # smallest nudge the agent can ask for is the smallest one the motors actually make.
    scaled = V_DEAD + (magnitude - A_ZERO) / (1.0 - A_ZERO) * (SUPPLY_VOLTAGE - V_DEAD)
    return np.where(magnitude < A_ZERO, 0.0, np.sign(action) * scaled).astype(np.float32)

# The algorithms a delivered model may have been trained with. The zip does not name
# the one that wrote it, and loading with the wrong class raises rather than returning
# a broken model -- PPO.load() on a TD3 zip fails with "TD3Policy.__init__() got an
# unexpected keyword argument 'use_sde'" -- so try each in turn. Ordered by how often
# the search uses them, which only affects how many failed loads come first.
ALGORITHMS = (PPO, TD3, SAC)


def load_model(model_path):
    """The model in `model_path`, whichever of ALGORITHMS trained it."""
    errors = []
    for algorithm in ALGORITHMS:
        try:
            return algorithm.load(model_path, device="cpu")
        except Exception as error:  # wrong algorithm for this zip: try the next
            errors.append(f"{algorithm.__name__}: {type(error).__name__}: {error}")
    raise ValueError(
        f"{model_path} did not load as any of "
        f"{', '.join(a.__name__ for a in ALGORITHMS)}:\n  " + "\n  ".join(errors)
    )


class RLController:
    def __init__(self, model_path, deadband=DEADBAND_DEFAULT):
        self.model = load_model(model_path)
        self.deadband = deadband

    def reset(self):
        # The policy is feed-forward and the goal arrives with every act() call, so
        # there is no controller state to clear between goals (unlike the PID's
        # integral term).
        pass

    def act(self, state, goal):
        # The observation, exactly as in the wrapper's _observation(): the pipette
        # position, its velocity and the goal, as one float32 array of 9 values.
        observation = np.concatenate(
            [
                np.asarray(state.axis_position[0], dtype=np.float32),
                np.asarray(state.axis_velocity[0], dtype=np.float32),
                np.asarray(goal, dtype=np.float32),
            ]
        ).astype(np.float32)
        action, _ = self.model.predict(observation, deterministic=True)
        # The action as voltages, exactly as in the wrapper's step().
        return action_to_voltage(action, self.deadband)


def make_controller(model_path, deadband=DEADBAND_DEFAULT):
    return RLController(model_path, deadband=deadband)
