"""A hand-tuned PID controller for the pipette of an Opentrons OT-2 digital twin.

`make_controller()` returns an object with `reset()` and `act(state, goal)`. A caller
drives the pipette to a goal by calling `reset()` once and then `act(state, goal)` at
every control step (10 ms), applying the voltages it returns.

- state: the `SimState` that `OT2Sim.step()` returns, for one robot. For example,
  `state.axis_position[0]` is the pipette position [x, y, z] relative to the robot
  base and `state.axis_velocity[0]` its velocity.
- goal: the target position [x, y, z] relative to the robot base, in metres.
- return: the voltages [vx, vy, vz] for the x, y and z motors (-24 V to 24 V).

This module imports NumPy only, so it can be dropped into a simulation loop on its own.
The reinforcement-learning alternative with the same interface is `rl_controller.py`;
`control.py` drives either one without knowing which it has.
"""

import numpy as np

DT = 0.01  # [s] one control step
SUPPLY_VOLTAGE = 24.0  # [V] the motors run on a 24 V supply; larger values do nothing

AXIS_NAMES = ("x", "y", "z")

# ---------------------------------------------------------------------------------
# The tuned gains, one row per axis. Measured in pid_tuning.ipynb; the rounds behind
# them are in the Tuning strategy section of README.md.
#
# All three axes ended on the same numbers. That is a result, not a shortcut: with
# INTEGRAL_BAND and Z_FEEDFORWARD below doing the work that z's old Ki of 1000 was
# doing, the thing that made z special went away, and a sweep per axis landed on the
# same row three times. See README.md, "Why all three axes share one gain set".
# ---------------------------------------------------------------------------------
GAINS = {
    #         Kp      Ki     Kd
    "x": (1000.0, 1000.0, 20.0),
    "y": (1000.0, 1000.0, 20.0),
    "z": (1000.0, 1000.0, 20.0),
}

# [m] The integral term only accumulates while the axis is within this distance of its
# goal. Outside the band the stored integral is held, not cleared.
#
# This is the fix for the overshoot. A long move leaves voltage saturation about 30 mm
# from the goal, still at full speed, and the axis then coasts in on drivetrain
# friction -- the controller never commands a reverse voltage. With a plain integrator
# that whole coast is spent accumulating error, which leaves a surplus voltage still
# pushing forward when the axis arrives, and the axis sails past by
# (surplus voltage) / Kp. Gating the integrator to the last 3 mm removes the surplus
# and leaves its real job, pushing through friction at the very end, untouched.
INTEGRAL_BAND = 0.003

# [V] added to the z output on every step, before the feedback term. The twin was
# measured sinking at -0.00666 m/s with 0 V on every motor, so z needs a non-zero voltage
# just to hold station. Supplying that constant directly means the integral no longer
# has to build it up inside the band, which is the last of the overshoot. Measured: a
# sweep over 0.00-2.50 V has a clean minimum of z overshoot at 1.50 V, and 1.45-1.60 V
# all give the same result, so this sits on a plateau rather than on a lucky value.
Z_FEEDFORWARD = 1.5


class AxisPID:
    """One PID controller for one axis.

    u = feedforward + Kp * error + Ki * integral(error) - Kd * velocity

    Three deliberate choices, all repeated in README.md under Implementation:

    - The derivative term uses the measured axis velocity, not the difference between
      successive errors. The two are the same thing when the goal is constant, but the
      measured velocity does not jump when the goal changes and does not amplify noise
      by dividing by DT.
    - The integral only runs inside `band` of the goal (INTEGRAL_BAND above).
    - The integral stops accumulating while the output is saturated (anti-windup).
      Without it a long move winds the integrator up on the way, and the pipette
      overshoots when it arrives.
    """

    def __init__(self, kp, ki, kd, band=INTEGRAL_BAND, feedforward=0.0,
                 output_limit=SUPPLY_VOLTAGE):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.band = band
        self.feedforward = feedforward
        self.output_limit = output_limit
        self.reset()

    def reset(self):
        """Clear the integral. Called before every new goal."""
        self.integral = 0.0

    def act(self, position, velocity, goal):
        """The voltage for this axis, given its position, velocity and target [m]."""
        error = goal - position

        # The term this step would contribute if the integrator were allowed to run.
        # Outside the band it is not: the stored value is carried unchanged.
        if self.band is None or abs(error) <= self.band:
            integral = self.integral + error * DT
        else:
            integral = self.integral

        unclipped = self.feedforward + self.kp * error + self.ki * integral - self.kd * velocity
        output = float(np.clip(unclipped, -self.output_limit, self.output_limit))

        # Anti-windup: keep the new integral only if the output is not saturated, or if
        # this step's error pushes the output back out of saturation. Otherwise the
        # integrator keeps growing while the motor can no longer respond to it.
        saturated = output != unclipped
        if not saturated or np.sign(error) != np.sign(unclipped):
            self.integral = integral

        return output


class PIDController:
    """Three independent AxisPIDs, one per axis, as the task hint asks for.

    The axes are not coupled in the twin -- each is its own motor -- so there is
    nothing to share between them except the control step.
    """

    def __init__(self, gains=None, z_feedforward=None, band=None):
        gains = GAINS if gains is None else gains
        z_feedforward = Z_FEEDFORWARD if z_feedforward is None else z_feedforward
        band = INTEGRAL_BAND if band is None else band

        self.axes = []
        for name in AXIS_NAMES:
            kp, ki, kd = gains[name]
            feedforward = z_feedforward if name == "z" else 0.0
            self.axes.append(AxisPID(kp, ki, kd, band=band, feedforward=feedforward))

    def reset(self):
        for axis in self.axes:
            axis.reset()

    def act(self, state, goal):
        position = state.axis_position[0]
        velocity = state.axis_velocity[0]
        goal = np.asarray(goal, dtype=float)

        return np.array(
            [
                axis.act(position[i], velocity[i], goal[i])
                for i, axis in enumerate(self.axes)
            ]
        )


def make_controller():
    return PIDController()
