"""A Gymnasium environment around the OT-2 digital twin, for training the RL controller.

The task the agent learns: drive the pipette tip to a goal position anywhere in the work
envelope and *stop* there. Stopping is part of the task, not a detail — the inoculum
droplet leaves the tip carrying the tip's velocity, so a tip that arrives fast throws the
droplet off the root.

The twin has no "move to this position" command: each axis is a DC motor driven by a
voltage, so the agent outputs voltages and the pipette has momentum. That is why the
observation carries the velocity as well as the position.

Two attributes are part of this class's public surface, read by `integration.py` and by
the evaluation scripts, so do not rename them:

- `sim`           the `OT2Sim` instance
- `goal_position` the current target `[x, y, z]` relative to the robot base [m]

Only NumPy, Gymnasium and the digital twin are imported, so the environment can be used
without pulling in the computer vision half of the project.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from ot2_twin import OT2Sim

# The motors run on a 24 V supply, so this is the largest voltage that has any effect.
SUPPLY_VOLTAGE = 24.0

# The work envelope, in metres relative to the robot base, measured by driving each axis
# to its stop at full voltage and reading off where it came to rest. Each bound is a hard
# mechanical end stop. See README.md, "Work envelope".
ENVELOPE_LOW = np.array([-0.1871, -0.1706, 0.1389], dtype=np.float32)
ENVELOPE_HIGH = np.array([0.2601, 0.2196, 0.2599], dtype=np.float32)

# Goals are drawn this far inside the envelope. A goal exactly on an end stop can only
# be reached by pressing against it, which is both unrealistic and unreachable with the
# pipette "stopped but not stalled", so it would teach the agent the wrong thing.
GOAL_MARGIN = 0.005  # [m]

# The task counts as complete when the tip is this close to the goal and this slow.
#
# 0.5 mm, deliberately half the 1 mm accuracy the application asks for, and smaller than
# both the pipette tip and a seedling root. The threshold is a ceiling on the accuracy the
# agent has any reason to learn, not a target: once the episode terminates, the reward
# stops distinguishing 0.9 mm from 0.1 mm, so arrivals cluster just inside it. Put the
# threshold on the 1 mm band edge and roughly half of the arrivals land outside the band,
# which the 90th percentile then reports. Half the band leaves room for that spread.
#
# 0.01 m/s is 0.1 mm of travel in one 10 ms control step: 2 % of the 0.4981 and 0.4998
# m/s that x and y level off at, and 7 % of z's 0.1400 m/s upwards.
DISTANCE_THRESHOLD = 0.0005  # [m]
SPEED_THRESHOLD = 0.01  # [m/s]

# Reward given once, on the step that terminates the episode at the goal. It is worth
# about half an episode's distance penalty: the first smoke run averaged -196 per
# episode over 1000 steps (-318 on the evaluation env). The bonus is therefore not the
# main incentive to arrive — stopping the clock early is, because terminating at step t
# avoids the distance penalty of the remaining 1000 - t steps. The bonus only breaks the
# tie between arriving and hovering just outside the threshold.
GOAL_BONUS = 100.0

# The dwell term: where it pays, and how much per control step.
#
# Deliberately looser than the termination thresholds above, so the agent is paid for
# approximately the right behaviour long before it can achieve exactly the right
# behaviour. 5 mm and 0.02 m/s is a window the trained policies already pass through --
# `v0` reaches a median closest approach of 3.226 mm -- so the term is earned from the
# first rollouts rather than never.
CAPTURE_RADIUS = 0.005  # [m]
CAPTURE_SPEED = 0.02  # [m/s]

# The most the dwell term can pay, reached only at the goal itself; it decays
# exponentially from there. Scaled against `-distance`, not against the progress reward
# wrapper_v2 used (its 0.0005 would be invisible here). Terminating still dominates
# everything: +100 plus the distance penalty of the remaining steps avoided.
DWELL_BONUS = 0.01

# How quickly the bonus decays: it is divided by e for every DWELL_SCALE of distance.
#
# 1 mm, chosen against where v8 stops rather than against the window. v8 parks between
# 0.959 mm and 4.115 mm, so the last millimetre is the stretch that needs the steepest
# gradient, and a 1 mm scale puts most of the bonus's variation inside it: 0.0061 at
# 0.5 mm, 0.0037 at 1 mm, 0.0014 at 2 mm, 0.0001 at the 5 mm edge. v5's linear falloff
# changed by 0.002 per millimetre everywhere; this changes by 0.0063 per millimetre over
# the last one.
DWELL_SCALE = 0.001  # [m]


class OT2Env(gym.Env):
    """Move the OT-2 pipette tip to a random goal in the work envelope and stop."""

    metadata = {"render_modes": []}

    def __init__(self, render=True, max_steps=1000):
        super(OT2Env, self).__init__()
        # don't call this attribute self.render: that would overwrite the render() method below
        self.render_enabled = render
        self.max_steps = max_steps

        # Create the simulation environment (turn rendering off for training: it slows the simulation down to real time)
        self.sim = OT2Sim(num_robots=1, render=render)

        # Define action and observation space
        # They must be gym.spaces objects
        #
        # The action is the voltage for the x, y and z motors, normalised to [-1, 1]
        # and multiplied by the 24 V supply in step(). The Stable Baselines 3 tips
        # recommend this over a raw [-24, 24] range: the policy's Gaussian starts off
        # roughly unit-scaled, so a symmetric unit box needs no rescaling of the
        # network output and keeps the entropy term meaningful.
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        # [pipette_x, pipette_y, pipette_z, velocity_x, velocity_y, velocity_z,
        #  goal_x, goal_y, goal_z], unbounded so no observation can ever fall outside
        # the declared space (positions and velocities are bounded in practice, but by
        # the physics, not by this space).
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32
        )

        # The goal for the current episode, filled in by reset(). Part of the public
        # surface: integration.py reads it, so the name is fixed.
        self.goal_position = np.zeros(3, dtype=np.float32)

        # keep track of the number of control steps (calls to step(); one control step is 10 ms of simulated time)
        self.steps = 0

    def _observation(self, state):
        """The 9-value observation from a SimState: position, velocity, goal."""
        return np.concatenate(
            [
                np.asarray(state.axis_position[0], dtype=np.float32),
                np.asarray(state.axis_velocity[0], dtype=np.float32),
                self.goal_position,
            ]
        ).astype(np.float32)

    def reset(self, seed=None, options=None):
        # Gymnasium requires reset to accept a seed (for reproducibility) and options
        super().reset(seed=seed)

        # A random goal inside the work envelope. Drawn from self.np_random, not
        # np.random, so a seeded environment really is reproducible.
        self.goal_position = self.np_random.uniform(
            low=ENVELOPE_LOW + GOAL_MARGIN, high=ENVELOPE_HIGH - GOAL_MARGIN
        ).astype(np.float32)
        # The start position, drawn from the same distribution as the goal and drawn
        # after it, so adding this did not shift the goal sequence of a given seed.
        # Starting every episode at the twin's HOME instead was a mistake worth
        # recording: the policy then only ever saw approaches from one corner, and fell
        # apart when evaluated from random starts.
        start_position = self.np_random.uniform(
            low=ENVELOPE_LOW + GOAL_MARGIN, high=ENVELOPE_HIGH - GOAL_MARGIN
        ).astype(np.float32)
        # Call the environment reset function, it returns a SimState object.
        # positions= teleports the tip there with every axis at rest, which is how
        # tuning.py places the pipette before each of the 20 measured goals.
        state = self.sim.reset(positions=start_position)
        # now we need to build the observation: the pipette position (state.axis_position[0]),
        # the pipette velocity (state.axis_velocity[0]) and the goal position, as one np.float32 array
        observation = self._observation(state)

        # Reset the number of steps
        self.steps = 0

        info = {} # we don't need to return any additional information

        # Gymnasium requires reset to return the observation and an info dictionary
        return observation, info

    def step(self, action):
        # Execute one control step (10 ms) within the environment
        # convert the action into the motor voltages for x, y and z (depending on the action space you chose)
        # The clip guards against a policy that samples slightly outside [-1, 1];
        # anything beyond the 24 V supply has no effect in the twin anyway.
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        voltage = action * SUPPLY_VOLTAGE

        # Call the environment step function, it applies the voltages for 10 ms and returns a SimState object
        state = self.sim.step(voltage)

        # now we need to build the observation, the same way as in reset
        observation = self._observation(state)

        # The distance left to the goal and how fast the tip is moving.
        position = np.asarray(state.axis_position[0], dtype=np.float32)
        velocity = np.asarray(state.axis_velocity[0], dtype=np.float32)
        distance = float(np.linalg.norm(self.goal_position - position))
        speed = float(np.linalg.norm(velocity))

        # Calculate the reward, this is something that you will need to experiment with to get the best results
        #
        # Dense: the negative distance to the goal, so every step that ends closer to
        # the goal scores higher than one that ends further away, and standing still
        # far from the goal keeps costing. A plain float, not an array, which is what
        # Stable-Baselines3 expects back from step().
        reward = -distance

        # ... plus an amount for every step spent close to the goal and slow, largest at
        # the goal and decaying exponentially with distance. This term went through three
        # shapes, each fixing what the last one taught the policy:
        #
        #   none        `-distance` pays the same whether the tip drifts through 1 mm at
        #               speed or parks there, so nothing rewarded braking at all.
        #   flat        rewarded braking, but paid the same at 4.5 mm as at 0.5 mm, so
        #               the policy parked at the edge of the window and stopped there.
        #   linear      pulled arrivals in to 2.183 mm, but pulls no harder at 2 mm than
        #               at 4 mm, so there was nothing left to close the last millimetre.
        #
        # The exponential puts the steepest part of the bonus in that last millimetre.
        # Moving towards the goal still always scores more than moving away: inside the
        # window the term only grows as the distance falls, and the window can only be
        # entered by closing in. The reward therefore stays dense.
        if distance < CAPTURE_RADIUS and speed < CAPTURE_SPEED:
            reward += DWELL_BONUS * float(np.exp(-distance / DWELL_SCALE))

        # next we need to check if the task has been completed and if the episode should be terminated
        # To do this we need to calculate the distance between the pipette position and the goal position, and the pipette's speed (the length of its velocity vector).
        # If the distance is below a threshold AND the speed is below a threshold, we consider the task complete
        # (the droplet leaves with the pipette's velocity, so the pipette has to stop before it drops).
        # What are reasonable thresholds? Think about the size of the pipette tip and the size of the plants, and what speed counts as stopped.
        if distance < DISTANCE_THRESHOLD and speed < SPEED_THRESHOLD:
            terminated = True
            # we can also give the agent a positive reward for completing the task
            reward += GOAL_BONUS
        else:
            terminated = False

        # count this control step
        self.steps += 1

        # next we need to check if the episode should be truncated: has the number of control steps reached the maximum (self.steps >= self.max_steps)?
        # Counting first, this truncates on exactly the max_steps-th call to step
        if self.steps >= self.max_steps:
            truncated = True
        else:
            truncated = False

        info = {} # we don't need to return any additional information

        return observation, float(reward), terminated, truncated, info

    def render(self):
        # the simulation renders itself when render=True, so there is nothing to do here
        pass

    def close(self):
        self.sim.close()
