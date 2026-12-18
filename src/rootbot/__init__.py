"""Driving the pipette of an Opentrons OT-2 digital twin to a root tip and inoculating it.

    pid_controller.py    a hand-tuned PID controller, NumPy only
    rl_controller.py     a policy trained with reinforcement learning, same interface
    ot2_gym_wrapper.py   the Gymnasium environment that policy was trained in
    coordinates.py       root-tip pixels -> robot coordinates
    control.py           the control loop: arrive, stop, drop, hold
    integration.py       the vision pipeline and the controllers, joined up

Both controllers expose `reset()` and `act(state, goal)` and nothing else, so `control.py`
drives either one without knowing which it has. Swapping them is a one-argument change.

The simulation itself (`ot2_twin`) is a separate package and is not bundled here; see
README.md, "Running the robot half".
"""
