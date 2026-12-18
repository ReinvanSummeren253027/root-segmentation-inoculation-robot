"""Root-tip pixels to robot coordinates: the one place the camera meets the robot.

NumPy only, so it can be imported without the segmentation half. See README.md,
"Coordinate transformation", for the derivation and the error this step contributes.
"""

import numpy as np

PLATE_POSITION_ROBOT = np.array([0.1077, 0.062])  # top-left corner of the plate [m]
PLATE_SIZE_MM = 150

#: Drop height [m], 3 mm above the floor of the measured work envelope.
DROP_HEIGHT = 0.142


def pixel_to_robot(u, v, crop_box, z=DROP_HEIGHT):
    """Root tip at column u, row v of the photo -> pipette goal (x, y, z) in metres,
    relative to the robot base. `crop_box` is the detected plate crop (u0, v0, W, H)."""
    u0, v0, W, H = crop_box

    # mm per pixel, separately per axis: the dish is square but not measured square.
    u_mm = (u - u0 + 0.5) * PLATE_SIZE_MM / W
    v_mm = (v - v0 + 0.5) * PLATE_SIZE_MM / H

    # Photo rows run along robot +x, photo columns along robot +y.
    offset_robot = np.array([v_mm, u_mm]) / 1000

    return np.append(PLATE_POSITION_ROBOT + offset_robot, z)
