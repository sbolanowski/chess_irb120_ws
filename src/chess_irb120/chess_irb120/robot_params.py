"""
Physical, geometric, optical, and kinematic system parameters (`chess_irb120/robot_params.py`).

Centralizes mathematical constants, dimensions, and kinematics of the ABB IRB 120
robot arm, physical 8x8 chessboard geometry, overhead camera optical parameters,
and numerical Inverse Kinematics (DLS) solver hyperparameters for future phases.
"""

import math
from typing import Dict, List, Optional, Tuple  # noqa: F401

import matplotlib.pyplot as plt  # noqa: F401
from matplotlib.patches import Polygon  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: F401
import numpy as np

# =============================================================================
# SECTION 1: MATHEMATICAL CONSTANTS AND SPACE DIMENSIONS
# =============================================================================
IRB120_DOF = 6                  # Degrees of freedom (joints) of the ABB IRB 120 arm
HOMOG_DIM = 4                   # Homogeneous transformation matrix dimension (4x4)
CARTESIAN_DIM = 3               # 3D Cartesian space dimension (X, Y, Z)
SPATIAL_DIM = 6                 # 6D spatial velocity vector dimension (3 linear + 3 angular)
COORD_2D_DIM = 2                # 2D planar coordinate dimension (u, v in image or X, Y on table)
HALF_PI = math.pi / 2.0         # Constant pi/2 (90 degrees in radians) for DH rotations
HALF_DIVISOR = 2.0              # Divisor for midpoints and half-widths
METERS_TO_MM = 1000.0           # Conversion factor from meters to millimeters
ASCII_UPPER_A = ord('A')        # ASCII code for 'A' to label rows A..H
INDEX_OFFSET = 1                # Offset for 1-based indexing (columns 1..8 and corners 1..4)
CELL_CENTER_OFFSET = 0.5        # Half-square offset to locate each cell center

# =============================================================================
# SECTION 2: ABB IRB 120 GEOMETRIC AND KINEMATIC PARAMETERS
# (Official data from ABB Robotics product specification sheet)
# =============================================================================
D1_BASE_TO_SHOULDER_M = 0.290   # d1: Height from robot base to shoulder axis (q2) [meters]
A2_UPPER_ARM_M = 0.270          # a2: Upper arm length between shoulder (q2) and elbow (q3) [meters]
A3_ELBOW_OFFSET_M = 0.070       # a3: Vertical offset at elbow (q3) [meters]
D4_FOREARM_M = 0.302            # d4: Forearm length from elbow to wrist center [meters]
D6_WRIST_TO_FLANGE_M = 0.072    # d6: Distance from wrist center to tool flange [meters]
TCP_STYLUS_LENGTH_M = 0.048     # L_tcp: Length of stylus/gripper mounted on flange [meters]
D6_TOTAL_TCP_M = D6_WRIST_TO_FLANGE_M + TCP_STYLUS_LENGTH_M  # Total distance wrist -> end-effector tip (TCP)
MAX_NOMINAL_REACH_M = 0.580     # Maximum nominal reach radius of ABB IRB 120 from base [meters]

# Official joint limits for the 6 axes (q1..q6) in degrees and radians
IRB120_JOINT_LIMITS_DEG: List[Tuple[float, float]] = [
    (-165.0, 165.0),            # q1: Base rotation
    (-110.0, 110.0),            # q2: Shoulder pitch
    (-110.0, 70.0),             # q3: Elbow pitch
    (-160.0, 160.0),            # q4: Forearm roll
    (-120.0, 120.0),            # q5: Wrist pitch
    (-400.0, 400.0),            # q6: Flange / tool roll
]
IRB120_JOINT_LIMITS_RAD: List[Tuple[float, float]] = [
    (math.radians(low), math.radians(high)) for low, high in IRB120_JOINT_LIMITS_DEG
]

# Initial resting joint configuration (Home Pose) in radians [q1, q2, q3, q4, q5, q6]
HOME_JOINTS_RAD = np.array([0.0, 0.15, 0.20, 0.0, 1.22, 0.0], dtype=np.float64)

# Target TCP rotation matrix pointing vertically downward (-Z of the table)
DOWNWARD_TOOL_ROTATION = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

# =============================================================================
# SECTION 3: CHESSBOARD PHYSICAL DIMENSIONS AND LAYOUT (8x8)
# =============================================================================
BOARD_GRID_DIM = 8              # Number of rows and columns on the board (8x8 = 64 squares)
BOARD_TOTAL_SIZE_M = 0.40       # Outer chessboard size: 0.40 m x 0.40 m (40 cm x 40 cm)
BOARD_HALF_SIZE_M = BOARD_TOTAL_SIZE_M / HALF_DIVISOR          # Half board side: 0.20 m (20 cm)
BOARD_SQUARE_SIZE_M = BOARD_TOTAL_SIZE_M / float(BOARD_GRID_DIM)  # Single square side: 0.05 m (5 cm)
BOARD_HEIGHT_Z_M = 0.01         # Top surface thickness/height of the board: 0.01 m (1 cm)
BOARD_NOMINAL_CENTER_X_M = 0.30  # X distance from robot base (0,0) to board center [meters]
BOARD_NOMINAL_CENTER_Y_M = 0.00  # Lateral Y offset of board center relative to base [meters]
BOARD_YAW_ROTATION_DEG = 2.5    # Slight real board rotation on the table (degrees) to model misalignment
HOVER_CLEARANCE_Z_M = 0.07      # Aerial safety clearance above board before descending [meters]

# =============================================================================
# SECTION 4: OVERHEAD WEBCAM OPTICAL PARAMETERS (AT 1 METER HEIGHT)
# =============================================================================
CAMERA_HEIGHT_Z_M = 1.00        # Overhead webcam Z height above the table plane: 1.00 meter
CAMERA_WIDTH_PX = 1280          # Horizontal webcam resolution in pixels
CAMERA_HEIGHT_PX = 720          # Vertical webcam resolution in pixels
CAMERA_FOVY_DEG = 42.0          # Vertical Field of View of the webcam lens in degrees

# =============================================================================
# SECTION 5: NUMERICAL INVERSE KINEMATICS (DLS) SOLVER HYPERPARAMETERS
# =============================================================================
ORIENTATION_EPS_RAD = 1e-6      # Minimum threshold to avoid division by zero in axis-angle computation
MIN_SINGULAR_VAL_EPS = 1e-9     # Minimum safety threshold for smallest singular value (SVD)
TRACE_OFFSET = 1.0              # Constant 1.0 in rotation cosine formula: (tr(R) - 1) / 2
TRACE_SCALE = 0.5               # Factor 1/2 in rotation cosine formula: (tr(R) - 1) / 2
CLIP_COS_MIN = -1.0             # Lower bound for arccos domain
CLIP_COS_MAX = 1.0              # Upper bound for arccos domain
DEFAULT_IK_MAX_ITERS = 240      # Maximum iterations of the Inverse Kinematics solver
DEFAULT_IK_POS_TOL_M = 1e-6     # 3D position convergence tolerance (1 micrometer)
DEFAULT_IK_ORI_TOL_RAD = 1e-5   # Angular orientation convergence tolerance (radians)
DEFAULT_IK_DAMPING_LAMBDA = 0.02  # Levenberg-Marquardt damping factor lambda (DLS)
MAX_CARTESIAN_STEP_M = 0.025    # Maximum Cartesian step allowed per iteration [meters]
MAX_JOINT_STEP_RAD = 0.12       # Maximum joint increment allowed per iteration [radians]

far_corner_radius_m = math.hypot(
    BOARD_NOMINAL_CENTER_X_M + BOARD_HALF_SIZE_M, BOARD_HALF_SIZE_M
)
FAR_CORNER_RADIUS_M = far_corner_radius_m


def print_params_summary() -> None:
    """Print the geometric reach summary of the board relative to the ABB IRB 120."""
    from chess_irb120.common.console_style import (
        BOLD,
        badge_info,
        badge_ok,
        badge_warn,
        hl_value,
        kv_line,
        separator,
        style,
    )

    within_reach = far_corner_radius_m <= MAX_NOMINAL_REACH_M
    reach_badge = badge_ok('REACH OK') if within_reach else badge_warn('OUT OF REACH')

    print(separator('='))
    print(f"{badge_info('PARAMS')} {style('ABB IRB 120 PHYSICAL AND KINEMATIC PARAMETERS', BOLD)}")
    print(
        kv_line(
            'Board size',
            f"{hl_value(f'{BOARD_TOTAL_SIZE_M * 100:.1f} x {BOARD_TOTAL_SIZE_M * 100:.1f} cm')} "
            f"({BOARD_GRID_DIM}x{BOARD_GRID_DIM} squares of {BOARD_SQUARE_SIZE_M * 100:.1f} cm)",
        )
    )
    print(
        kv_line(
            'Z_board height',
            f"{hl_value(f'{BOARD_HEIGHT_Z_M * 100:.1f} cm')} ({BOARD_HEIGHT_Z_M:.3f} m)",
        )
    )
    print(
        kv_line(
            'Far corner radius',
            f"{hl_value(f'{far_corner_radius_m:.4f} m')} "
            f"(ABB IRB 120 max reach: {hl_value(f'{MAX_NOMINAL_REACH_M:.3f} m')}) {reach_badge}",
        )
    )
    print(separator('='))


if __name__ == '__main__':
    print_params_summary()
