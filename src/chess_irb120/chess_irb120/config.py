"""
Master global configuration file (config.py).

Centralizes all constants, paths, IP addresses, ROS 2 topic names, and
per-node parameters for the ABB IRB 120 robotic chess system.
"""

import os
from pathlib import Path
import socket


# ==============================================================================
# 1. WORKSPACE AND REPOSITORY BASE PATHS
# ==============================================================================
def _resolve_workspace_root(start: Path) -> Path:
    for candidate in start.parents:
        if (candidate / 'src' / 'chess_irb120').is_dir() or (candidate / 'launch_chess.sh').is_file():
            return candidate
    return start.parents[2]


PACKAGE_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = _resolve_workspace_root(PACKAGE_DIR)
REPO_ROOT = WORKSPACE_ROOT.parent
MEDIA_DIR = WORKSPACE_ROOT / 'media'
CHESS_CV_FRAMES_DIR = REPO_ROOT / 'chess_cv' / 'frames'


def _load_env_file(filepath: Path) -> None:
    """Load variables from a .env file if it exists and they are not yet set in os.environ."""
    if not filepath.is_file():
        return
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                k, v = line.split('=', 1)
                k = k.strip()
                v = v.strip()
                if v and v[0] in ("'", '"') and v[0] in v[1:]:
                    quote = v[0]
                    v = v[1:v.index(quote, 1)]
                else:
                    if '#' in v:
                        v = v.split('#', 1)[0].strip()
                if k and k not in os.environ:
                    os.environ[k] = v
    except Exception:
        pass


# Try loading .env from the workspace root or robo_table_calib
_load_env_file(WORKSPACE_ROOT / '.env')
_load_env_file(REPO_ROOT / 'robo_vision_calib' / 'robo_table_calib' / '.env')
_load_env_file(PACKAGE_DIR / '.env')

# ==============================================================================
# 2. DEFAULT EXECUTION MODES
# ==============================================================================
# Piece detection mode: 'aruco' (uses ArUco markers on pieces) or 'pieces' (markerless CV).
DEFAULT_VISION_MODE = 'aruco'
VALID_VISION_MODES = ('aruco', 'pieces')

# Default video source: 'ip' (network camera) or 'mock' (recorded video in MEDIA_DIR).
DEFAULT_CAMERA_MODE = 'mock'
VALID_CAMERA_MODES = ('ip', 'mock')

# Game sides: the human player typically plays White ('white') and the robot plays Black ('black').
PLAYER_COLOR = 'white'  # "white" or "black"
ROBOT_COLOR = 'black'   # "white" or "black"
# Standard starting FEN position when the system boots (updated on camera capture).
INITIAL_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'

# ==============================================================================
# 3. ROS 2 TOPICS AND QUALITY OF SERVICE (QoS)
# ==============================================================================
# ROS 2 message queue depth (how many messages are buffered before dropping).
QOS_DEPTH = 10

# webcam_node -> board_node / table_calib_node / irb120_node (uncropped raw image)
TOPIC_RAW_IMAGE = '/chess/raw_image'                    # sensor_msgs/msg/Image

# board_node -> aruco_node | pieces_node (homography matrix, 8x8 occupancy, and rectified board)
TOPIC_BOARD_METADATA = '/chess/board_metadata'          # std_msgs/msg/String (JSON)
TOPIC_BOARD_HOMOGRAPHY = '/chess/board_homography'      # sensor_msgs/msg/Image
TOPIC_BOARD_VISUALIZATION = '/chess/board_visualization'  # sensor_msgs/msg/Image (visual panel)

# aruco_node | pieces_node -> stockfish_node (FEN + piece and square pixels)
TOPIC_BOARD_STATE = '/chess/board_state'                # std_msgs/msg/String (JSON)
TOPIC_ARUCO_VISUALIZATION = '/chess/aruco_visualization'  # sensor_msgs/msg/Image (ID matrix + digital board)

# stockfish_node -> irb120_node (best UCI move + motion sequence DTO)
TOPIC_BEST_MOVE = '/chess/best_move'                    # std_msgs/msg/String (JSON)

# irb120_node -> stockfish_node & player_node (notification that the arm finished moving)
TOPIC_ROBOT_MOVE_DONE = '/chess/robot_move_done'        # std_msgs/msg/String (JSON)

# player_node -> webcam_node (automatic capture trigger after human turn)
TOPIC_CAPTURE_TRIGGER = '/chess/capture_trigger'        # std_msgs/msg/String (JSON)

# table_calib_node -> irb120_node & general system (current H_cam_to_table homography)
TOPIC_TABLE_CALIBRATION = '/chess/table_calibration'                    # std_msgs/msg/String (JSON)
TOPIC_TABLE_CALIB_VISUALIZATION = '/chess/table_calib_visualization'    # sensor_msgs/msg/Image

# webcam_node -> web_bridge_node (live preview without triggering a game turn)
TOPIC_WEBCAM_PREVIEW = '/chess/webcam_preview'                          # sensor_msgs/msg/Image

# web_bridge_node -> webcam_node / player_node / irb120_node (commands from web dashboard)
TOPIC_WEB_COMMAND = '/chess/web_command'                                # std_msgs/msg/String (JSON)

# ==============================================================================
# 4. WEBCAM NODE CONFIGURATION (webcam_node/)
# ==============================================================================
# [NETWORK] Default IP stream URL (e.g. mobile IP Webcam app). Configurable via .env or '--ip <url>'.
WEBCAM_IP_URL = os.environ.get('WEBCAM_IP_URL', 'http://172.27.184.222:8080/video').strip() or 'http://172.27.184.222:8080/video'
# [LOCAL] Path to test video in 'mock' mode. Overridable via '--video <path>'.
MOCK_VIDEO_PATH = str(MEDIA_DIR / 'mock_chess_2.mp4')
MOCK_VIDEO_FPS = 15.0                                   # Playback rate in mock mode (frames/sec)
MOCK_SECONDS_PER_KEYFRAME = 2.0                         # Duration per move when auto-generating mock_chess.mp4
WEBCAM_CONNECT_TIMEOUT_SEC = 2.5                        # Max seconds to wait when opening HTTP/RTSP stream
WEBCAM_RECONNECT_INTERVAL_SEC = 3.0                     # Pause between retries if IP camera disconnects
# Target resolution requested when opening the camera (actual resolution depends on the stream).
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
IMAGE_ENCODING = 'bgr8'                                 # OpenCV/ROS pixel encoding ('bgr8')

# ==============================================================================
# 5. BOARD NODE CONFIGURATION / HOMOGRAPHY & OCCUPANCY (board_node/)
# ==============================================================================
BOARD_WARP_SIZE = 800                                   # Square output resolution of rectified board (px)
BOARD_SQUARES_PER_SIDE = 8                              # Number of squares per side (chess = 8)
SQUARE_SIZE_PX = BOARD_WARP_SIZE // BOARD_SQUARES_PER_SIDE  # Pixels per square in rectified view (100 px)

# Phase 1: Outer wooden board quad segmentation and 8x8 grid fitting
QUAD_WORKING_SIZE = 640                                 # Downscaled working size to speed up board detection
QUAD_BLUR_KERNEL = 5                                    # Gaussian blur kernel before wood thresholding
QUAD_CLOSING_KERNEL = 9                                 # Morphological closing to fill small board gaps
QUAD_EXPAND_RATIO = 0.06                                # Extra outward margin on the detected quadrilateral
QUAD_MIN_AREA_RATIO = 0.04                              # Minimum area (% of image) required for the board

GRID_MIN_SQUARE_RATIO = 0.09                            # Minimum expected size of 1 square relative to the board
GRID_MAX_SQUARE_RATIO = 0.125                           # Maximum expected size of 1 square relative to the board (1/8)
GRID_REFINEMENT_PASSES = 2                              # Iterative projective grid refinement passes
GRID_BORDER_RATIO = 0.12                                # Outer wood border margin relative to the 8x8 grid

# Phase 2: 8x8 HSV color occupancy detection (assists ArUco or piece recovery)
OCC_BLUR_KERNEL = 5                                     # Blur kernel before evaluating HSV color
OCC_SATURATION_PERCENTILE = 75.0                        # Saturation percentile for detecting achromatic pieces
OCC_SATURATION_RATIO = 0.65                             # Relative saturation threshold against wooden background
OCC_VALUE_RATIO = 0.55                                  # Low brightness threshold (black pieces)
OCC_WHITE_VALUE_RATIO = 0.70                            # High brightness threshold (white pieces)
OCC_OPEN_KERNEL = 5                                     # Morphological opening to remove lighting noise
OCC_CLOSE_KERNEL = 11                                   # Morphological closing to compact each piece silhouette
OCC_CENTRE_RATIO = 0.70                                 # Central fraction of each square evaluated for occupancy
OCC_OCCUPIED_FRACTION = 0.20                            # Minimum fraction of piece pixels to mark square occupied

# Standalone GUI window for board_node (False when using aruco_node's unified 2x2 window).
BOARD_GUI_ENABLED = False
BOARD_WINDOW_TITLE = 'Board Node - Rectified View and 8x8 Occupancy Heatmap'

# ==============================================================================
# 6. ARUCO NODE CONFIGURATION (aruco_node/)
# ==============================================================================
# ArUco dictionary for CHESS PIECES (IDs 0..31 defined in aruco_pieces_config.json).
ARUCO_DICT_NAME = 'DICT_4X4_50'
ARUCO_MAX_DICT_ID = 32                                  # Total number of piece IDs (32 chess pieces)
ARUCO_CANONICAL_SIZE_PX = 180                           # Size in px for 4x4 optical PSF decoding
ARUCO_PSF_DECONV_WEIGHT = 0.60                          # Laplacian deconvolution weight for blurry ArUcos
# Extra margin in squares around the 8x8 grid when rectifying so tall pieces on ranks 1 and 8 are not clipped.
ARUCO_MARGIN_SQUARES = 0.60
ARUCO_ROI_SQUARE_PX = 200                               # Pixels per square in the padded ROI
# [MEASURE] Mean height of marker-topped pieces (mm) used for 3D geometric parallax compensation.
ARUCO_NOMINAL_CYLINDER_HEIGHT_MM = 90.0
# [MEASURE] Physical outer size of the board playing area in mm (e.g. 400 mm full mat / 360 mm 8x8).
ARUCO_BOARD_PHYSICAL_SIZE_MM = 400.0
# Approximate webcam focal factor (f_px / max(width, height)): used to estimate oblique angle / nadir.
ARUCO_CAMERA_FOCAL_FACTOR = 0.78
# Path to JSON mapping each ArUco ID (0..31) to color, piece type, starting square, and height.
ARUCO_PIECES_CONFIG_PATH = PACKAGE_DIR / 'aruco_node' / 'aruco_pieces_config.json'
ARUCO_SAMPLE_IMAGE_PATH = REPO_ROOT / 'aruco_vision_cv' / 'images' / 'robot_chess_aruco_32.png'

# Real-time ArUco detection enabled by default and unified 2x2 GUI window
ARUCO_PIPELINE_ACTIVE = True
ARUCO_GUI_ENABLED = True
ARUCO_WINDOW_TITLE = 'Chess Vision - Rectified View | 8x8 Occupancy | ArUco IDs | Digital Board'

# ==============================================================================
# 7. REAL PIECES VISION NODE CONFIGURATION (pieces_node/)
# ==============================================================================
PIECE_PATCH_SIZE = 64                                   # Silhouette patch size (px) for real piece classification
PIECE_CROP_WINDOW_RATIO = 1.3                           # Crop window centered on each occupied square

# ==============================================================================
# 8. STOCKFISH NODE CONFIGURATION (stockfish_node/)
# ==============================================================================
# Primary and fallback paths to the Stockfish UCI engine executable.
STOCKFISH_BINARY_PATH = '/usr/games/stockfish'
STOCKFISH_FALLBACK_PATHS = (
    '/usr/games/stockfish',
    '/usr/bin/stockfish',
    '/opt/homebrew/bin/stockfish',
    '/usr/local/bin/stockfish',
    str(Path.home() / '.local' / 'bin' / 'stockfish'),
    str(WORKSPACE_ROOT / 'bin' / 'stockfish'),
)
STOCKFISH_SKILL_LEVEL = 10                              # Stockfish difficulty level (0 = weakest, 20 = grandmaster)
STOCKFISH_DEPTH = 12                                    # Maximum search depth in plies
STOCKFISH_THINK_TIME_MS = 500                           # Maximum search time per move in milliseconds

# ==============================================================================
# 9. ABB IRB 120 ROBOT NODE CONFIGURATION (irb120_node/)
# ==============================================================================
# [NETWORK] Real IRC5 / RobotStudio controller IP and port if talking directly without Windows bridge.
IRB120_IP = '192.168.125.1'
IRB120_PORT = 5000
# [REFERENCE] Nominal theoretical board corner origin (fallback when not using TableCalibrator).
BOARD_ORIGIN_XYZ_MM = (300.0, -180.0, 40.0)
# [MEASURE] Physical width of 1 board square in mm (measure 8 squares with a ruler and divide by 8).
SQUARE_SIZE_MM = 45.0
SAFE_TRAVEL_Z_MM = 150.0                                # Generic safe Z height for aerial travel (mm)
PICK_PLACE_Z_MM = 25.0                                  # Generic fallback Z height without piece height (mm)

# [MEASURE / DEFINE] Discard zone ("graveyard") where the robot drops captured pieces:
#   - DISCARD_ZONE_RAW_PX      : camera image pixel (u, v) if converted from vision.
#   - DISCARD_ZONE_RECTIFIED_PX: rectified canvas pixel (visual reference only).
#   - DISCARD_ZONE_XYZ_MM      : fixed (X_B, Y_B, Z_B) coordinate in mm in robot base frame for captured pieces.
#                                Measure it by jogging the suction cup with the FlexPendant to the desired drop point.
DISCARD_ZONE_RAW_PX = (120.0, 120.0)
DISCARD_ZONE_RECTIFIED_PX = (-100.0, -100.0)
DISCARD_ZONE_XYZ_MM = (200.0, -250.0, 40.0)

# [MEASURE WITH CALIPER / RULER] Physical heights in mm from the board surface to the top of each piece.
# Used to compute Z_pick = TABLE_Z_SURFACE_MM + (height_mm / 2) or approach height.
# IMPORTANT: If you change pieces or tune TCP contact on the top cap, adjust these values
# or TABLE_Z_SURFACE_MM / CALIBRATION_TRIM_Z_MM.
PIECE_HEIGHTS_MM = {
    'P': 133.0,  # Pawn [mm]
    'R': 139.0,  # Rook [mm]
    'N': 143.0,  # Knight [mm]
    'B': 147.0,  # Bishop [mm]
    'Q': 148.0,  # Queen [mm]
    'K': 157.0,  # King [mm]
}

PIECE_HEIGHTS_BY_NAME_MM = {
    'pawn': 133.0,
    'rook': 139.0,
    'knight': 143.0,
    'bishop': 147.0,
    'queen': 148.0,
    'king': 157.0,
}


def get_piece_height_mm(piece: str, default: float = 133.0) -> float:
    """Return the height in mm of a piece given its FEN type ('P', 'R', etc.) or name."""
    if not piece:
        return default
    clean = str(piece).strip()
    upper = clean.upper()
    if upper in PIECE_HEIGHTS_MM:
        return PIECE_HEIGHTS_MM[upper]
    lower = clean.lower()
    return PIECE_HEIGHTS_BY_NAME_MM.get(lower, default)


# ==============================================================================
# 9B. 4-ARUCO TABLE CALIBRATION CONFIGURATION IN ROBOT BASE FRAME ({B})
# All values can be overridden via a `.env` file in `chess_irb120_ws/.env`
# without having to rebuild the package.
#
# The camera directly detects table ArUco stickers 60, 61, 62, and 63 and maps
# them to their real Cartesian (X_B, Y_B) mm coordinates probed with the ABB
# IRB 120 FlexPendant, computing the direct homography H_cam_to_robot (without
# needing theoretical table dimensions or estimated scale/angle).
# ==============================================================================

# ArUco dictionary used for the 4 table markers (distinct from DICT_4X4_50 used on pieces).
TABLE_ARUCO_DICT = os.environ.get('ARUCO_DICT', 'DICT_4X4_100')

# IDs of the 4 fiducial markers placed around the robot-reachable play area:
#   - Corner 0 (ID 60): NEAR-LEFT corner
#   - Corner 1 (ID 61): FAR-LEFT corner  (within arm reach)
#   - Corner 2 (ID 62): FAR-RIGHT corner (within arm reach)
#   - Corner 3 (ID 63): NEAR-RIGHT corner
TABLE_ARUCO_ID_CORNER_0 = int(os.environ.get('ARUCO_ID_CORNER_0', 60))
TABLE_ARUCO_ID_CORNER_1 = int(os.environ.get('ARUCO_ID_CORNER_1', 61))
TABLE_ARUCO_ID_CORNER_2 = int(os.environ.get('ARUCO_ID_CORNER_2', 62))
TABLE_ARUCO_ID_CORNER_3 = int(os.environ.get('ARUCO_ID_CORNER_3', 63))

# [MEASURE WITH ABB IRB 120 FLEXPENDANT]
# Jog the active tool tip (suction cup / TCP used in RAPID) to the CENTER of each ArUco
# in Linear mode / Base frame and record its exact coordinates in millimeters:
ARUCO_60_ROBOT_X_MM = float(os.environ.get('ARUCO_60_ROBOT_X_MM', 148.58))
ARUCO_60_ROBOT_Y_MM = float(os.environ.get('ARUCO_60_ROBOT_Y_MM', 326.34))
ARUCO_60_ROBOT_Z_MM = float(os.environ.get('ARUCO_60_ROBOT_Z_MM', 187.78))

ARUCO_61_ROBOT_X_MM = float(os.environ.get('ARUCO_61_ROBOT_X_MM', 540.00))
ARUCO_61_ROBOT_Y_MM = float(os.environ.get('ARUCO_61_ROBOT_Y_MM', 200.00))

ARUCO_62_ROBOT_X_MM = float(os.environ.get('ARUCO_62_ROBOT_X_MM', 540.00))
ARUCO_62_ROBOT_Y_MM = float(os.environ.get('ARUCO_62_ROBOT_Y_MM', -200.00))

ARUCO_63_ROBOT_X_MM = float(os.environ.get('ARUCO_63_ROBOT_X_MM', 138.90))
ARUCO_63_ROBOT_Y_MM = float(os.environ.get('ARUCO_63_ROBOT_Y_MM', -317.36))

# [FINE TUNING / MANUAL COMPENSATION IN MM]
# Global offsets added directly to ALL (X_B, Y_B, Z_B) coordinates sent to the robot.
CALIBRATION_TRIM_X_MM = float(os.environ.get('CALIBRATION_TRIM_X_MM', 0.0))
CALIBRATION_TRIM_Y_MM = float(os.environ.get('CALIBRATION_TRIM_Y_MM', 0.0))
CALIBRATION_TRIM_Z_MM = float(os.environ.get('CALIBRATION_TRIM_Z_MM', 0.0))

# [MEASURE WITH FLEXPENDANT / RULER]
#   - TABLE_Z_SURFACE_MM: Z height of the flat table (or board) surface in robot base frame.
#   - HOVER_CLEARANCE_MM: vertical safety clearance above the piece for aerial travel.
TABLE_Z_SURFACE_MM = float(os.environ.get('TABLE_Z_SURFACE_MM', ARUCO_60_ROBOT_Z_MM))
HOVER_CLEARANCE_MM = float(os.environ.get('HOVER_CLEARANCE_MM', 50.0))

# JSON cache file where table_calib_node saves the latest valid H_cam_to_robot homography.
TABLE_CALIBRATION_CACHE_PATH = WORKSPACE_ROOT / 'table_calibration.json'


def get_table_corner_ids() -> list[int]:
    """Return the list of the 4 calibration ArUco IDs [60, 61, 62, 63]."""
    return [
        TABLE_ARUCO_ID_CORNER_0,
        TABLE_ARUCO_ID_CORNER_1,
        TABLE_ARUCO_ID_CORNER_2,
        TABLE_ARUCO_ID_CORNER_3,
    ]


def get_robot_table_aruco_positions() -> dict[int, tuple[float, float]]:
    """Return the Cartesian (X_B, Y_B) mm coordinates in robot base frame
    measured with the FlexPendant for each of the 4 calibration ArUcos (60..63)."""
    return {
        TABLE_ARUCO_ID_CORNER_0: (ARUCO_60_ROBOT_X_MM, ARUCO_60_ROBOT_Y_MM),
        TABLE_ARUCO_ID_CORNER_1: (ARUCO_61_ROBOT_X_MM, ARUCO_61_ROBOT_Y_MM),
        TABLE_ARUCO_ID_CORNER_2: (ARUCO_62_ROBOT_X_MM, ARUCO_62_ROBOT_Y_MM),
        TABLE_ARUCO_ID_CORNER_3: (ARUCO_63_ROBOT_X_MM, ARUCO_63_ROBOT_Y_MM),
    }


# ==============================================================================
# 10. WINDOWS HOST <-> UBUNTU VM TCP SOCKET BRIDGE (irb120_node)
# ==============================================================================
WINDOWS_BRIDGE_ENABLED = os.environ.get('WINDOWS_BRIDGE_ENABLED', 'true').strip().lower() in ('1', 'true', 'yes', 'on')
WINDOWS_BRIDGE_HOST = os.environ.get('WINDOWS_BRIDGE_HOST', 'auto').strip() or 'auto'  # 'auto' detects Windows IP
WINDOWS_BRIDGE_PORT = int(os.environ.get('WINDOWS_BRIDGE_PORT', 5005))
WINDOWS_BRIDGE_CONNECT_TIMEOUT_SEC = 1.0         # Fast connection timeout (avoids hangs if offline)
WINDOWS_BRIDGE_EXEC_TIMEOUT_SEC = 120.0          # Maximum timeout waiting for 'DONE' from Windows


def resolve_windows_host_ip(default: str = '127.0.0.1') -> str:
    """
    Resolve the Windows host IP address from inside the Ubuntu virtual machine.
    Priority:
    1. WINDOWS_BRIDGE_HOST constant in config.py (loaded from .env or overridden, if != 'auto').
    2. WINDOWS_BRIDGE_HOST environment variable (if defined and != 'auto').
    3. Linux default gateway (/proc/net/route).
    4. Fallback to default ('127.0.0.1').
    """
    cfg_ip = str(globals().get('WINDOWS_BRIDGE_HOST', 'auto')).strip()
    if cfg_ip and cfg_ip.lower() != 'auto':
        return cfg_ip

    env_ip = os.environ.get('WINDOWS_BRIDGE_HOST', '').strip()
    if env_ip and env_ip.lower() != 'auto':
        return env_ip

    try:
        with open('/proc/net/route', 'r') as f:
            for line in f.readlines()[1:]:
                fields = line.strip().split()
                if len(fields) >= 3 and fields[1] == '00000000':
                    gw_hex = fields[2]
                    gw_ip = socket.inet_ntoa(bytes.fromhex(gw_hex)[::-1])
                    if gw_ip and gw_ip != '0.0.0.0':
                        return gw_ip
    except Exception:
        pass

    return default


# ==============================================================================
# 11. WEB DASHBOARD HTTP BRIDGE (web_bridge_node <-> Next.js front/)
# ==============================================================================
WEB_BRIDGE_HOST = os.environ.get('WEB_BRIDGE_HOST', '0.0.0.0').strip() or '0.0.0.0'
WEB_BRIDGE_PORT = int(os.environ.get('WEB_BRIDGE_PORT', 8090))
FRONTEND_PORT = int(os.environ.get('FRONTEND_PORT', 3000))
