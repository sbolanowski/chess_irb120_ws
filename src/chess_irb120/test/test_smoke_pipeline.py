"""Unit and integration tests for chess_irb120."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading

import cv2
import numpy as np
import pytest

from chess_irb120 import config
from chess_irb120.board_node.board_detector import BoardDetector
from chess_irb120.board_node.occupancy_detector import OccupancyDetector
from chess_irb120.board_node.visualizer import render_board_dashboard
from chess_irb120.webcam_node.camera_sources import IpWebcamSource, MockVideoSource


def test_board_fixed_calibration_prevents_deformation() -> None:
    """Verify that calibrating once on the initial frame keeps the homography straight."""
    sample_0 = config.CHESS_CV_FRAMES_DIR / '20261027_184253_00-00-00.png'
    sample_29 = config.CHESS_CV_FRAMES_DIR / '20261027_184253_00-00-29.png'
    assert sample_0.is_file() and sample_29.is_file()

    img_0 = cv2.imread(str(sample_0))
    img_29 = cv2.imread(str(sample_29))
    assert img_0 is not None and img_29 is not None

    detector = BoardDetector()
    occ_detector = OccupancyDetector(square_px=config.SQUARE_SIZE_PX)

    # Single calibration on the initial frame: verify it stays centered and unwarped
    geom_fixed = detector.detect(img_0)
    assert geom_fixed is not None
    tl, tr, br, bl = geom_fixed.outline()
    assert abs(float(tr[1] - tl[1])) < 12.0
    assert abs(float(br[1] - bl[1])) < 12.0

    for img in (img_0, img_29):
        rect = geom_fixed.rectify(img, square_px=config.SQUARE_SIZE_PX)
        assert rect.shape == (800, 800, 3)
        occ = occ_detector.detect(rect)
        assert occ.count == 32
        assert occ.white_count == 16
        assert occ.black_count == 16

    dash = render_board_dashboard(rect, occ, frame_id='frame_0002')
    assert dash.ndim == 3 and dash.shape[2] == 3


def test_webcam_sources_mock_and_ip() -> None:
    mock_src = MockVideoSource(
        video_path=Path(config.MOCK_VIDEO_PATH),
        target_fps=30.0,
        fallback_frames_dir=config.CHESS_CV_FRAMES_DIR,
    )
    try:
        assert mock_src.start() is True
        assert mock_src.is_connected is True
        # Before the first capture it must remain on initial frame #1
        assert mock_src._frame_index == 1
        frame, info = mock_src.capture_frame()
        assert frame is not None
        assert info['frame_index'] == 1
        assert info['width'] == frame.shape[1] and info['height'] == frame.shape[0]
        assert info['width'] >= 640 and info['height'] >= 480
    finally:
        mock_src.stop()

    ok_jpg, encoded = cv2.imencode('.jpg', np.zeros((240, 320, 3), dtype=np.uint8))
    assert ok_jpg
    jpeg_bytes = encoded.tobytes()

    class _SnapshotHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(jpeg_bytes)))
            self.end_headers()
            self.wfile.write(jpeg_bytes)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = HTTPServer(('127.0.0.1', 0), _SnapshotHandler)
    port = server.server_port
    threading.Thread(target=server.serve_forever, daemon=True).start()

    ip_src = IpWebcamSource(ip_url=f'http://127.0.0.1:{port}/shot.jpg', connect_timeout=1.0)
    try:
        assert ip_src.start() is True
        assert ip_src.is_connected is True
        snap, snap_info = ip_src.capture_frame()
        assert snap is not None
        assert snap_info['width'] == 320 and snap_info['height'] == 240
    finally:
        ip_src.stop()
        server.shutdown()


def test_ros2_end_to_end_turn_cycle(monkeypatch) -> None:
    """Verify the full ROS 2 workflow with pass-through nodes and irb120/player using SPACE."""
    rclpy = pytest.importorskip('rclpy')
    monkeypatch.setenv('ROS_DOMAIN_ID', '97')
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from std_msgs.msg import String

    from chess_irb120.aruco_node.node import ArucoNode
    from chess_irb120.board_node.node import BoardNode
    from chess_irb120.irb120_node.node import Irb120Node
    from chess_irb120.player_node.node import PlayerNode
    from chess_irb120.stockfish_node.node import StockfishNode
    from chess_irb120.webcam_node.node import WebcamNode

    rclpy.init()
    nodes = []
    try:
        webcam = WebcamNode()
        board = BoardNode()
        board._window.close()
        board._window.enabled = False
        board.set_parameters([Parameter('enable_gui', Parameter.Type.BOOL, False)])
        aruco = ArucoNode()
        stockfish = StockfishNode()
        irb120 = Irb120Node()
        player = PlayerNode()

        nodes = [webcam, board, aruco, stockfish, irb120, player]
        executor = SingleThreadedExecutor()
        for n in nodes:
            executor.add_node(n)

        received_meta = []
        meta_sub = webcam.create_subscription(
            String,
            config.TOPIC_BOARD_METADATA,
            lambda msg: received_meta.append(json.loads(msg.data)),
            10,
        )
        _ = meta_sub

        # 1) Initial SPACE in webcam_node -> calibrates board_node -> reaches irb120_node
        webcam._space_event.set()
        for _ in range(40):
            executor.spin_once(timeout_sec=0.05)
            if irb120._pending_step is not None:
                break

        assert board.is_calibrated is True
        corners_turn_1 = received_meta[0]['detected_corners_px']
        assert received_meta[0]['pieces_count'] == 32
        assert irb120._pending_step is not None

        # 2) SPACE in irb120_node -> transitions to player_node
        irb120._space_event.set()
        for _ in range(25):
            executor.spin_once(timeout_sec=0.05)
            if player._is_player_turn:
                break

        assert player._is_player_turn is True

        # 3) SPACE in player_node -> automatic capture #2 and identical undeformed geometry
        player._space_event.set()
        for _ in range(40):
            executor.spin_once(timeout_sec=0.05)
            if webcam._frame_count >= 2 and irb120._pending_step is not None:
                break

        assert webcam._frame_count == 2
        assert len(received_meta) == 2
        assert received_meta[1]['detected_corners_px'] == corners_turn_1
    finally:
        for n in nodes:
            n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_web_bridge_node_dashboard_actions_and_state(monkeypatch) -> None:
    """Verify the web_bridge_node HTTP API for the Next.js Dashboard:
    initial state, start game (/api/action/start), release robot (/api/action/robot-done),
    confirm human move (/api/action/human-done), and JPEG endpoints."""
    import urllib.request

    rclpy = pytest.importorskip('rclpy')
    monkeypatch.setenv('ROS_DOMAIN_ID', '98')
    monkeypatch.setattr(config, 'WEB_BRIDGE_PORT', 0)
    monkeypatch.setattr(config, 'WINDOWS_BRIDGE_ENABLED', False)

    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String

    from chess_irb120.irb120_node.node import Irb120Node
    from chess_irb120.player_node.node import PlayerNode
    from chess_irb120.web_bridge_node.node import WebBridgeNode
    from chess_irb120.webcam_node.node import WebcamNode

    rclpy.init()
    nodes = []
    try:
        bridge = WebBridgeNode()
        webcam = WebcamNode()
        irb120 = Irb120Node()
        player = PlayerNode()
        nodes = [bridge, webcam, irb120, player]

        executor = SingleThreadedExecutor()
        for n in nodes:
            executor.add_node(n)

        port = bridge._http_server.server_port
        base_url = f'http://127.0.0.1:{port}'

        # 1) Query initial /api/state
        with urllib.request.urlopen(f'{base_url}/api/state', timeout=2.0) as resp:
            state0 = json.loads(resp.read().decode('utf-8'))
        assert state0['game_status']['game_phase'] == 'WAITING_START'
        assert state0['env_config']['webcam_ip_url'] == config.WEBCAM_IP_URL

        # 2) Verify JPEG frames are available
        with urllib.request.urlopen(f'{base_url}/api/frame/vision', timeout=2.0) as resp:
            vis_bytes = resp.read()
        assert vis_bytes[:2] == b'\xff\xd8'

        # 3) "Start Game" button -> POST /api/action/start -> triggers capture in webcam_node
        req_start = urllib.request.Request(f'{base_url}/api/action/start', method='POST', data=b'{}')
        with urllib.request.urlopen(req_start, timeout=2.0) as resp:
            res_start = json.loads(resp.read().decode('utf-8'))
        assert res_start['ok'] is True

        for _ in range(25):
            executor.spin_once(timeout_sec=0.05)
            if webcam._frame_count >= 1:
                break
        assert webcam._frame_count == 1

        # 4) Simulate move arriving from Stockfish (/chess/best_move) -> ROBOT_MOVING state
        move_msg = String()
        move_msg.data = json.dumps({
            'step': 1,
            'uci_move': 'e7e5',
            'from_square': 'e7',
            'to_square': 'e5',
            'piece_name': 'Black Pawn',
            'piece_type': 'P',
            'piece_color': 'black',
            'piece_height_mm': 133.0,
            'aruco_id': 20,
            'is_capture': False,
            'num_motions': 1,
            'motions': [{
                'motion_index': 1,
                'motion_type': 'move',
                'action_description': 'Move Black Pawn from e7 to e5',
                'piece_name': 'Black Pawn',
                'piece_type': 'P',
                'piece_color': 'black',
                'piece_height_mm': 133.0,
                'aruco_id': 20,
                'from_square': 'e7',
                'to_square': 'e5',
            }],
        })
        irb120._on_best_move(move_msg)
        bridge._on_best_move(move_msg)

        with urllib.request.urlopen(f'{base_url}/api/state', timeout=2.0) as resp:
            state_robot = json.loads(resp.read().decode('utf-8'))
        assert state_robot['game_status']['game_phase'] == 'ROBOT_MOVING'
        assert state_robot['game_status']['robot_pending'] is True
        assert state_robot['stockfish']['current_move']['uci_move'] == 'e7e5'

        # 5) "Release Robot" button -> POST /api/action/robot-done -> releases irb120_node and transitions to HUMAN_TURN
        req_rob = urllib.request.Request(f'{base_url}/api/action/robot-done', method='POST', data=b'{}')
        with urllib.request.urlopen(req_rob, timeout=2.0) as resp:
            res_rob = json.loads(resp.read().decode('utf-8'))
        assert res_rob['ok'] is True

        for _ in range(30):
            executor.spin_once(timeout_sec=0.05)
            if player._is_player_turn and bridge._game_phase == 'HUMAN_TURN':
                break
        assert player._is_player_turn is True
        assert bridge._game_phase == 'HUMAN_TURN'
        assert bridge._robot_pending is False

        # 6) "Human Move Done" button -> POST /api/action/human-done -> captures frame #2
        req_hum = urllib.request.Request(f'{base_url}/api/action/human-done', method='POST', data=b'{}')
        with urllib.request.urlopen(req_hum, timeout=2.0) as resp:
            res_hum = json.loads(resp.read().decode('utf-8'))
        assert res_hum['ok'] is True

        for _ in range(30):
            executor.spin_once(timeout_sec=0.05)
            if webcam._frame_count >= 2:
                break
        assert webcam._frame_count == 2
    finally:
        for n in nodes:
            n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
