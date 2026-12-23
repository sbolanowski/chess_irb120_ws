"""
Node 7: web_bridge_node (chess_irb120/web_bridge_node/node.py)

HTTP/REST and MJPEG bridge between the ROS 2 Jazzy ecosystem and the Next.js
Web Dashboard running in Docker (`chess_irb120_ws/front`).

Features:
1. Subscribes in real time to:
   - `/chess/webcam_preview` and `/chess/raw_image` (live IP camera / mock view).
   - `/chess/aruco_visualization` and `/chess/board_visualization` (2x2 panel: Rectified View,
     8x8 Occupancy Heatmap, 8x8 ArUco ID Matrix, and Digital Board + FEN).
   - `/chess/board_homography` and `/chess/board_metadata` (800x800 rectified view and occupancy).
   - `/chess/board_state` (FEN, 8x8 piece grid, 8x8 ArUco ID matrix, and squares).
   - `/chess/best_move` (Stockfish state, optimal move, and 1- or 2-step `motions` sequence).
   - `/chess/robot_move_done` (release of `irb120_node` and turn handoff to the human).
   - `/chess/table_calibration` (direct homography from the 4 ArUcos 60..63 to the IRB 120 base frame).
2. Serves a multi-threaded HTTP API on `0.0.0.0:8090` (`config.WEB_BRIDGE_PORT`) with CORS:
   - `GET  /api/state`            : Global game state, Stockfish, turn, `.env`, and vision status.
   - `GET  /api/frame/webcam`     : Latest webcam JPEG frame (supports `?overlay=true`).
   - `GET  /api/stream/webcam`    : Live MJPEG stream from the webcam.
   - `GET  /api/frame/vision`     : Latest 2x2 vision panel JPEG (Rectified + Occupancy + ArUco + Digital).
   - `GET  /api/stream/vision`    : Live MJPEG stream of the 2x2 vision panel.
   - `GET  /api/frame/rectified`  : Latest 800x800 rectified board JPEG.
   - `POST /api/action/start`     : Equivalent to pressing [SPACE] in `webcam_node` (start game).
   - `POST /api/action/human-done`: Equivalent to pressing [SPACE] in `player_node` (switch turn).
   - `POST /api/action/robot-done`: Equivalent to pressing [SPACE] in `irb120_node` (release robot).
   - `POST /api/action/kill`      : Runs `./launch_chess.sh --kill-nodes` (`--kill` reset).
   - `POST /api/action/relaunch`  : Relaunches ROS 2 nodes after a reset.
"""

from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from chess_irb120 import config
from chess_irb120.aruco_node.visualization import render_waiting_aruco_dashboard
from chess_irb120.board_node.occupancy_detector import OccupancyDetector
from chess_irb120.board_node.visualizer import draw_occupancy_overlay
from chess_irb120.common.console_style import (
    badge_action,
    badge_info,
    badge_ok,
    badge_warn,
    hl_topic,
    hl_value,
    node_tag,
)
from chess_irb120.common.table_calibrator import TableCalibrator


def _encode_jpeg(bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return b''
    return buf.tobytes()


def _make_webcam_placeholder(ip_url: str, subtitle: str = 'Waiting for webcam_node stream...') -> np.ndarray:
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    img[:] = (22, 25, 34)
    cv2.rectangle(img, (20, 20), (940, 520), (48, 56, 74), 2)
    cv2.putText(
        img,
        'LIVE IP WEBCAM VIEW - ABB IRB 120',
        (215, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f'IP (.env): {ip_url}',
        (260, 270),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (180, 230, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        subtitle,
        (245, 320),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (160, 170, 190),
        1,
        cv2.LINE_AA,
    )
    return img


def _make_rectified_placeholder() -> np.ndarray:
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    img[:] = (22, 25, 34)
    cv2.rectangle(img, (18, 18), (622, 622), (48, 56, 74), 2)
    cv2.putText(
        img,
        'RECTIFIED VIEW + PIECE PRESENCE',
        (100, 290),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        'Click "Start Game" in the Control Panel',
        (120, 340),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (160, 170, 190),
        1,
        cv2.LINE_AA,
    )
    return img


class WebBridgeNode(Node):
    """ROS 2 <-> HTTP/MJPEG bridge node for the Next.js Dashboard."""

    def __init__(self) -> None:
        super().__init__('web_bridge_node')

        self.declare_parameter('port', config.WEB_BRIDGE_PORT)
        self.declare_parameter('camera_mode', config.DEFAULT_CAMERA_MODE)
        self.declare_parameter('vision_mode', config.DEFAULT_VISION_MODE)
        self.declare_parameter('ip_url', config.WEBCAM_IP_URL)

        self._port = int(self.get_parameter('port').value)
        self._camera_mode = str(self.get_parameter('camera_mode').value)
        self._vision_mode = str(self.get_parameter('vision_mode').value)
        self._ip_url = str(self.get_parameter('ip_url').value)

        self._bridge = CvBridge()
        self._calibrator = TableCalibrator()
        self._occ_detector = OccupancyDetector(square_px=config.SQUARE_SIZE_PX)
        self._lock = threading.Lock()

        # In-memory images (BGR and encoded JPEG)
        self._webcam_bgr: np.ndarray = _make_webcam_placeholder(self._ip_url)
        self._webcam_jpeg: bytes = _encode_jpeg(self._webcam_bgr)
        self._webcam_overlay_jpeg: bytes = self._webcam_jpeg
        self._webcam_seq: int = 0
        self._has_webcam_frame: bool = False

        waiting_vis = render_waiting_aruco_dashboard()
        self._vision_jpeg: bytes = _encode_jpeg(waiting_vis)
        self._vision_seq: int = 0
        self._has_vision_frame: bool = False

        self._rectified_jpeg: bytes = _encode_jpeg(_make_rectified_placeholder())
        self._rectified_seq: int = 0
        self._has_rectified_frame: bool = False

        # Game and node state
        self._game_phase: str = 'WAITING_START'
        self._game_started: bool = False
        self._robot_pending: bool = False
        self._human_turn_ready: bool = False
        self._turn_side: str = 'none'
        self._turn_count: int = 0
        self._frame_count: int = 0
        self._last_update_ts: str = datetime.now().isoformat(timespec='seconds')
        self._last_event_message: str = (
            'System ready. Click "Start Game" to capture the initial webcam frame.'
        )

        self._board_metadata: Optional[Dict[str, Any]] = None
        self._board_state: Optional[Dict[str, Any]] = None
        self._stockfish_move: Optional[Dict[str, Any]] = None
        self._robot_done: Optional[Dict[str, Any]] = None
        self._move_history: List[Dict[str, Any]] = []

        # Command publishers to ROS 2 nodes
        self._web_cmd_pub = self.create_publisher(
            String,
            config.TOPIC_WEB_COMMAND,
            config.QOS_DEPTH,
        )
        self._trigger_pub = self.create_publisher(
            String,
            config.TOPIC_CAPTURE_TRIGGER,
            config.QOS_DEPTH,
        )

        # Subscribers to all pipeline topics
        self._preview_sub = self.create_subscription(
            Image,
            config.TOPIC_WEBCAM_PREVIEW,
            self._on_webcam_preview,
            2,
        )
        self._raw_sub = self.create_subscription(
            Image,
            config.TOPIC_RAW_IMAGE,
            self._on_raw_image,
            config.QOS_DEPTH,
        )
        self._aruco_vis_sub = self.create_subscription(
            Image,
            config.TOPIC_ARUCO_VISUALIZATION,
            self._on_vision_visualization,
            config.QOS_DEPTH,
        )
        self._board_vis_sub = self.create_subscription(
            Image,
            config.TOPIC_BOARD_VISUALIZATION,
            self._on_board_visualization,
            config.QOS_DEPTH,
        )
        self._homography_sub = self.create_subscription(
            Image,
            config.TOPIC_BOARD_HOMOGRAPHY,
            self._on_board_homography,
            config.QOS_DEPTH,
        )
        self._meta_sub = self.create_subscription(
            String,
            config.TOPIC_BOARD_METADATA,
            self._on_board_metadata,
            config.QOS_DEPTH,
        )
        self._state_sub = self.create_subscription(
            String,
            config.TOPIC_BOARD_STATE,
            self._on_board_state,
            config.QOS_DEPTH,
        )
        self._best_move_sub = self.create_subscription(
            String,
            config.TOPIC_BEST_MOVE,
            self._on_best_move,
            config.QOS_DEPTH,
        )
        self._robot_done_sub = self.create_subscription(
            String,
            config.TOPIC_ROBOT_MOVE_DONE,
            self._on_robot_move_done,
            config.QOS_DEPTH,
        )
        self._calib_sub = self.create_subscription(
            String,
            config.TOPIC_TABLE_CALIBRATION,
            self._on_table_calibration,
            config.QOS_DEPTH,
        )

        # Start HTTP server in a daemon thread
        self._http_server = self._start_http_server()

        self.get_logger().info(
            f"{badge_info('READY')} {node_tag('web_bridge_node')} HTTP/MJPEG API active at "
            f"{hl_value(f'http://localhost:{self._port}')} | "
            f"IP Webcam (.env): {hl_value(self._ip_url)}"
        )

    def _touch(self, message: Optional[str] = None) -> None:
        self._last_update_ts = datetime.now().isoformat(timespec='seconds')
        if message:
            self._last_event_message = message

    def _update_webcam_frame(self, bgr: np.ndarray) -> None:
        jpeg = _encode_jpeg(bgr, quality=82)
        if not jpeg:
            return
        try:
            overlay_bgr = self._calibrator.draw_calibration_overlay(bgr)
            overlay_jpeg = _encode_jpeg(overlay_bgr, quality=82) or jpeg
        except Exception:
            overlay_jpeg = jpeg

        with self._lock:
            self._webcam_bgr = bgr
            self._webcam_jpeg = jpeg
            self._webcam_overlay_jpeg = overlay_jpeg
            self._webcam_seq += 1
            self._has_webcam_frame = True

    def _on_webcam_preview(self, msg: Image) -> None:
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding=config.IMAGE_ENCODING)
            self._update_webcam_frame(bgr)
        except Exception:
            pass

    def _on_raw_image(self, msg: Image) -> None:
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding=config.IMAGE_ENCODING)
            try:
                self._calibrator.calibrate_from_frame(bgr)
            except Exception:
                pass
            self._update_webcam_frame(bgr)
            with self._lock:
                self._frame_count += 1
                self._game_started = True
                if self._game_phase in ('WAITING_START', 'HUMAN_TURN', 'STOPPED'):
                    self._game_phase = 'ROBOT_THINKING'
                    self._turn_side = 'black'
                    self._human_turn_ready = False
                self._touch(
                    f'Frame #{self._frame_count} captured ({msg.header.frame_id}). '
                    'Processing vision and calculating Stockfish move...'
                )
        except Exception:
            pass

    def _on_vision_visualization(self, msg: Image) -> None:
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding=config.IMAGE_ENCODING)
            jpeg = _encode_jpeg(bgr, quality=88)
            if jpeg:
                with self._lock:
                    self._vision_jpeg = jpeg
                    self._vision_seq += 1
                    self._has_vision_frame = True
        except Exception:
            pass

    def _on_board_visualization(self, msg: Image) -> None:
        # If in 'pieces' mode or no aruco_node visualization is available yet, use board_visualization
        with self._lock:
            already_has_aruco_vis = self._has_vision_frame and self._vision_mode == 'aruco'
        if already_has_aruco_vis:
            return
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding=config.IMAGE_ENCODING)
            jpeg = _encode_jpeg(bgr, quality=88)
            if jpeg:
                with self._lock:
                    self._vision_jpeg = jpeg
                    self._vision_seq += 1
                    self._has_vision_frame = True
        except Exception:
            pass

    def _on_board_homography(self, msg: Image) -> None:
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding=config.IMAGE_ENCODING)
            try:
                occ_res = self._occ_detector.detect(bgr)
                annotated_bgr = draw_occupancy_overlay(bgr, occ_res, square_px=config.SQUARE_SIZE_PX)
            except Exception:
                annotated_bgr = bgr
            jpeg = _encode_jpeg(annotated_bgr, quality=88)
            if jpeg:
                with self._lock:
                    self._rectified_jpeg = jpeg
                    self._rectified_seq += 1
                    self._has_rectified_frame = True
        except Exception:
            pass

    def _on_board_metadata(self, msg: String) -> None:
        try:
            data = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            return
        with self._lock:
            self._board_metadata = data
            self._touch()

    def _on_board_state(self, msg: String) -> None:
        try:
            data = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            return
        with self._lock:
            self._board_state = data
            self._game_started = True
            det_count = data.get('detected_count')
            fen = data.get('fen', '')
            if det_count is not None:
                self._touch(f'Board analyzed: {det_count} pieces detected. Querying Stockfish...')
            elif fen:
                self._touch('FEN state received. Querying Stockfish engine...')

    def _enrich_motions_xyz(self, data: Dict[str, Any]) -> Dict[str, Any]:
        motions = data.get('motions')
        if not isinstance(motions, list):
            return data
        for m in motions:
            p_type = m.get('piece_type', '')
            p_name = m.get('piece_name', '')
            p_h_raw = m.get('piece_height_mm')
            p_h = float(p_h_raw if p_h_raw is not None else config.get_piece_height_mm(p_type or p_name))
            m['piece_height_mm'] = round(p_h, 2)

            if m.get('from_robot_xyz_mm') is None and m.get('from_raw_px') is not None and self._calibrator.is_calibrated:
                try:
                    u, v = float(m['from_raw_px'][0]), float(m['from_raw_px'][1])
                    m['from_robot_xyz_mm'] = list(self._calibrator.pixel_to_robot_mm(u, v, piece_height_mm=p_h))
                except Exception:
                    pass

            if m.get('to_robot_xyz_mm') is None:
                if m.get('to_square') == 'discard':
                    m['to_robot_xyz_mm'] = list(config.DISCARD_ZONE_XYZ_MM)
                elif m.get('to_raw_px') is not None and self._calibrator.is_calibrated:
                    try:
                        u, v = float(m['to_raw_px'][0]), float(m['to_raw_px'][1])
                        m['to_robot_xyz_mm'] = list(self._calibrator.pixel_to_robot_mm(u, v))
                    except Exception:
                        pass

        if motions:
            move_motions = [m for m in motions if m.get('motion_type', 'move') != 'eliminate']
            main_m = move_motions[-1] if move_motions else motions[-1]
            data['from_robot_xyz_mm'] = main_m.get('from_robot_xyz_mm')
            data['to_robot_xyz_mm'] = main_m.get('to_robot_xyz_mm')
            data['piece_height_mm'] = main_m.get('piece_height_mm')
            elim_motions = [m for m in motions if m.get('motion_type') == 'eliminate']
            if elim_motions:
                data['captured_piece_height_mm'] = elim_motions[0].get('piece_height_mm')
        return data

    def _on_best_move(self, msg: String) -> None:
        try:
            data = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            return

        if 'uci_move' in data:
            data = self._enrich_motions_xyz(data)

        with self._lock:
            self._game_started = True
            self._game_phase = 'ROBOT_MOVING'
            self._turn_side = 'black'
            self._robot_pending = True
            self._human_turn_ready = False

            if 'uci_move' in data:
                self._stockfish_move = data
                uci = data.get('uci_move', '')
                p_name = data.get('piece_name', 'Piece')
                p_h = data.get('piece_height_mm')
                is_cap = bool(data.get('is_capture'))
                cap_txt = f" (CAPTURES {data.get('captured_piece_name', '')})" if is_cap else ''
                h_txt = f" [h={float(p_h):.1f} mm]" if p_h is not None else ''

                history_entry = {
                    'step': data.get('step', len(self._move_history) + 1),
                    'timestamp': datetime.now().strftime('%H:%M:%S'),
                    'uci_move': uci,
                    'from_square': data.get('from_square'),
                    'to_square': data.get('to_square'),
                    'piece_name': p_name,
                    'piece_type': data.get('piece_type'),
                    'piece_color': data.get('piece_color'),
                    'piece_height_mm': p_h,
                    'aruco_id': data.get('aruco_id'),
                    'is_capture': is_cap,
                    'captured_piece_name': data.get('captured_piece_name'),
                    'captured_piece_height_mm': data.get('captured_piece_height_mm'),
                    'num_motions': data.get('num_motions', 1),
                    'motions': data.get('motions', []),
                    'from_robot_xyz_mm': data.get('from_robot_xyz_mm'),
                    'to_robot_xyz_mm': data.get('to_robot_xyz_mm'),
                    'fen_before': data.get('fen_before'),
                    'fen_after': data.get('fen_after'),
                    'robot_confirmed': False,
                }
                self._move_history.append(history_entry)
                self._touch(
                    f'Stockfish ordered {uci}: {p_name}{h_txt}{cap_txt}. '
                    'Waiting for the robot to execute the move in irb120_node to hand the turn to the human.'
                )
            else:
                self._touch(
                    'Robot turn in irb120_node awaiting confirmation to hand the turn to the human player.'
                )

    def _on_robot_move_done(self, msg: String) -> None:
        try:
            data = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            data = {}

        with self._lock:
            self._robot_done = data
            self._game_started = True
            self._game_phase = 'HUMAN_TURN'
            self._turn_side = 'white'
            self._robot_pending = False
            self._human_turn_ready = True
            self._turn_count = int(data.get('turn_index') or (self._turn_count + 1))
            if self._move_history:
                self._move_history[-1]['robot_confirmed'] = True
                self._move_history[-1]['confirm_source'] = data.get('source', 'confirmed')
            uci = data.get('uci_move') or (self._stockfish_move or {}).get('uci_move') or ''
            self._touch(
                f'ABB IRB 120 robot completed its move ({uci}). '
                'irb120_node released: it is now the HUMAN PLAYER TURN (White).'
            )

    def _on_table_calibration(self, msg: String) -> None:
        try:
            data = json.loads(msg.data) if msg.data else {}
            if data.get('is_calibrated') and data.get('h_cam_to_robot'):
                self._calibrator.from_dict(data)
        except Exception:
            pass

    # ==========================================================================
    # ACTIONS TRIGGERED FROM THE WEB DASHBOARD
    # ==========================================================================
    def action_start_game(self) -> Dict[str, Any]:
        """Triggers the initial game capture (equivalent to pressing [SPACE] in webcam_node)."""
        cmd_msg = String()
        cmd_msg.data = json.dumps({
            'command': 'start_game',
            'source': 'web_dashboard',
            'timestamp': time.time(),
        })
        self._web_cmd_pub.publish(cmd_msg)

        with self._lock:
            self._game_started = True
            self._game_phase = 'ROBOT_THINKING'
            self._turn_side = 'black'
            self._human_turn_ready = False
            self._touch('Game started from the Web Dashboard. Capturing initial frame in webcam_node...')

        self.get_logger().info(
            f"{badge_action('WEB START')} {node_tag('web_bridge_node')} "
            f"Game start sent to {hl_topic(config.TOPIC_WEB_COMMAND)}"
        )
        return {'ok': True, 'message': 'Initial capture requested from webcam_node ([SPACE] Webcam).'}

    def action_confirm_human_move(self) -> Dict[str, Any]:
        """Confirms that the human has made their move and switches turns (equivalent to [SPACE] in player_node)."""
        cmd_msg = String()
        cmd_msg.data = json.dumps({
            'command': 'player_move_done',
            'force': True,
            'source': 'web_dashboard',
            'timestamp': time.time(),
        })
        self._web_cmd_pub.publish(cmd_msg)

        with self._lock:
            self._game_started = True
            self._game_phase = 'ROBOT_THINKING'
            self._turn_side = 'black'
            self._human_turn_ready = False
            self._robot_pending = False
            self._touch(
                'Human move confirmed from the Web Dashboard. '
                'Switching turn -> Capturing board for Stockfish and ABB IRB 120 Robot...'
            )

        self.get_logger().info(
            f"{badge_action('WEB PLAYER DONE')} {node_tag('web_bridge_node')} "
            f"Human turn confirmation sent to {hl_topic(config.TOPIC_WEB_COMMAND)}"
        )
        return {'ok': True, 'message': 'Human move confirmed ([SPACE] Player). Turn transferred to the Robot.'}

    def action_confirm_robot_move(self) -> Dict[str, Any]:
        """Releases irb120_node by confirming the robot move (equivalent to [SPACE] in irb120_node)."""
        cmd_msg = String()
        cmd_msg.data = json.dumps({
            'command': 'robot_move_done',
            'source': 'web_dashboard',
            'timestamp': time.time(),
        })
        self._web_cmd_pub.publish(cmd_msg)

        self.get_logger().info(
            f"{badge_action('WEB ROBOT DONE')} {node_tag('web_bridge_node')} "
            f"Release signal for irb120_node sent to {hl_topic(config.TOPIC_WEB_COMMAND)}"
        )
        return {'ok': True, 'message': 'Release command sent to irb120_node ([SPACE] Robot).'}

    def action_kill_system(self) -> Dict[str, Any]:
        """Runs the --kill reset, stopping all active game nodes."""
        launch_script = config.WORKSPACE_ROOT / 'launch_chess.sh'
        self.get_logger().warn(
            f"{badge_warn('WEB KILL')} {node_tag('web_bridge_node')} "
            f"Running --kill node reset from the Web Dashboard..."
        )
        try:
            subprocess.run(
                ['bash', str(launch_script), '--kill-nodes'],
                cwd=str(config.WORKSPACE_ROOT),
                timeout=8.0,
                check=False,
            )
        except Exception as exc:
            return {'ok': False, 'message': f'Error running --kill: {exc}'}

        waiting_vis = render_waiting_aruco_dashboard()
        with self._lock:
            self._game_phase = 'STOPPED'
            self._game_started = False
            self._robot_pending = False
            self._human_turn_ready = False
            self._turn_side = 'none'
            self._turn_count = 0
            self._frame_count = 0
            self._board_metadata = None
            self._board_state = None
            self._stockfish_move = None
            self._robot_done = None
            self._move_history = []
            self._vision_jpeg = _encode_jpeg(waiting_vis)
            self._vision_seq += 1
            self._has_vision_frame = False
            self._rectified_jpeg = _encode_jpeg(_make_rectified_placeholder())
            self._rectified_seq += 1
            self._has_rectified_frame = False
            self._webcam_bgr = _make_webcam_placeholder(
                self._ip_url,
                subtitle='Nodes stopped (--kill executed). Click "Relaunch Nodes" to restart.',
            )
            self._webcam_jpeg = _encode_jpeg(self._webcam_bgr)
            self._webcam_overlay_jpeg = self._webcam_jpeg
            self._webcam_seq += 1
            self._has_webcam_frame = False
            self._touch('Reset (--kill) executed: all game nodes have been stopped.')

        return {
            'ok': True,
            'message': 'Reset (--kill) executed successfully. Game nodes stopped.',
        }

    def action_relaunch_nodes(self) -> Dict[str, Any]:
        """Relaunches ROS 2 nodes without restarting the frontend Docker container."""
        launch_script = config.WORKSPACE_ROOT / 'launch_chess.sh'
        self.get_logger().info(
            f"{badge_ok('WEB RELAUNCH')} {node_tag('web_bridge_node')} "
            f"Relaunching ROS 2 nodes..."
        )
        try:
            cmd = [
                'bash',
                str(launch_script),
                '--mode',
                self._vision_mode,
                '--camera',
                self._camera_mode,
                '--no-front',
            ]
            if self._ip_url:
                cmd.extend(['--ip', self._ip_url])
            subprocess.Popen(
                cmd,
                cwd=str(config.WORKSPACE_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:
            return {'ok': False, 'message': f'Error relaunching nodes: {exc}'}

        with self._lock:
            self._game_phase = 'WAITING_START'
            self._game_started = False
            self._robot_pending = False
            self._human_turn_ready = False
            self._turn_side = 'none'
            self._touch('ROS 2 nodes relaunched. Click "Start Game" when the camera is ready.')

        return {'ok': True, 'message': 'ROS 2 nodes relaunched successfully.'}

    def build_state_payload(self) -> Dict[str, Any]:
        with self._lock:
            phase = self._game_phase
            if phase == 'WAITING_START':
                banner_title = 'WAITING FOR GAME START'
                banner_subtitle = (
                    'Click "Start Game" (equivalent to [SPACE] in webcam_node) '
                    'to capture the initial board.'
                )
                turn_label = 'Not started'
            elif phase == 'ROBOT_THINKING':
                banner_title = 'ABB IRB 120 ROBOT TURN (BLACK) — ANALYZING AND CALCULATING MOVE'
                banner_subtitle = (
                    'Running computer vision (rectification, occupancy, and ArUcos) '
                    'and querying Stockfish for the best move...'
                )
                turn_label = 'Robot Turn (Calculating)'
            elif phase == 'ROBOT_MOVING':
                uci = (self._stockfish_move or {}).get('uci_move', '')
                p_name = (self._stockfish_move or {}).get('piece_name', 'Piece')
                banner_title = (
                    f'ROBOT MOVE PENDING EXECUTION ({uci.upper() if uci else "IRB 120"})'
                )
                banner_subtitle = (
                    f'irb120_node is waiting to finish moving {p_name} '
                    'to release and hand the turn to the Human Player.'
                )
                turn_label = 'Pending Robot Execution (irb120_node)'
            elif phase == 'HUMAN_TURN':
                banner_title = 'HUMAN PLAYER TURN (WHITE)'
                banner_subtitle = (
                    'The robot has finished and released irb120_node. Make your physical move on the board '
                    'and click "Human Move Done (Switch Turn)".'
                )
                turn_label = 'Human Turn (White)'
            else:
                banner_title = 'SYSTEM STOPPED (--kill EXECUTED)'
                banner_subtitle = (
                    'All game nodes have been stopped. '
                    'Click "Relaunch Nodes" to start a new session.'
                )
                turn_label = 'Stopped (--kill)'

            return {
                'timestamp': datetime.now().isoformat(timespec='milliseconds'),
                'env_config': {
                    'webcam_ip_url': self._ip_url,
                    'camera_mode': self._camera_mode,
                    'vision_mode': self._vision_mode,
                    'player_color': config.PLAYER_COLOR,
                    'robot_color': config.ROBOT_COLOR,
                    'windows_bridge_enabled': config.WINDOWS_BRIDGE_ENABLED,
                    'windows_bridge_host': config.resolve_windows_host_ip(),
                    'windows_bridge_port': config.WINDOWS_BRIDGE_PORT,
                    'table_z_surface_mm': config.TABLE_Z_SURFACE_MM,
                    'hover_clearance_mm': config.HOVER_CLEARANCE_MM,
                    'trim_xyz_mm': [
                        config.CALIBRATION_TRIM_X_MM,
                        config.CALIBRATION_TRIM_Y_MM,
                        config.CALIBRATION_TRIM_Z_MM,
                    ],
                },
                'game_status': {
                    'game_phase': phase,
                    'game_started': self._game_started,
                    'turn_side': self._turn_side,
                    'turn_label': turn_label,
                    'robot_pending': self._robot_pending,
                    'human_turn_ready': self._human_turn_ready,
                    'turn_count': self._turn_count,
                    'frame_count': self._frame_count,
                    'banner_title': banner_title,
                    'banner_subtitle': banner_subtitle,
                    'last_event_message': self._last_event_message,
                    'last_update_ts': self._last_update_ts,
                },
                'frames': {
                    'has_webcam_frame': self._has_webcam_frame,
                    'webcam_seq': self._webcam_seq,
                    'has_vision_frame': self._has_vision_frame,
                    'vision_seq': self._vision_seq,
                    'has_rectified_frame': self._has_rectified_frame,
                    'rectified_seq': self._rectified_seq,
                },
                'table_calibration': self._calibrator.to_dict(),
                'board_metadata': self._board_metadata,
                'board_state': self._board_state,
                'stockfish': {
                    'current_move': self._stockfish_move,
                    'move_history': list(reversed(self._move_history[-20:])),
                    'total_moves': len(self._move_history),
                },
                'robot_done': self._robot_done,
            }

    def get_webcam_jpeg(self, overlay: bool = False) -> bytes:
        with self._lock:
            return self._webcam_overlay_jpeg if overlay else self._webcam_jpeg

    def get_vision_jpeg(self) -> bytes:
        with self._lock:
            return self._vision_jpeg

    def get_rectified_jpeg(self) -> bytes:
        with self._lock:
            return self._rectified_jpeg

    def _start_http_server(self) -> ThreadingHTTPServer:
        bridge_node = self

        class BridgeRequestHandler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, format: str, *args: Any) -> None:
                # Silence HTTP logs on every poll to avoid flooding the console
                return

            def _send_cors_headers(self) -> None:
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
                self.send_header('Access-Control-Allow-Headers', 'Content-Type, Accept')
                self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')

            def do_OPTIONS(self) -> None:
                self.send_response(204)
                self._send_cors_headers()
                self.send_header('Content-Length', '0')
                self.end_headers()

            def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload).encode('utf-8')
                self.send_response(status_code)
                self._send_cors_headers()
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_jpeg(self, jpeg_bytes: bytes) -> None:
                self.send_response(200)
                self._send_cors_headers()
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(jpeg_bytes)))
                self.end_headers()
                self.wfile.write(jpeg_bytes)

            def _stream_mjpeg(self, get_frame_fn) -> None:
                self.send_response(200)
                self._send_cors_headers()
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                try:
                    while rclpy.ok():
                        jpeg = get_frame_fn()
                        if jpeg:
                            header = (
                                b'--frame\r\n'
                                b'Content-Type: image/jpeg\r\n'
                                + f'Content-Length: {len(jpeg)}\r\n\r\n'.encode('ascii')
                            )
                            self.wfile.write(header + jpeg + b'\r\n')
                            self.wfile.flush()
                        time.sleep(0.20)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path.rstrip('/') or '/'
                qs = parse_qs(parsed.query)
                overlay = str(qs.get('overlay', ['false'])[0]).lower() in ('1', 'true', 'yes')

                if path == '/api/state':
                    self._send_json(200, bridge_node.build_state_payload())
                elif path == '/api/frame/webcam':
                    self._send_jpeg(bridge_node.get_webcam_jpeg(overlay=overlay))
                elif path == '/api/stream/webcam':
                    self._stream_mjpeg(lambda: bridge_node.get_webcam_jpeg(overlay=overlay))
                elif path == '/api/frame/vision':
                    self._send_jpeg(bridge_node.get_vision_jpeg())
                elif path == '/api/stream/vision':
                    self._stream_mjpeg(bridge_node.get_vision_jpeg)
                elif path == '/api/frame/rectified':
                    self._send_jpeg(bridge_node.get_rectified_jpeg())
                elif path == '/api/stream/rectified':
                    self._stream_mjpeg(bridge_node.get_rectified_jpeg)
                elif path == '/api/health':
                    self._send_json(200, {'ok': True, 'service': 'web_bridge_node'})
                else:
                    self._send_json(404, {'ok': False, 'error': f'Route not found: {path}'})

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path.rstrip('/')

                if path == '/api/action/start':
                    self._send_json(200, bridge_node.action_start_game())
                elif path == '/api/action/human-done':
                    self._send_json(200, bridge_node.action_confirm_human_move())
                elif path == '/api/action/robot-done':
                    self._send_json(200, bridge_node.action_confirm_robot_move())
                elif path == '/api/action/kill':
                    self._send_json(200, bridge_node.action_kill_system())
                elif path == '/api/action/relaunch':
                    self._send_json(200, bridge_node.action_relaunch_nodes())
                else:
                    self._send_json(404, {'ok': False, 'error': f'Action not found: {path}'})

        server = ThreadingHTTPServer((config.WEB_BRIDGE_HOST, self._port), BridgeRequestHandler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, name='web_bridge_http', daemon=True)
        thread.start()
        return server

    def destroy_node(self) -> None:
        try:
            self._http_server.shutdown()
            self._http_server.server_close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WebBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
