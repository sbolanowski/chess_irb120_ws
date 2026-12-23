"""
Node 3A: aruco_node (chess_irb120/aruco_node/node.py)

Runs real-time 4x4 ArUco detection with an outer margin (`margin_squares`) and
3D parallax compensation for tall pieces over the geometry published by `board_node`,
associates each ID with its piece via `aruco_pieces_config.json` (`piece_mapper.py`),
updates its interactive GUI window [8x8 ArUco ID Matrix | Digital Chessboard],
and publishes the FEN state on `/chess/board_state` to `stockfish_node`.
"""

import json
from typing import Dict, Optional

from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from chess_irb120 import config
from chess_irb120.aruco_node.aruco_detector import ArUcoDetectorPipeline
from chess_irb120.aruco_node.piece_mapper import ArucoPieceMapper
from chess_irb120.aruco_node.visualization import ArucoWindow, render_aruco_board_dashboard
from chess_irb120.board_node.geometry import BoardGeometry
from chess_irb120.board_node.occupancy_detector import OccupancyDetector
from chess_irb120.common.console_style import (
    badge_info,
    badge_ok,
    hl_topic,
    hl_value,
    node_tag,
    text_ok,
    text_warn,
)


class ArucoNode(Node):
    """ArUco node with 4x4 detector, outer margin, digital board GUI, and JSON-to-FEN mapping."""

    def __init__(self) -> None:
        super().__init__('aruco_node')
        default_turn = 'b' if config.ROBOT_COLOR.lower().startswith('b') else 'w'
        self.declare_parameter('active_detection', config.ARUCO_PIPELINE_ACTIVE)
        self.declare_parameter('enable_gui', config.ARUCO_GUI_ENABLED)
        self.declare_parameter('active_turn', default_turn)

        self._active_detection = bool(self.get_parameter('active_detection').value)
        enable_gui = bool(self.get_parameter('enable_gui').value)
        self._active_turn = str(self.get_parameter('active_turn').value).strip().lower() or default_turn

        self._bridge = CvBridge()
        self._piece_mapper = ArucoPieceMapper(config.ARUCO_PIECES_CONFIG_PATH)
        self._occ_detector = OccupancyDetector(square_px=config.SQUARE_SIZE_PX)
        self._detector = ArUcoDetectorPipeline(
            default_dictionary=config.ARUCO_DICT_NAME,
            piece_mapper=self._piece_mapper,
        )
        self._latest_metadata: Optional[Dict] = None
        self._latest_raw_bgr: Optional[np.ndarray] = None
        self._latest_raw_frame_id: Optional[str] = None
        self._step_count = 0

        self._window = ArucoWindow(
            enabled=enable_gui and self._active_detection,
            window_title=config.ARUCO_WINDOW_TITLE,
        )
        self._window.open_initial()

        self._raw_sub = self.create_subscription(
            Image,
            config.TOPIC_RAW_IMAGE,
            self._on_raw_image,
            config.QOS_DEPTH,
        )
        self._meta_sub = self.create_subscription(
            String,
            config.TOPIC_BOARD_METADATA,
            self._on_board_metadata,
            config.QOS_DEPTH,
        )
        self._homography_sub = self.create_subscription(
            Image,
            config.TOPIC_BOARD_HOMOGRAPHY,
            self._on_board_homography,
            config.QOS_DEPTH,
        )
        self._state_pub = self.create_publisher(
            String,
            config.TOPIC_BOARD_STATE,
            config.QOS_DEPTH,
        )
        self._vis_pub = self.create_publisher(
            Image,
            config.TOPIC_ARUCO_VISUALIZATION,
            config.QOS_DEPTH,
        )

        self._gui_timer = self.create_timer(0.05, self._window.spin_gui_events)

        mode_str = (
            text_ok('ACTIVE')
            if self._active_detection
            else text_warn('PASSTHROUGH (logic loaded, ready for testing)')
        )
        self.get_logger().info(
            f"{badge_info('READY')} {node_tag('aruco_node')} Mode: {mode_str} "
            f"(GUI={hl_value(self._window.enabled)}) | "
            f"Config: {hl_value(len(self._piece_mapper.pieces_by_id))} pieces "
            f"({self._piece_mapper.config_path.name})"
        )

    def _on_raw_image(self, msg: Image) -> None:
        self._latest_raw_bgr = self._bridge.imgmsg_to_cv2(
            msg, desired_encoding=config.IMAGE_ENCODING
        )
        self._latest_raw_frame_id = msg.header.frame_id or None

    def _on_board_metadata(self, msg: String) -> None:
        try:
            self._latest_metadata = json.loads(msg.data) if msg.data else None
        except json.JSONDecodeError:
            self._latest_metadata = None

    def _on_board_homography(self, msg: Image) -> None:
        self._step_count += 1
        frame_id = msg.header.frame_id or f'frame_{self._step_count:04d}'

        payload: Dict = {
            'step': self._step_count,
            'frame_id': frame_id,
            'detection_mode': 'aruco',
        }

        if self._active_detection:
            meta = self._latest_metadata
            can_use_offset_pipeline = (
                self._latest_raw_bgr is not None
                and meta is not None
                and bool(meta.get('calibration_ok'))
                and 'board_to_image' in meta
            )

            if can_use_offset_pipeline:
                geom = BoardGeometry(
                    board_to_image=np.asarray(meta['board_to_image'], dtype=float)
                )
                occ_mat = (
                    np.asarray(meta['occupied'], dtype=bool)
                    if 'occupied' in meta
                    else None
                )
                markers, board_state, oriented_geom = self._detector.detect_board_state_from_geometry(
                    raw_bgr=self._latest_raw_bgr,
                    geom=geom,
                    occupied_matrix=occ_mat,
                    square_px=config.SQUARE_SIZE_PX,
                    active_turn=self._active_turn,
                )
                rectified_bgr = oriented_geom.rectify(
                    self._latest_raw_bgr, square_px=config.SQUARE_SIZE_PX
                )
                occ_result = self._occ_detector.detect(rectified_bgr)
            else:
                rectified_bgr = self._bridge.imgmsg_to_cv2(
                    msg, desired_encoding=config.IMAGE_ENCODING
                )
                markers = self._detector.detect_markers_opencv(rectified_bgr)
                geom = None
                if meta is not None and 'board_to_image' in meta:
                    try:
                        geom = BoardGeometry(np.asarray(meta['board_to_image'], dtype=float))
                    except Exception:
                        geom = None
                board_state = self._piece_mapper.markers_to_board_state(
                    markers,
                    square_px=config.SQUARE_SIZE_PX,
                    active_turn=self._active_turn,
                    geom=geom,
                )
                occ_result = self._occ_detector.detect(rectified_bgr)

            dashboard_bgr = render_aruco_board_dashboard(
                board_state=board_state,
                frame_id=frame_id,
                rectified_bgr=rectified_bgr,
                occupancy=occ_result,
                square_px=config.SQUARE_SIZE_PX,
            )
            self._window.show(dashboard_bgr)

            vis_msg = self._bridge.cv2_to_imgmsg(dashboard_bgr, encoding=config.IMAGE_ENCODING)
            vis_msg.header = msg.header
            vis_msg.header.frame_id = frame_id
            self._vis_pub.publish(vis_msg)

            payload.update(board_state)
            self.get_logger().info(
                f"{badge_ok()} {node_tag('aruco_node')} [{hl_value(frame_id)}] "
                f"Detected {hl_value(board_state['detected_count'])} ArUcos -> FEN: {hl_value(board_state['fen'])}"
            )
        else:
            self.get_logger().info(
                f"{badge_info('PASS')} {node_tag('aruco_node')} [{hl_value(frame_id)}] "
                f"Frame received from board_node -> forwarded to {hl_topic(config.TOPIC_BOARD_STATE)}"
            )

        out_msg = String()
        out_msg.data = json.dumps(payload)
        self._state_pub.publish(out_msg)

    def destroy_node(self) -> None:
        self._window.close()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ArucoNode()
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
