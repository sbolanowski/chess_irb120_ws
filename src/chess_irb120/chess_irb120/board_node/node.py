"""
Node 2: board_node (chess_irb120/board_node/node.py)

Follows the exact pattern of `VisionProcessor` in `chess_cv/back/vision_processor.py`:
1. Calibrates the board geometry (`BoardGeometry`) ONCE on the initial capture
   when the board is unobstructed (`if not self.is_calibrated: self.calibrate(...)`),
   preventing hands, robot arms, or piece changes in later turns from distorting the homography.
2. On all subsequent captures, reuses the fixed calibrated homography to rectify
   to 800x800 and compute 8x8 occupancy + W/B color (`OccupancyDetector`).
3. Updates the GUI window [Rectified View + 8x8 Occupancy Heatmap] and publishes
   the warped image and metadata to the downstream node (`aruco_node` or `pieces_node`).
"""

from datetime import datetime
import json
import time
from typing import Dict, Optional, Tuple

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from chess_irb120 import config
from chess_irb120.board_node.board_detector import BoardDetector
from chess_irb120.board_node.geometry import BoardGeometry
from chess_irb120.board_node.occupancy_detector import OccupancyDetector, OccupancyResult
from chess_irb120.board_node.visualizer import BoardWindow, render_board_dashboard
from chess_irb120.common.console_style import (
    badge_info,
    badge_ok,
    badge_warn,
    hl_side,
    hl_topic,
    hl_value,
    node_tag,
)


class BoardNode(Node):
    """Extracts homography (with fixed initial calibration) + occupancy and updates the visual window."""

    def __init__(self) -> None:
        super().__init__('board_node')

        self.declare_parameter('enable_gui', config.BOARD_GUI_ENABLED)
        enable_gui = bool(self.get_parameter('enable_gui').value)

        self._bridge = CvBridge()
        self._detector = BoardDetector()
        self._occ_detector = OccupancyDetector(square_px=config.SQUARE_SIZE_PX)

        # Fixed geometry calibrated once (same as VisionProcessor in chess_cv)
        self._geometry: Optional[BoardGeometry] = None
        self._is_calibrated: bool = False
        self._processed_count = 0

        self._window = BoardWindow(
            enabled=enable_gui,
            window_title=config.BOARD_WINDOW_TITLE,
        )
        self._window.open_initial()

        self._raw_sub = self.create_subscription(
            Image,
            config.TOPIC_RAW_IMAGE,
            self._on_raw_image,
            config.QOS_DEPTH,
        )
        self._metadata_pub = self.create_publisher(
            String,
            config.TOPIC_BOARD_METADATA,
            config.QOS_DEPTH,
        )
        self._homography_pub = self.create_publisher(
            Image,
            config.TOPIC_BOARD_HOMOGRAPHY,
            config.QOS_DEPTH,
        )
        self._vis_pub = self.create_publisher(
            Image,
            config.TOPIC_BOARD_VISUALIZATION,
            config.QOS_DEPTH,
        )

        self._gui_timer = self.create_timer(0.05, self._window.spin_gui_events)

        self.get_logger().info(
            f"{badge_info('READY')} {node_tag('board_node')} Active (GUI={hl_value(self._window.enabled)}) | "
            f"Listening on {hl_topic(config.TOPIC_RAW_IMAGE)}"
        )

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated and self._geometry is not None

    @staticmethod
    def _is_plausible_geometry(geom: BoardGeometry) -> bool:
        """Verifies that the detected quadrilateral is neither collapsed nor distorted by an arm."""
        pts = geom.outline()
        edge_lengths = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
        top, right, bottom, left = edge_lengths
        if min(edge_lengths) < 80.0:
            return False

        w_avg = 0.5 * (top + bottom)
        h_avg = 0.5 * (left + right)
        aspect = w_avg / max(h_avg, 1e-6)
        opp_w = min(top, bottom) / max(top, bottom)
        opp_h = min(left, right) / max(left, right)
        return (0.65 <= aspect <= 1.55) and (opp_w >= 0.65) and (opp_h >= 0.65)

    def _orient_geometry_by_occupancy(
        self,
        geom: BoardGeometry,
        raw_bgr: np.ndarray,
    ) -> BoardGeometry:
        """Canonically orients the board (Black on ranks 8-7, White on ranks 2-1) when both sides are present."""
        occ = self._occ_detector.detect(geom.rectify(raw_bgr, square_px=config.SQUARE_SIZE_PX))
        if occ.white_count < 4 or occ.black_count < 4:
            return geom

        scores = []
        for k in range(4):
            occ_k = np.rot90(occ.occupied, k=k)
            white_k = np.rot90(occ.is_white, k=k)
            black_top = int(np.sum((occ_k & ~white_k)[0:2, :]))
            white_bottom = int(np.sum((occ_k & white_k)[6:8, :]))
            scores.append(black_top + white_bottom)

        best_k = int(np.argmax(scores))
        if best_k != 0 and scores[best_k] >= scores[0] + 4:
            return geom.rotate(best_k)
        return geom

    def calibrate(self, raw_bgr: np.ndarray) -> bool:
        """Calibrates and locks the board geometry from the initial unobstructed frame."""
        geom = self._detector.detect(raw_bgr)
        if geom is not None and self._is_plausible_geometry(geom):
            geom = self._orient_geometry_by_occupancy(geom, raw_bgr)
            self._geometry = geom
            self._is_calibrated = True
            self.get_logger().info(
                f"{badge_ok('CALIBRATED')} {node_tag('board_node')} Board geometry calibrated and locked "
                f"(rotation={geom.rotation * 90} deg)."
            )
            return True

        self.get_logger().warn(
            f"{badge_warn()} {node_tag('board_node')} Could not calibrate board in this frame "
            "(possible occlusion or board out of view)."
        )
        return False

    def _analyze_board(
        self,
        raw_bgr: np.ndarray,
        frame_id: str,
    ) -> Tuple[np.ndarray, OccupancyResult, Dict]:
        t0 = time.perf_counter()
        height, width = raw_bgr.shape[:2]

        # Same as VisionProcessor in chess_cv: calibrate ONLY if not yet calibrated
        if not self.is_calibrated:
            if not self.calibrate(raw_bgr):
                side = config.BOARD_WARP_SIZE
                blank = np.zeros((side, side, 3), dtype=np.uint8)
                cv2.putText(
                    blank,
                    'Calibrating board... clear the view',
                    (95, side // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                )
                empty_occ = OccupancyResult(
                    occupied=np.zeros((8, 8), dtype=bool),
                    score=np.zeros((8, 8), dtype=np.float32),
                    is_white=np.zeros((8, 8), dtype=bool),
                    piece_mask=np.zeros((side, side), dtype=np.uint8),
                )
                metadata = {
                    'frame_id': frame_id,
                    'sequence_index': self._processed_count,
                    'calibration_ok': False,
                    'raw_resolution': [width, height],
                    'warp_size_px': side,
                    'square_size_px': config.SQUARE_SIZE_PX,
                    'homography_matrix': np.eye(3).tolist(),
                    'board_to_image': np.eye(3).tolist(),
                    'detected_corners_px': [],
                    'pieces_count': 0,
                    'white_count': 0,
                    'black_count': 0,
                    'occupied': empty_occ.occupied.tolist(),
                    'is_white': empty_occ.is_white.tolist(),
                    'occupancy_scores': empty_occ.score.tolist(),
                    'processing_time_ms': round((time.perf_counter() - t0) * 1000.0, 1),
                    'timestamp': datetime.now().isoformat(timespec='milliseconds'),
                }
                return blank, empty_occ, metadata

        assert self._geometry is not None
        rectified_bgr = self._geometry.rectify(raw_bgr, square_px=config.SQUARE_SIZE_PX)
        occ_result = self._occ_detector.detect(rectified_bgr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        metadata = {
            'frame_id': frame_id,
            'sequence_index': self._processed_count,
            'calibration_ok': True,
            'raw_resolution': [width, height],
            'warp_size_px': config.BOARD_WARP_SIZE,
            'square_size_px': config.SQUARE_SIZE_PX,
            'homography_matrix': self._geometry.rectification_matrix(config.SQUARE_SIZE_PX).tolist(),
            'board_to_image': self._geometry.board_to_image.tolist(),
            'detected_corners_px': self._geometry.outline().tolist(),
            'pieces_count': occ_result.count,
            'white_count': occ_result.white_count,
            'black_count': occ_result.black_count,
            'occupied': occ_result.occupied.tolist(),
            'is_white': occ_result.is_white.tolist(),
            'occupancy_scores': np.round(occ_result.score, 3).tolist(),
            'processing_time_ms': round(elapsed_ms, 1),
            'timestamp': datetime.now().isoformat(timespec='milliseconds'),
        }
        return rectified_bgr, occ_result, metadata

    def _on_raw_image(self, msg: Image) -> None:
        self._processed_count += 1
        frame_id = msg.header.frame_id or f'frame_{self._processed_count:04d}'

        raw_cv = self._bridge.imgmsg_to_cv2(msg, desired_encoding=config.IMAGE_ENCODING)
        rectified_cv, occ_result, metadata = self._analyze_board(raw_cv, frame_id)

        dashboard_bgr = render_board_dashboard(
            rectified_bgr=rectified_cv,
            occupancy=occ_result,
            frame_id=frame_id,
            square_px=config.SQUARE_SIZE_PX,
        )
        self._window.show(dashboard_bgr)

        vis_msg = self._bridge.cv2_to_imgmsg(dashboard_bgr, encoding=config.IMAGE_ENCODING)
        vis_msg.header = msg.header
        vis_msg.header.frame_id = frame_id
        self._vis_pub.publish(vis_msg)

        meta_msg = String()
        meta_msg.data = json.dumps(metadata)
        self._metadata_pub.publish(meta_msg)

        homography_msg = self._bridge.cv2_to_imgmsg(rectified_cv, encoding=config.IMAGE_ENCODING)
        homography_msg.header = msg.header
        homography_msg.header.frame_id = frame_id
        self._homography_pub.publish(homography_msg)

        self.get_logger().info(
            f"{badge_ok()} {node_tag('board_node')} [{hl_value(frame_id)}] "
            f"Analyzed in {hl_value(metadata['processing_time_ms'])} ms | "
            f"Occupancy: {hl_value(occ_result.count)} pieces "
            f"({hl_side('W')}={occ_result.white_count}, {hl_side('B')}={occ_result.black_count})"
        )

    def destroy_node(self) -> None:
        self._window.close()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BoardNode()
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
