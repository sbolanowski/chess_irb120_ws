"""
ROS 2 Node: table_calib_node (chess_irb120/table_calib_node/node.py)

Responsibilities:
1. Receives raw webcam images on `/chess/raw_image`.
2. Detects the 4 table ArUco markers (IDs 60, 61, 62, 63).
3. Computes the planar DLT homography H_cam_to_table and composes the
   projection matrix H_cam_to_robot = T_table_to_robot @ H_cam_to_table.
4. Publishes the calibration and status on `/chess/table_calibration` (JSON)
   so irb120_node and other nodes have access to the robot-space transform.
5. Optionally publishes the annotated image with the table perimeter
   on `/chess/table_calib_visualization`.
"""

import json
from typing import Optional

from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from chess_irb120 import config
from chess_irb120.common.console_style import (
    badge_error,
    badge_info,
    badge_ok,
    badge_wait,
    hl_topic,
    hl_value,
    kv_line,
    node_tag,
    separator,
)
from chess_irb120.common.table_calibrator import TableCalibrator


class TableCalibNode(Node):
    """ROS 2 node for table calibration using ArUco markers 60, 61, 62, and 63."""

    def __init__(self) -> None:
        super().__init__('table_calib_node')

        self.declare_parameter('enable_visualization', True)
        self.declare_parameter('continuous_recalibration', True)
        self.declare_parameter('save_cache', True)

        self._enable_vis = bool(self.get_parameter('enable_visualization').value)
        self._continuous = bool(self.get_parameter('continuous_recalibration').value)
        self._save_cache = bool(self.get_parameter('save_cache').value)

        self._bridge = CvBridge()
        self._calibrator = TableCalibrator()
        self._frame_count = 0
        self._last_published_status: Optional[str] = None

        self._raw_sub = self.create_subscription(
            Image,
            config.TOPIC_RAW_IMAGE,
            self._on_raw_image,
            config.QOS_DEPTH,
        )
        self._calib_pub = self.create_publisher(
            String,
            config.TOPIC_TABLE_CALIBRATION,
            config.QOS_DEPTH,
        )
        self._vis_pub = self.create_publisher(
            Image,
            config.TOPIC_TABLE_CALIB_VISUALIZATION,
            config.QOS_DEPTH,
        )

        self.get_logger().info(
            f"{badge_info('READY')} {node_tag('table_calib_node')} Started | "
            f"Listening on {hl_topic(config.TOPIC_RAW_IMAGE)} | "
            f"Publishing to {hl_topic(config.TOPIC_TABLE_CALIBRATION)}"
        )

        # If a saved calibration already exists on disk, publish it immediately and periodically
        if self._calibrator.is_calibrated:
            self._publish_calibration(reason='cache_load')
        self._republish_timer = self.create_timer(2.0, self._on_republish_timer)

    def _on_republish_timer(self) -> None:
        if self._calibrator.is_calibrated:
            self._publish_calibration(reason='periodic_sync')

    @property
    def calibrator(self) -> TableCalibrator:
        return self._calibrator

    def _on_raw_image(self, msg: Image) -> None:
        self._frame_count += 1
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding=config.IMAGE_ENCODING)
        except Exception as e:
            self.get_logger().error(f"{badge_error()} Error decoding image: {e}")
            return

        # If already calibrated and continuous recalibration is disabled, keep and publish periodically
        if self._calibrator.is_calibrated and not self._continuous:
            if self._enable_vis and self._frame_count % 5 == 0:
                self._publish_visualization_overlay(frame)
            return

        # Attempt to calibrate from the current frame
        res = self._calibrator.calibrate_from_frame(frame)
        if res.get("success"):
            rmse = res.get("rmse_mm", 0.0)
            self.get_logger().info(separator('='))
            self.get_logger().info(
                f"{badge_ok('TABLE CALIBRATED')} {node_tag('table_calib_node')} "
                f"4/4 ArUco markers detected ({self._calibrator.target_ids}) | "
                f"RMSE: {hl_value(f'{rmse:.3f} mm')}"
            )
            xs = [p[0] for p in self._calibrator.robot_marker_positions.values()]
            ys = [p[1] for p in self._calibrator.robot_marker_positions.values()]
            self.get_logger().info(
                kv_line('Calibrated X_B Range', f"[{min(xs):.1f}, {max(xs):.1f}] mm")
            )
            self.get_logger().info(
                kv_line('Calibrated Y_B Range', f"[{min(ys):.1f}, {max(ys):.1f}] mm")
            )
            self.get_logger().info(separator('='))

            if self._save_cache:
                self._calibrator.save_calibration(config.TABLE_CALIBRATION_CACHE_PATH)

            self._publish_calibration(reason='frame_detected')
            if self._enable_vis:
                self._publish_visualization_overlay(frame)
        else:
            if self._frame_count % 30 == 1 and not self._calibrator.is_calibrated:
                missing = res.get("missing_ids", [])
                detected = res.get("detected_ids", [])
                self.get_logger().info(
                    f"{badge_wait('SEARCHING TABLE ARUCOS')} {node_tag('table_calib_node')} "
                    f"Detected: {detected} | Missing: {missing}"
                )

    def _publish_calibration(self, reason: str = 'calibrated') -> None:
        data = self._calibrator.to_dict()
        data['publish_reason'] = reason
        data['frame_count'] = self._frame_count
        msg = String()
        msg.data = json.dumps(data)
        self._calib_pub.publish(msg)

    def _publish_visualization_overlay(self, frame: np.ndarray) -> None:
        vis = self._calibrator.draw_calibration_overlay(frame)
        try:
            vis_msg = self._bridge.cv2_to_imgmsg(vis, encoding=config.IMAGE_ENCODING)
            self._vis_pub.publish(vis_msg)
        except Exception:
            pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TableCalibNode()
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

