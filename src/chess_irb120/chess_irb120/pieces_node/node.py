"""
Node 3B: pieces_node (chess_irb120/pieces_node/node.py)

Empty business-logic skeleton (real-piece computer vision pending implementation).
Receives the frame from board_node and forwards the flow directly to stockfish_node.
"""

import json

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from chess_irb120 import config
from chess_irb120.common.console_style import (
    badge_info,
    hl_topic,
    hl_value,
    node_tag,
    text_warn,
)


class PiecesNode(Node):
    """Passthrough node for Real Pieces mode (no logic implemented yet)."""

    def __init__(self) -> None:
        super().__init__('pieces_node')
        self._step_count = 0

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

        self.get_logger().info(
            f"{badge_info('READY')} {node_tag('pieces_node')} Mode: {text_warn('PASSTHROUGH (CV pending)')} -> "
            f"output on {hl_topic(config.TOPIC_BOARD_STATE)}"
        )

    def _on_board_metadata(self, msg: String) -> None:
        # TODO: Store/use board metadata once CV classification is implemented
        _ = msg

    def _on_board_homography(self, msg: Image) -> None:
        # TODO: Implement real-piece classification on the homography-rectified image
        self._step_count += 1
        frame_id = msg.header.frame_id or f'frame_{self._step_count:04d}'

        out_msg = String()
        out_msg.data = json.dumps({
            'step': self._step_count,
            'frame_id': frame_id,
            'detection_mode': 'pieces',
        })
        self._state_pub.publish(out_msg)
        self.get_logger().info(
            f"{badge_info('PASS')} {node_tag('pieces_node')} [{hl_value(frame_id)}] "
            f"Frame received from board_node -> forwarded to {hl_topic(config.TOPIC_BOARD_STATE)}"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PiecesNode()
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
