"""
Node 6: player_node (chess_irb120/player_node/node.py)

When it receives the turn handoff from irb120_node, it waits for the user to press [SPACE]
to confirm their turn and trigger a new capture on webcam_node.
"""

import json
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from chess_irb120 import config
from chess_irb120.common.console_style import (
    badge_action,
    badge_info,
    badge_ok,
    badge_wait,
    hl_topic,
    hl_value,
    node_tag,
)
from chess_irb120.common.keyboard_utils import SpaceKeyListener


class PlayerNode(Node):
    """Waits for a [SPACE] key press to continue and request the next capture from webcam_node."""

    def __init__(self) -> None:
        super().__init__('player_node')
        self._is_player_turn = False
        self._turn_count = 0
        self._space_event = threading.Event()

        self._robot_done_sub = self.create_subscription(
            String,
            config.TOPIC_ROBOT_MOVE_DONE,
            self._on_robot_move_done,
            config.QOS_DEPTH,
        )
        self._web_cmd_sub = self.create_subscription(
            String,
            config.TOPIC_WEB_COMMAND,
            self._on_web_command,
            config.QOS_DEPTH,
        )
        self._trigger_pub = self.create_publisher(
            String,
            config.TOPIC_CAPTURE_TRIGGER,
            config.QOS_DEPTH,
        )

        self._key_timer = self.create_timer(0.05, self._process_key_events)
        self._key_listener = SpaceKeyListener(
            on_space=self._space_event.set,
            logger=self.get_logger(),
        )
        self._key_listener.start()

        self.get_logger().info(
            f"{badge_info('READY')} {node_tag('player_node')} Started | "
            f"Waiting for robot confirmation on {hl_topic(config.TOPIC_ROBOT_MOVE_DONE)}"
        )

    def _on_robot_move_done(self, msg: String) -> None:
        _ = msg
        self._is_player_turn = True
        self.get_logger().info(
            f"{badge_action()} {node_tag('player_node')} Player turn enabled. "
            f"Make your move and press {hl_value('[SPACE]')} to capture a new frame."
        )

    def _on_web_command(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            return
        cmd = str(payload.get('command', '')).strip().lower()
        if cmd == 'player_move_done':
            if payload.get('force', True):
                self._is_player_turn = True
            self._space_event.set()

    def _process_key_events(self) -> None:
        if not self._space_event.is_set():
            return
        self._space_event.clear()

        if not self._is_player_turn:
            self.get_logger().info(
                f"{badge_wait()} {node_tag('player_node')} It is not your turn yet (waiting for irb120_node)."
            )
            return

        self._is_player_turn = False
        self._turn_count += 1

        out_msg = String()
        out_msg.data = json.dumps({
            'event': 'player_move_confirmed',
            'next_turn_index': self._turn_count + 1,
        })
        self._trigger_pub.publish(out_msg)
        self.get_logger().info(
            f"{badge_ok()} {node_tag('player_node')} Turn confirmed -> "
            f"requesting capture #{hl_value(self._turn_count + 1)} on {hl_topic(config.TOPIC_CAPTURE_TRIGGER)}"
        )

    def destroy_node(self) -> None:
        self._key_listener.stop()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PlayerNode()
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
