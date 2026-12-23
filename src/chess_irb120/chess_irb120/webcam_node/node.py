"""
Node 1: webcam_node (chess_irb120/webcam_node/node.py)

Displays in the terminal:
- Active operating mode ('IP WEBCAM' with its IP/URL and live connection status,
  or 'MOCK VIDEO' with the video path and loading status).
- Live logs whenever the IP camera connection status changes.
- Detailed logs each time a frame is captured and published to board_node (/chess/raw_image).
"""

import json
import os

# Silence non-critical FFmpeg/MJPEG decoder warnings (avoids 'overread 8')
os.environ.setdefault('OPENCV_FFMPEG_LOGLEVEL', '0')
os.environ.setdefault('OPENCV_LOG_LEVEL', 'ERROR')

from pathlib import Path
import queue
import threading
from typing import Union

from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from chess_irb120 import config
from chess_irb120.common.console_style import (
    BOLD,
    CYAN,
    badge_action,
    badge_error,
    badge_info,
    badge_ok,
    badge_warn,
    hl_topic,
    hl_value,
    kv_line,
    node_tag,
    separator,
    style,
    text_error,
    text_ok,
)
from chess_irb120.common.keyboard_utils import SpaceKeyListener
from chess_irb120.webcam_node.camera_sources import IpWebcamSource, MockVideoSource


class WebcamNode(Node):
    """Node responsible for capturing frames from an IP camera or mock video and sending them to board_node."""

    def __init__(self) -> None:
        super().__init__('webcam_node')

        self.declare_parameter('camera_mode', config.DEFAULT_CAMERA_MODE)
        self.declare_parameter('ip_url', config.WEBCAM_IP_URL)
        self.declare_parameter('video_path', config.MOCK_VIDEO_PATH)

        raw_mode = str(self.get_parameter('camera_mode').value).strip().lower()
        if raw_mode not in config.VALID_CAMERA_MODES:
            self.get_logger().warn(
                f"{badge_warn()} {node_tag('webcam_node')} Unrecognized mode '{raw_mode}'. "
                f"Falling back to '{config.DEFAULT_CAMERA_MODE}'."
            )
            raw_mode = config.DEFAULT_CAMERA_MODE

        self._camera_mode = raw_mode
        self._ip_url = str(self.get_parameter('ip_url').value)
        self._video_path = str(self.get_parameter('video_path').value)

        self._bridge = CvBridge()
        self._frame_count = 0
        self._awaiting_initial_space = True
        self._space_event = threading.Event()
        self._status_events: 'queue.Queue[tuple[bool, str]]' = queue.Queue()

        self._image_pub = self.create_publisher(
            Image,
            config.TOPIC_RAW_IMAGE,
            config.QOS_DEPTH,
        )
        self._preview_pub = self.create_publisher(
            Image,
            config.TOPIC_WEBCAM_PREVIEW,
            2,
        )
        self._trigger_sub = self.create_subscription(
            String,
            config.TOPIC_CAPTURE_TRIGGER,
            self._on_capture_trigger,
            config.QOS_DEPTH,
        )
        self._web_cmd_sub = self.create_subscription(
            String,
            config.TOPIC_WEB_COMMAND,
            self._on_web_command,
            config.QOS_DEPTH,
        )

        # Initialize source according to the configured mode
        self._source: Union[IpWebcamSource, MockVideoSource]
        if self._camera_mode == 'ip':
            self._source = IpWebcamSource(
                ip_url=self._ip_url,
                connect_timeout=config.WEBCAM_CONNECT_TIMEOUT_SEC,
                reconnect_interval=config.WEBCAM_RECONNECT_INTERVAL_SEC,
                on_status_change=lambda ok, detail: self._status_events.put((ok, detail)),
            )
        else:
            self._source = MockVideoSource(
                video_path=Path(self._video_path),
                target_fps=config.MOCK_VIDEO_FPS,
                fallback_frames_dir=config.CHESS_CV_FRAMES_DIR,
                seconds_per_keyframe=config.MOCK_SECONDS_PER_KEYFRAME,
            )

        self._source.start()

        self._poll_timer = self.create_timer(0.05, self._on_timer_tick)
        self._preview_timer = self.create_timer(0.20, self._on_preview_tick)
        self._key_listener = SpaceKeyListener(
            on_space=self._space_event.set,
            logger=self.get_logger(),
        )
        self._key_listener.start()

        self._print_startup_banner()

    def _print_startup_banner(self) -> None:
        connected = self._source.is_connected
        detail = self._source.status_detail

        self.get_logger().info(separator('='))
        self.get_logger().info(f"{node_tag('webcam_node')} {style('CAMERA ACQUISITION NODE STARTED', BOLD)}")
        if self._camera_mode == 'ip':
            conn_str = (
                f"{text_ok('CONNECTED')} ({detail})"
                if connected
                else f"{text_error('NOT CONNECTED')} ({detail})"
            )
            self.get_logger().info(kv_line('Active mode', style('IP WEBCAM', BOLD, CYAN)))
            self.get_logger().info(kv_line('IP Address / URL', hl_value(self._source.ip_url)))
            self.get_logger().info(kv_line('Connection status', conn_str))
        else:
            conn_str = (
                f"{text_ok('READY')} ({detail})"
                if connected
                else f"{text_error('ERROR')} ({detail})"
            )
            self.get_logger().info(kv_line('Active mode', style('MOCK VIDEO (Simulation)', BOLD, CYAN)))
            self.get_logger().info(kv_line('Video file', hl_value(self._video_path)))
            self.get_logger().info(kv_line('Video status', conn_str))

        self.get_logger().info(kv_line('Next node', f"board_node ({hl_topic(config.TOPIC_RAW_IMAGE)})"))
        self.get_logger().info(kv_line('Turn trigger', hl_topic(config.TOPIC_CAPTURE_TRIGGER)))
        self.get_logger().info(separator('-'))
        if not connected and self._camera_mode == 'ip':
            self.get_logger().warn(
                f"{badge_warn()} The IP camera is not responding yet; retrying connection in the background."
            )
        self.get_logger().info(
            f"{badge_action('READY')} Press {hl_value('[SPACE]')} in this terminal to capture the initial frame "
            f"and start the game."
        )
        self.get_logger().info(separator('='))

    def _on_timer_tick(self) -> None:
        # 1) Emit logs if the IP camera connection status changed
        while not self._status_events.empty():
            ok, detail = self._status_events.get_nowait()
            if ok:
                self.get_logger().info(f"{badge_ok('ONLINE')} IP webcam connected successfully: {detail}")
            else:
                self.get_logger().warn(f"{badge_error('OFFLINE')} IP webcam disconnected: {detail}")

        # 2) Process [SPACE] key press
        if not self._space_event.is_set():
            return
        self._space_event.clear()

        if self._awaiting_initial_space:
            if self._capture_and_publish(trigger_label='initial SPACE in terminal'):
                self._awaiting_initial_space = False
        else:
            self.get_logger().info(
                f"{badge_info()} The game loop is already active: captures are requested automatically "
                f"when player_node confirms the human turn with [SPACE]."
            )

    def _on_preview_tick(self) -> None:
        if hasattr(self._source, 'peek_frame'):
            frame, _ = self._source.peek_frame()
            if frame is not None:
                try:
                    msg = self._bridge.cv2_to_imgmsg(frame, encoding=config.IMAGE_ENCODING)
                    msg.header.stamp = self.get_clock().now().to_msg()
                    msg.header.frame_id = f'preview_{self._frame_count:04d}'
                    self._preview_pub.publish(msg)
                except Exception:
                    pass

    def _on_web_command(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            return
        cmd = str(payload.get('command', '')).strip().lower()
        if cmd in ('start_game', 'capture_frame'):
            self.get_logger().info(
                f"{badge_action('WEB DASHBOARD')} Request '{cmd}' received from the Web Dashboard."
            )
            if self._capture_and_publish(trigger_label=f'Web Dashboard ({cmd})'):
                self._awaiting_initial_space = False

    def _on_capture_trigger(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            payload = {'raw': msg.data}

        turn_num = payload.get('next_turn_index', self._frame_count + 1)
        self.get_logger().info(
            f"{badge_info('TRIGGER')} Capture request received from player_node (turn #{hl_value(turn_num)})."
        )
        if self._capture_and_publish(trigger_label=f'automatic trigger turn #{turn_num}'):
            self._awaiting_initial_space = False

    def _capture_and_publish(self, trigger_label: str) -> bool:
        frame, info = self._source.capture_frame()
        if frame is None:
            err = info.get('error', 'Image source unavailable')
            if self._camera_mode == 'ip':
                self.get_logger().error(
                    f"{badge_error()} Could not capture frame from IP WEBCAM ({self._ip_url}): {err}. "
                    'Check the connection and try again.'
                )
            else:
                self.get_logger().error(
                    f"{badge_error()} Could not capture frame from MOCK VIDEO ({self._video_path}): {err}."
                )
            return False

        self._frame_count += 1
        img_msg = self._bridge.cv2_to_imgmsg(frame, encoding=config.IMAGE_ENCODING)
        img_msg.header.stamp = self.get_clock().now().to_msg()
        img_msg.header.frame_id = f'frame_{self._frame_count:04d}'

        self._image_pub.publish(img_msg)

        cap_badge = badge_ok(f'CAPTURE #{self._frame_count:02d}')
        if self._camera_mode == 'ip':
            self.get_logger().info(
                f"{cap_badge} Mode {hl_value('IP WEBCAM')} "
                f"({info['ip_url']} | {info['width']}x{info['height']} | {trigger_label}) "
                f"-> published to {hl_topic(config.TOPIC_RAW_IMAGE)}"
            )
        else:
            self.get_logger().info(
                f"{cap_badge} Mode {hl_value('MOCK VIDEO')} "
                f"({info['video_file']}, frame {info['frame_index']}/{info['total_frames']}, "
                f"{info['width']}x{info['height']} | {trigger_label}) "
                f"-> published to {hl_topic(config.TOPIC_RAW_IMAGE)}"
            )
        return True

    def destroy_node(self) -> None:
        self._key_listener.stop()
        self._source.stop()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WebcamNode()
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
