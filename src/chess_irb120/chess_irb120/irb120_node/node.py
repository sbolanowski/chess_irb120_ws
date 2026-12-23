"""
Node 5: irb120_node (chess_irb120/irb120_node/node.py)

Responsibilities:
1. Receives the optimal move command from stockfish_node on `/chess/best_move`, including:
   - Piece to move, type, color, and height in mm.
   - ArUco marker ID corresponding to the piece to move.
   - Raw webcam pixel coordinates (u, v) of the ArUco marker center.
   - Raw webcam pixel coordinates (u, v) of the target square center.
   - Capture details (ArUco ID of the captured piece and its webcam coordinates).
2. Transforms pixel coordinates into the 3D Cartesian coordinate frame of the ABB IRB 120
   robot base (X, Y, Z in mm) via `convert_pixel_to_robot_coords`.
3. Integrates planar DLT calibration (H_cam_to_table), combined homography (H_cam_to_robot),
   and metric XYZ coordinate computation (1 or 2 motions depending on capture) to send to the Windows bridge.
4. Waits for operator keyboard confirmation [SPACE] (or Windows bridge completion) to finish the robot turn
   and hand control back to the player on `/chess/robot_move_done`.
"""

import json
import socket
import threading
from typing import Dict, List, Optional, Tuple, Union

from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from chess_irb120 import config
from chess_irb120.common.table_calibrator import TableCalibrator
from chess_irb120.common.console_style import (
    BOLD,
    GREEN,
    RED,
    badge_action,
    badge_error,
    badge_info,
    badge_ok,
    badge_wait,
    hl_move,
    hl_square,
    hl_topic,
    hl_value,
    kv_line,
    node_tag,
    separator,
    style,
    text_warn,
)
from chess_irb120.common.keyboard_utils import SpaceKeyListener


class Irb120Node(Node):
    """
    Controller and kinematic bridge for the ABB IRB 120 robot.
    Receives webcam coordinates of the ArUco marker to move and manages turn handoffs.
    """

    def __init__(self) -> None:
        super().__init__('irb120_node')
        self._pending_step: Optional[Dict] = None
        self._turn_count = 0
        self._space_event = threading.Event()

        # Table calibrator (robo_table_calib) using ArUco markers 60..63 and the IRB 120 base frame
        self._bridge = CvBridge()
        self._calibrator = TableCalibrator()

        # Projective calibration matrices and height model (configurable in the lab or synced via topic)
        self.H_cam_to_robot: Optional[np.ndarray] = self._calibrator.H_cam_to_robot
        self.plane_coeffs: Optional[Tuple[float, float, float]] = None

        self._raw_sub = self.create_subscription(
            Image,
            config.TOPIC_RAW_IMAGE,
            self._on_raw_image,
            config.QOS_DEPTH,
        )
        self._move_sub = self.create_subscription(
            String,
            config.TOPIC_BEST_MOVE,
            self._on_best_move,
            config.QOS_DEPTH,
        )
        self._calib_sub = self.create_subscription(
            String,
            config.TOPIC_TABLE_CALIBRATION,
            self._on_table_calibration,
            config.QOS_DEPTH,
        )
        self._web_cmd_sub = self.create_subscription(
            String,
            config.TOPIC_WEB_COMMAND,
            self._on_web_command,
            config.QOS_DEPTH,
        )
        self._done_pub = self.create_publisher(
            String,
            config.TOPIC_ROBOT_MOVE_DONE,
            config.QOS_DEPTH,
        )

        self._key_timer = self.create_timer(0.05, self._process_key_events)
        self._key_listener = SpaceKeyListener(
            on_space=self._space_event.set,
            logger=self.get_logger(),
        )
        self._key_listener.start()

        calib_state_str = (
            f"CALIBRATED (RMSE: {self._calibrator.calibration_rmse_mm:.2f} mm)"
            if self._calibrator.is_calibrated
            else "WAITING FOR ARUCO 60..63 OR TOPIC"
        )
        self.get_logger().info(
            f"{badge_info('READY')} {node_tag('irb120_node')} Started | "
            f"Table: {hl_value(calib_state_str)} | "
            f"Trim (.env): X={hl_value(f'{config.CALIBRATION_TRIM_X_MM:+.1f}')} mm, "
            f"Y={hl_value(f'{config.CALIBRATION_TRIM_Y_MM:+.1f}')} mm, "
            f"Z={hl_value(f'{config.CALIBRATION_TRIM_Z_MM:+.1f}')} mm | "
            f"Waiting for command on {hl_topic(config.TOPIC_BEST_MOVE)}"
        )

    @property
    def calibrator(self) -> TableCalibrator:
        return self._calibrator

    def _on_raw_image(self, msg: Image) -> None:
        """Directly updates table calibration if all 4 ArUco markers (60..63) are detected in the frame."""
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding=config.IMAGE_ENCODING)
            res = self._calibrator.calibrate_from_frame(frame)
            if res.get('success'):
                self.H_cam_to_robot = self._calibrator.H_cam_to_robot
        except Exception:
            pass

    def _on_table_calibration(self, msg: String) -> None:
        """Receives table calibration updates emitted by table_calib_node."""
        try:
            data = json.loads(msg.data) if msg.data else {}
            if data.get('is_calibrated') and data.get('h_cam_to_robot'):
                if self._calibrator.from_dict(data):
                    self.H_cam_to_robot = self._calibrator.H_cam_to_robot
                    rmse = data.get('rmse_mm', 0.0)
                    self.get_logger().info(
                        f"{badge_ok('CALIBRATION SYNCED')} {node_tag('irb120_node')} "
                        f"H_cam_to_robot matrix updated from topic (RMSE: {rmse} mm)"
                    )
        except Exception as e:
            self.get_logger().warn(f"Error processing table calibration: {e}")

    def convert_pixel_to_robot_coords(
        self,
        pixel_coords: Optional[Union[List[float], Tuple[float, float]]],
        target_z_mm: Optional[float] = None,
        piece_height_mm: float = 0.0,
    ) -> Optional[Tuple[float, float, float]]:
        """
        Projective and kinematic transformation from webcam pixel coordinates (u, v)
        to the ABB IRB 120 robot base Cartesian frame (X, Y, Z) in millimeters.

        Applies the robo_table_calib table calibration using ArUco markers 60..63
        and FlexPendant touch-probe measurements:
            1. (u, v) -> (X_T, Y_T) via H_cam_to_table (DLT)
            2. (X_T, Y_T) -> (X_B, Y_B) via T_table_to_robot (analytical SE(2) with rotation and scale)
            3. Z_B = TABLE_Z_SURFACE_MM + (piece_height_mm / 2.0) (or target_z_mm)
        """
        if pixel_coords is None:
            return None

        u = float(pixel_coords[0])
        v = float(pixel_coords[1])

        # 1. Use TableCalibrator if calibrated
        if self._calibrator.is_calibrated:
            try:
                return self._calibrator.pixel_to_robot_mm(
                    u, v,
                    target_z_mm=target_z_mm,
                    piece_height_mm=piece_height_mm,
                )
            except Exception as ex:
                self.get_logger().warn(f"Failed in pixel_to_robot_mm: {ex}")

        # 2. Backward compatibility: if H_cam_to_robot was manually assigned
        if self.H_cam_to_robot is not None:
            p_cam = np.array([u, v, 1.0], dtype=np.float64)
            p_rob = self.H_cam_to_robot @ p_cam
            if abs(p_rob[2]) > 1e-9:
                x_mm = float(p_rob[0] / p_rob[2])
                y_mm = float(p_rob[1] / p_rob[2])
                if target_z_mm is not None:
                    z_mm = float(target_z_mm)
                elif self.plane_coeffs is not None:
                    a, b, c = self.plane_coeffs
                    z_mm = float(a * x_mm + b * y_mm + c + (piece_height_mm / 2.0))
                else:
                    z_mm = float(config.TABLE_Z_SURFACE_MM + (piece_height_mm / 2.0))
                return (round(x_mm, 2), round(y_mm, 2), round(z_mm, 2))

        return None

    def _on_best_move(self, msg: String) -> None:
        try:
            data = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            data = {}

        self._pending_step = data
        if 'uci_move' not in data:
            self.get_logger().info(
                f"{badge_action()} {node_tag('irb120_node')} Robot turn received (passthrough mode). "
                f"Press {hl_value('[SPACE]')} to confirm and continue the workflow."
            )
            return

        uci_move = data['uci_move']
        motions = data.get('motions')
        if not motions or not isinstance(motions, list):
            # Backward compatibility: synthesize a 1-motion list from direct fields
            from_sq = data.get('from_square', '?')
            to_sq = data.get('to_square', '?')
            piece_type = data.get('piece_type', '')
            piece_name = data.get('piece_name', '')
            piece_h = float(data.get('piece_height_mm') or config.get_piece_height_mm(piece_type or piece_name))
            motions = [{
                'motion_index': 1,
                'motion_type': 'move',
                'action_description': f'Move {piece_name} from {from_sq} to {to_sq}',
                'piece_name': piece_name,
                'piece_type': piece_type,
                'piece_color': data.get('piece_color', ''),
                'piece_height_mm': piece_h,
                'aruco_id': data.get('aruco_id'),
                'from_square': from_sq,
                'to_square': to_sq,
                'from_raw_px': data.get('aruco_center_raw_px'),
                'to_raw_px': data.get('to_square_raw_px'),
            }]

        num_motions = len(motions)
        is_capture = bool(data.get('is_capture')) or any(m.get('motion_type') == 'eliminate' for m in motions)

        self.get_logger().info(separator('='))
        if num_motions > 1 or is_capture:
            self.get_logger().info(
                f"{badge_action('ORDER RECEIVED - CAPTURE')} {node_tag('irb120_node')} "
                f"UCI Move: {hl_move(uci_move)} | UNIFIED DTO: {hl_value(f'{num_motions} SUB-MOTIONS')}"
            )
        else:
            self.get_logger().info(
                f"{badge_action('ORDER RECEIVED')} {node_tag('irb120_node')} "
                f"UCI Move: {hl_move(uci_move)} | UNIFIED DTO: 1 SIMPLE MOTION"
            )

        for m_idx, motion in enumerate(motions, start=1):
            m_type = motion.get('motion_type', 'move')
            m_desc = motion.get('action_description', '')
            p_name = motion.get('piece_name', '')
            p_type = motion.get('piece_type', '')
            p_h_raw = motion.get('piece_height_mm')
            if p_h_raw is None:
                root_fallback = (
                    data.get('captured_piece_height_mm')
                    if m_type == 'eliminate'
                    else data.get('piece_height_mm')
                )
                p_h = float(
                    root_fallback
                    if root_fallback is not None
                    else config.get_piece_height_mm(p_type or p_name)
                )
            else:
                p_h = float(p_h_raw)
            p_h = round(p_h, 2)
            motion['piece_height_mm'] = p_h
            p_aruco = motion.get('aruco_id')
            m_from_sq = motion.get('from_square', '?')
            m_to_sq = motion.get('to_square', '?')
            from_raw = motion.get('from_raw_px')
            to_raw = motion.get('to_raw_px')

            origin_robot_xyz = self.convert_pixel_to_robot_coords(from_raw, piece_height_mm=p_h)
            if m_to_sq == 'discard':
                if hasattr(config, 'DISCARD_ZONE_XYZ_MM'):
                    target_robot_xyz = config.DISCARD_ZONE_XYZ_MM
                else:
                    target_robot_xyz = self.convert_pixel_to_robot_coords(to_raw)
            else:
                target_robot_xyz = self.convert_pixel_to_robot_coords(to_raw)

            # Enrich the sub-motion with computed Cartesian coordinates (XYZ in mm)
            motion['from_robot_xyz_mm'] = origin_robot_xyz
            motion['to_robot_xyz_mm'] = target_robot_xyz

            self.get_logger().info(separator('-'))
            if m_type == 'eliminate':
                self.get_logger().info(
                    f"{badge_wait(f'STEP {m_idx}/{num_motions}')} {style('REMOVE CAPTURED PIECE FROM THE BOARD', BOLD, RED)}"
                )
                self.get_logger().info(kv_line('Action', m_desc))
                self.get_logger().info(
                    kv_line('Captured Piece', f"{hl_value(p_name)} ({hl_value(p_type)}, Height={p_h:.1f} mm)")
                )
                p_aruco_str = str(p_aruco) if p_aruco is not None else 'N/A'
                self.get_logger().info(kv_line('ArUco Marker', f"ID {hl_value(p_aruco_str)} (piece to remove)"))

                if from_raw is not None:
                    u_orig, v_orig = from_raw[0], from_raw[1]
                    self.get_logger().info(
                        kv_line('Webcam Px Square', f"u={hl_value(f'{u_orig:.1f}')}, v={hl_value(f'{v_orig:.1f}')} px ({hl_square(m_from_sq)})")
                    )
                else:
                    self.get_logger().info(kv_line('Webcam Px Square', hl_value('N/A')))

                if to_raw is not None:
                    u_dst, v_dst = to_raw[0], to_raw[1]
                    self.get_logger().info(
                        kv_line('Webcam Px Discard', f"u={hl_value(f'{u_dst:.1f}')}, v={hl_value(f'{v_dst:.1f}')} px (discard zone)")
                    )
                else:
                    self.get_logger().info(kv_line('Webcam Px Discard', hl_value('N/A')))

                if origin_robot_xyz is not None:
                    self.get_logger().info(
                        kv_line('Robot Base Square', f"X={origin_robot_xyz[0]:.2f} mm, Y={origin_robot_xyz[1]:.2f} mm, Z={origin_robot_xyz[2]:.2f} mm")
                    )
                else:
                    self.get_logger().info(
                        kv_line('Robot Base Square', f"{text_warn('[TODO] Pending H_cam_to_robot matrix calibration')} ({hl_square(m_from_sq)})")
                    )

                if target_robot_xyz is not None:
                    self.get_logger().info(
                        kv_line('Robot Base Discard', f"X={target_robot_xyz[0]:.2f} mm, Y={target_robot_xyz[1]:.2f} mm, Z={target_robot_xyz[2]:.2f} mm (discard zone)")
                    )
                else:
                    self.get_logger().info(
                        kv_line('Robot Base Discard', f"{text_warn('[TODO] Pending H_cam_to_robot matrix calibration')} (discard zone)")
                    )

            else:
                step_badge = f'STEP {m_idx}/{num_motions}'
                self.get_logger().info(
                    f"{badge_action(step_badge)} {style('MOVE PIECE TO TARGET SQUARE', BOLD, GREEN)}"
                )
                self.get_logger().info(kv_line('Action', m_desc))
                self.get_logger().info(
                    kv_line('Piece to Move', f"{hl_value(p_name)} ({hl_value(p_type)}, Height={p_h:.1f} mm)")
                )
                p_aruco_str = str(p_aruco) if p_aruco is not None else 'N/A'
                self.get_logger().info(kv_line('ArUco Marker', f"ID {hl_value(p_aruco_str)} (piece to move)"))

                if from_raw is not None:
                    u_orig, v_orig = from_raw[0], from_raw[1]
                    self.get_logger().info(
                        kv_line('Webcam Px Origin', f"u={hl_value(f'{u_orig:.1f}')}, v={hl_value(f'{v_orig:.1f}')} px ({hl_square(m_from_sq)})")
                    )
                else:
                    self.get_logger().info(kv_line('Webcam Px Origin', hl_value('N/A')))

                if to_raw is not None:
                    u_dst, v_dst = to_raw[0], to_raw[1]
                    self.get_logger().info(
                        kv_line('Webcam Px Target', f"u={hl_value(f'{u_dst:.1f}')}, v={hl_value(f'{v_dst:.1f}')} px ({hl_square(m_to_sq)})")
                    )
                else:
                    self.get_logger().info(kv_line('Webcam Px Target', hl_value('N/A')))

                if origin_robot_xyz is not None:
                    self.get_logger().info(
                        kv_line('Robot Base Origin', f"X={origin_robot_xyz[0]:.2f} mm, Y={origin_robot_xyz[1]:.2f} mm, Z={origin_robot_xyz[2]:.2f} mm")
                    )
                else:
                    self.get_logger().info(
                        kv_line('Robot Base Origin', f"{text_warn('[TODO] Pending H_cam_to_robot matrix calibration')} ({hl_square(m_from_sq)})")
                    )

                if target_robot_xyz is not None:
                    self.get_logger().info(
                        kv_line('Robot Base Target', f"X={target_robot_xyz[0]:.2f} mm, Y={target_robot_xyz[1]:.2f} mm, Z={target_robot_xyz[2]:.2f} mm")
                    )
                else:
                    self.get_logger().info(
                        kv_line('Robot Base Target', f"{text_warn('[TODO] Pending H_cam_to_robot matrix calibration')} ({hl_square(m_to_sq)})")
                    )

        # Synchronize enriched motions into the main payload
        data['motions'] = motions
        if motions:
            # Propagate the moving piece's coordinates and height to the root level
            move_motions = [m for m in motions if m.get('motion_type', 'move') != 'eliminate']
            main_motion = move_motions[-1] if move_motions else motions[-1]
            data['from_robot_xyz_mm'] = main_motion.get('from_robot_xyz_mm')
            data['to_robot_xyz_mm'] = main_motion.get('to_robot_xyz_mm')
            data['piece_height_mm'] = main_motion.get('piece_height_mm')

            elim_motions = [m for m in motions if m.get('motion_type') == 'eliminate']
            if elim_motions:
                data['captured_piece_height_mm'] = elim_motions[0].get('piece_height_mm')

        self.get_logger().info(separator('-'))
        if getattr(config, 'WINDOWS_BRIDGE_ENABLED', True):
            host = config.resolve_windows_host_ip()
            port = getattr(config, 'WINDOWS_BRIDGE_PORT', 5005)
            moving_h = data.get('piece_height_mm')
            height_info = (
                f" | Piece height: {hl_value(f'{float(moving_h):.1f} mm')}"
                if moving_h is not None
                else ''
            )
            self.get_logger().info(
                f"{badge_action('WINDOWS BRIDGE')} Transmitting command to Windows at {hl_value(f'{host}:{port}')}{height_info}..."
            )
            threading.Thread(
                target=self._send_to_windows_worker,
                args=(dict(data),),
                daemon=True,
            ).start()
            self.get_logger().info(
                f"{badge_action('CONFIRM')} Waiting for confirmation from Windows (or press {hl_value('[SPACE]')} "
                f"in this terminal to simulate manually)."
            )
        else:
            self.get_logger().info(
                f"{badge_action('CONFIRM')} Press {hl_value('[SPACE]')} in this terminal to confirm execution and pass the turn to the player."
            )
        self.get_logger().info(separator('='))

    def _send_to_windows_worker(self, payload: Dict) -> None:
        """Worker thread that connects to the Windows host over a TCP socket,
        transmits the full motions dictionary, and waits for a 'DONE' confirmation."""
        host = config.resolve_windows_host_ip()
        port = getattr(config, 'WINDOWS_BRIDGE_PORT', 5005)
        conn_timeout = getattr(config, 'WINDOWS_BRIDGE_CONNECT_TIMEOUT_SEC', 1.0)
        exec_timeout = getattr(config, 'WINDOWS_BRIDGE_EXEC_TIMEOUT_SEC', 120.0)

        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(conn_timeout)
            sock.connect((host, port))
            sock.settimeout(exec_timeout)

            # Send the newline-delimited serialized JSON dictionary
            msg_bytes = (json.dumps(payload) + '\n').encode('utf-8')
            sock.sendall(msg_bytes)
            self.get_logger().info(
                f"{badge_ok('SENT')} {node_tag('irb120_node')} Payload transmitted to Windows ({len(msg_bytes)} bytes). "
                f"Waiting for physical execution confirmation..."
            )

            # Wait for completion response from Windows
            buffer = b''
            while b'\n' not in buffer:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buffer += chunk

            if not buffer:
                raise ConnectionResetError('Windows server closed the connection without responding.')

            resp_line = buffer.split(b'\n', 1)[0].decode('utf-8').strip()
            response = json.loads(resp_line)

            if response.get('status') == 'DONE' and response.get('success', True):
                self.get_logger().info(
                    f"{badge_ok('CONFIRMED')} {node_tag('irb120_node')} Windows confirmed execution: "
                    f"{response.get('message', 'Motions completed')}"
                )
                self._complete_robot_turn(reason='windows_bridge')
            else:
                self.get_logger().error(
                    f"{badge_error()} {node_tag('irb120_node')} Windows responded with failure: {response}"
                )

        except (ConnectionRefusedError, socket.timeout, TimeoutError, OSError) as err:
            self.get_logger().info(
                f"{badge_wait('BRIDGE DISCONNECTED')} {node_tag('irb120_node')} Could not connect to Windows "
                f"at {hl_value(f'{host}:{port}')} ({err}). "
                f"Press {hl_value('[SPACE]')} in this terminal to simulate robot completion."
            )
        except Exception as ex:
            self.get_logger().error(
                f"{badge_error()} {node_tag('irb120_node')} Error communicating with Windows: {ex}"
            )
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass

    def _complete_robot_turn(self, reason: str = 'confirmed') -> None:
        """Completes the ABB IRB 120 robot turn and publishes the notification to /chess/robot_move_done."""
        if self._pending_step is None:
            return
        pending = self._pending_step
        self._pending_step = None
        self._turn_count += 1

        out_msg = String()
        out_data = {
            'turn_index': self._turn_count,
            'source': reason,
            'uci_move': pending.get('uci_move'),
            'piece_height_mm': pending.get('piece_height_mm'),
            'from_robot_xyz_mm': pending.get('from_robot_xyz_mm'),
            'to_robot_xyz_mm': pending.get('to_robot_xyz_mm'),
            'num_motions': pending.get('num_motions', 1),
        }
        out_msg.data = json.dumps(out_data)
        self._done_pub.publish(out_msg)
        self.get_logger().info(
            f"{badge_ok()} {node_tag('irb120_node')} Move completed ({reason}, turn #{hl_value(self._turn_count)}) -> "
            f"notifying {hl_topic(config.TOPIC_ROBOT_MOVE_DONE)}"
        )

    def _on_web_command(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            return
        cmd = str(payload.get('command', '')).strip().lower()
        if cmd == 'robot_move_done':
            self.get_logger().info(
                f"{badge_action('WEB DASHBOARD')} Robot move confirmation received from Web Dashboard."
            )
            self._complete_robot_turn(reason='web_dashboard')

    def _process_key_events(self) -> None:
        if not self._space_event.is_set():
            return
        self._space_event.clear()

        if self._pending_step is None:
            self.get_logger().info(
                f"{badge_wait()} {node_tag('irb120_node')} No turn has been received from stockfish_node yet."
            )
            return

        self._complete_robot_turn(reason='manual_space')

    def destroy_node(self) -> None:
        self._key_listener.stop()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Irb120Node()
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
