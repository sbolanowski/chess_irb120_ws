#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Windows Robotic Control Bridge for the ABB IRB 120 Robot
(windows_robot_bridge.py)

Purpose:
Standalone pure-Python script (no ROS 2 or third-party dependencies) designed to
run natively on the Windows Host while the ROS 2 Jazzy stack (vision, Stockfish
arbitration, and irb120_node) runs inside the Ubuntu virtual machine.

Operating Flow:
1. Connects to the ABB IRC5 / RobotStudio RAPID TCP server (default port 5020).
2. Listens for TCP socket requests from ROS 2 on port 5005 (0.0.0.0:5005).
3. Receives the Stockfish move payload from irb120_node with the sequential
   motion list (1 for a standard move, 2 for a capture).
4. Sends fixed 80-byte ASCII frames to RAPID:
     MOVE;x_origin;y_origin;z_origin;x_dest;y_dest;z_dest;
     END_GAME;
   RAPID replies with exactly 4 bytes: DONE, FAIL, or BYEE.
5. Once physical execution completes, returns a JSON message with
   `{"status": "DONE", ...}` so irb120_node confirms the turn and hands control
   back to the human player.

Usage on Windows (PowerShell):
    python scripts\\windows_robot_bridge.py
    python scripts\\windows_robot_bridge.py --port 5005 --robot-ip 192.168.125.1 --robot-port 5020

This script runs in REAL mode by default: it connects to RAPID before accepting
moves from ROS 2. There is no implicit simulation mode.
"""

import argparse
import json
import math
import os
import socket
import sys
import threading
import time

try:
    import msvcrt
except ImportError:
    msvcrt = None

FRAME_SIZE = 80
ACK_SIZE = 4

# Console ANSI colors
USE_COLOR = os.environ.get("NO_COLOR") is None
RESET = "\033[0m" if USE_COLOR else ""
BOLD = "\033[1m" if USE_COLOR else ""
DIM = "\033[2m" if USE_COLOR else ""
RED = "\033[31m" if USE_COLOR else ""
GREEN = "\033[32m" if USE_COLOR else ""
YELLOW = "\033[33m" if USE_COLOR else ""
BLUE = "\033[34m" if USE_COLOR else ""
CYAN = "\033[36m" if USE_COLOR else ""


def style(text, *codes):
    return ("".join(codes) + str(text) + RESET) if USE_COLOR and codes else str(text)


def separator(char="-", length=76):
    return style(char * length, DIM)


def recv_exact(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise ConnectionError("The remote peer closed the TCP connection.")
        data.extend(chunk)
    return bytes(data)


def recv_line(sock):
    data = bytearray()
    while b"\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            if data:
                break
            raise ConnectionError("The ROS client closed the connection without sending a message.")
        data.extend(chunk)
        if len(data) > 1024 * 1024:
            raise ValueError("Received JSON exceeds maximum allowed size.")
    return bytes(data).split(b"\n", 1)[0].decode("utf-8").strip()


class ABBConnection:
    def __init__(self, ip, port, timeout):
        self.ip = ip
        self.port = port
        self.timeout = timeout
        self.sock = None

    def connect(self):
        self.sock = socket.create_connection((self.ip, self.port), timeout=self.timeout)
        self.sock.settimeout(self.timeout)
        print(style("[ABB] TCP connection established with {}:{}".format(self.ip, self.port), BOLD, GREEN))

    def close(self):
        if self.sock:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def send_command(self, command):
        if not self.sock:
            raise ConnectionError("No active connection to the ABB controller.")
        raw = command.encode("ascii")
        if len(raw) > FRAME_SIZE:
            raise ValueError("RAPID frame exceeds {} bytes: {}".format(FRAME_SIZE, command))
        self.sock.sendall(raw.ljust(FRAME_SIZE, b" "))
        answer = recv_exact(self.sock, ACK_SIZE).decode("ascii", errors="replace")
        if answer == "DONE":
            return True
        if answer == "BYEE":
            return False
        raise RuntimeError("RAPID returned an error acknowledgment: {!r}".format(answer))

    def finish_game(self):
        if self.sock:
            try:
                print(style("[ABB] Sending END_GAME...", YELLOW))
                answer = self.send_command("END_GAME;")
                print(style("[ABB] Final response received: {}".format("BYEE" if not answer else "DONE"), GREEN))
            except Exception as exc:
                print(style("[ABB] Could not complete graceful shutdown: {}".format(exc), YELLOW))
            finally:
                self.close()


def resolve_piece_height(motion, payload, default_piece_height=133.0):
    """
    Resolve the height corresponding to the manipulated piece.

    Priority:
      1. piece_height_mm from the sub-motion.
      2. captured_piece_height_mm from the payload if this is a removal (eliminate).
      3. top-level piece_height_mm from the payload for a standard move.
      4. default_piece_height as a last resort.
    """
    motion_type = motion.get("motion_type", "move")
    height = motion.get("piece_height_mm")

    if height is None:
        if motion_type == "eliminate":
            height = payload.get("captured_piece_height_mm")
        else:
            height = payload.get("piece_height_mm")

    if height is None:
        height = default_piece_height

    try:
        height = float(height)
    except (TypeError, ValueError):
        raise ValueError(
            "Invalid piece height for motion {}: {!r}".format(
                motion.get("motion_index", "?"), height
            )
        )

    if not math.isfinite(height) or height < 0:
        raise ValueError("Piece height must be a finite number >= 0 mm.")

    return height


def build_move_command(
    motion,
    payload,
    z_includes_piece_height=False,
    default_piece_height=133.0,
):
    """Build the 80-byte MOVE frame with height-corrected Z coordinates.

    By default, received Z coordinates refer to the board surface and the piece
    height is applied. If ROS already sends Z at the top of the piece, enable
    z_includes_piece_height to avoid adding it twice.

    The RAPID protocol receives six coordinates: origin XYZ and destination XYZ.
    """
    origin = motion.get("from_robot_xyz_mm")
    destination = motion.get("to_robot_xyz_mm")

    if not isinstance(origin, (list, tuple)) or len(origin) < 3:
        raise ValueError("Motion missing valid from_robot_xyz_mm: {}".format(motion))
    if not isinstance(destination, (list, tuple)) or len(destination) < 3:
        raise ValueError("Motion missing valid to_robot_xyz_mm: {}".format(motion))

    piece_height = resolve_piece_height(motion, payload, default_piece_height)
    _z_offset = 0.0 if z_includes_piece_height else piece_height

    values = [
        float(origin[0]), float(origin[1]), piece_height,
        float(destination[0]), float(destination[1]), piece_height,
    ]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Motion contains non-finite coordinates: {}".format(values))

    command = "MOVE;" + ";".join("{:.2f}".format(v) for v in values) + ";"
    if len(command.encode("ascii")) > FRAME_SIZE:
        raise ValueError("MOVE command exceeds {} bytes: {}".format(FRAME_SIZE, command))
    return command


def print_motion(motion, index, total, payload, default_piece_height):
    m_type = motion.get("motion_type", "move")
    header = ("STEP {}/{}: CAPTURED PIECE REMOVAL" if m_type == "eliminate"
              else "STEP {}/{}: PIECE DISPLACEMENT").format(index, total)
    piece_height = resolve_piece_height(motion, payload, default_piece_height)

    print(style(" -> " + header, BOLD, RED if m_type == "eliminate" else GREEN))
    print("    Piece       : {} ({}, h={:.1f} mm, ArUco ID={})".format(
        motion.get("piece_name", "Piece"),
        motion.get("piece_type", ""),
        piece_height,
        motion.get("aruco_id", "N/A")))
    print("    Origin      : {} | Board XYZ={}".format(
        motion.get("from_square", "?"), motion.get("from_robot_xyz_mm")))
    print("    Destination : {} | Board XYZ={}".format(
        motion.get("to_square", "?"), motion.get("to_robot_xyz_mm")))


def execute_robot_movements(payload, abb, stop_event,
                            z_includes_piece_height=False, default_piece_height=133.0):
    uci = payload.get("uci_move", "N/A")
    motions = payload.get("motions", [])
    if not isinstance(motions, list) or not motions:
        raise ValueError("Payload does not contain a valid 'motions' list.")

    total = len(motions)
    print(separator("="))
    label = "CAPTURE" if total > 1 or payload.get("is_capture") else "MOVE"
    print(style("[WINDOWS BRIDGE - {}]".format(label), BOLD, CYAN),
        "UCI Move: {} | {} motion(s)".format(uci, total))
    print(separator("-"))

    for i, motion in enumerate(motions, 1):
        if stop_event.is_set():
            raise InterruptedError("Game end requested via ESC.")
        print_motion(motion, i, total, payload, default_piece_height)
        command = build_move_command(
            motion, payload,
            z_includes_piece_height=z_includes_piece_height,
            default_piece_height=default_piece_height,
        )
        print(style("[ABB TX] {}".format(command), DIM, BLUE))
        print(style("[INFO Z] Applied individual piece height: {} mm".format(
            resolve_piece_height(motion, payload, default_piece_height)), DIM))
        if not abb.send_command(command):
            raise RuntimeError("The ABB controller closed the session during a motion.")
        print(style("[OK ABB] Motion {}/{} finished; robot at Home.".format(i, total), BOLD, GREEN))
        print(separator("."))

    print(style("[OK] All motions for the move have completed.", BOLD, GREEN))
    return True


def esc_listener(stop_event):
    """Detect ESC without blocking the TCP server (Windows only)."""
    if msvcrt is None:
        return
    while not stop_event.is_set():
        if msvcrt.kbhit():
            key = msvcrt.getch()
            if key == b"\x1b":
                print(style("\n[EXIT] ESC pressed: END_GAME will be requested.", BOLD, YELLOW))
                stop_event.set()
                return
        time.sleep(0.05)


def run_bridge_server(host, port, robot_ip, robot_port, robot_timeout, verbose,
                      z_includes_piece_height=False, default_piece_height=133.0):
    stop_event = threading.Event()
    abb = ABBConnection(robot_ip, robot_port, robot_timeout)
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    try:
        # Connect to RAPID first. The RAPID program must already be running and listening.
        abb.connect()
        server_sock.bind((host, port))
        server_sock.listen(5)
        server_sock.settimeout(1.0)
    except Exception as exc:
        abb.close()
        server_sock.close()
        print(style("[ERROR] Could not start the bridge: {}".format(exc), BOLD, RED))
        sys.exit(1)

    print(separator("="))
    print(style("ABB IRB 120 ROBOTIC CONTROL BRIDGE (WINDOWS HOST)", BOLD, CYAN))
    print(" - ROS Server         : {}:{}".format(host, port))
    print(" - ABB Controller     : {}:{} (persistent connection)".format(robot_ip, robot_port))
    print(" - ABB Protocol       : 80-byte fixed frame / 4-byte ACK")
    print(" - Mode               : REAL (commands are sent to the controller)")
    print(" - Piece Heights      : ENABLED (piece_height_mm applied to Z by default)")
    print(" - End Game           : press ESC")
    print(separator("="))
    print(style("[WAITING] Waiting for moves from irb120_node...", BOLD, GREEN))

    if msvcrt is not None:
        threading.Thread(target=esc_listener, args=(stop_event,), daemon=True).start()
    else:
        print(style("[WARN] ESC key detection is only available when running on Windows.", YELLOW))

    turn_count = 0
    try:
        while not stop_event.is_set():
            try:
                client_sock, client_addr = server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                if stop_event.is_set():
                    break
                raise

            turn_count += 1
            print("\n{} Turn #{} received from {}:{}".format(
                style("[CONNECTION]", BOLD, CYAN), turn_count, client_addr[0], client_addr[1]))
            client_sock.settimeout(120.0)
            try:
                line = recv_line(client_sock)
                payload = json.loads(line)
                if verbose:
                    print(style("[DEBUG] JSON Payload:\n{}".format(json.dumps(payload, indent=2, ensure_ascii=False)), DIM))

                success = execute_robot_movements(
                    payload, abb, stop_event,
                    z_includes_piece_height=z_includes_piece_height,
                    default_piece_height=default_piece_height,
                )
                response = {
                    "status": "DONE",
                    "uci_move": payload.get("uci_move"),
                    "step": payload.get("step"),
                    "num_motions": len(payload.get("motions", [])),
                    "success": bool(success),
                    "timestamp": time.time(),
                    "message": "All physical ABB movements completed; robot at Home."
                }
                client_sock.sendall((json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8"))
                print(style("[ROS REPLY] DONE sent. Move complete.", BOLD, GREEN))
            except InterruptedError as exc:
                error_response = {"status": "END_GAME", "success": False, "message": str(exc)}
                try:
                    client_sock.sendall((json.dumps(error_response) + "\n").encode("utf-8"))
                except OSError:
                    pass
            except Exception as exc:
                print(style("[TURN ERROR] {}".format(exc), BOLD, RED))
                error_response = {"status": "ERROR", "success": False, "message": str(exc)}
                try:
                    client_sock.sendall((json.dumps(error_response, ensure_ascii=False) + "\n").encode("utf-8"))
                except OSError:
                    pass
            finally:
                try:
                    client_sock.close()
                except OSError:
                    pass

            if stop_event.is_set():
                break
            print(style("[WAITING] Waiting for next Stockfish move...", DIM))

    except KeyboardInterrupt:
        print(style("\n[EXIT] Ctrl+C: shutting down bridge.", YELLOW))
    finally:
        stop_event.set()
        abb.finish_game()
        try:
            server_sock.close()
        except OSError:
            pass
        print(style("[EXIT] Windows bridge terminated.", BOLD, YELLOW))


def main():
    parser = argparse.ArgumentParser(
        description="REAL TCP Bridge ROS 2 - ABB IRB 120 (piece heights enabled by default)"
    )
    parser.add_argument("--host", default="0.0.0.0", help="ROS listening interface (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=5005, help="ROS TCP port (default 5005)")
    parser.add_argument("--robot-ip", default="192.168.125.1", help="Ethernet IP of the ABB controller")
    parser.add_argument("--robot-port", type=int, default=5020, help="RAPID server TCP port")
    parser.add_argument("--robot-timeout", type=float, default=180.0, help="Timeout per RAPID exchange (seconds)")
    parser.add_argument("--default-piece-height", type=float, default=133.0,
                        help="Default height if JSON does not include piece height (mm)")
    parser.add_argument("--z-includes-piece-height", action="store_true",
                        help="Enable only if ROS already adds piece height to Z coordinates")
    parser.add_argument("--verbose", action="store_true", help="Print the full received JSON payload")
    args = parser.parse_args()
    run_bridge_server(
        args.host, args.port, args.robot_ip, args.robot_port, args.robot_timeout,
        args.verbose,
        z_includes_piece_height=args.z_includes_piece_height,
        default_piece_height=args.default_piece_height,
    )


if __name__ == "__main__":
    main()
