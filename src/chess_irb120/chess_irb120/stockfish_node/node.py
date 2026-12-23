"""
Node 4: stockfish_node (`chess_irb120/stockfish_node/node.py`)

Core implemented features:
1. Receives the board state and active turn on `/chess/board_state`
   (by default: Player = `white`, Robot = `black`).
2. Checks whether it is the robot's turn (`turn == robot_color`). If it is the player's turn,
   it updates the internal reference and waits without moving.
3. When it is the robot's turn, it queries Stockfish for the best move, identifies the piece,
   its origin square, and its target square, executes the move by updating the internal board state,
   and publishes the command on `/chess/best_move`.
"""

import json
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from chess_irb120 import config
from chess_irb120.common.console_style import (
    BOLD,
    GREEN,
    RED,
    YELLOW,
    badge_action,
    badge_error,
    badge_info,
    badge_ok,
    badge_turn,
    badge_wait,
    format_colored_board,
    hl_move,
    hl_side,
    hl_square,
    hl_topic,
    hl_value,
    kv_line,
    node_tag,
    separator,
    style,
    text_error,
    text_ok,
)
from chess_irb120.stockfish_node.board_state import (
    MoveExecutionResult,
    apply_uci_move,
    normalize_color,
    parse_board_state_payload,
    resolve_raw_coordinates,
)
from chess_irb120.stockfish_node.engine import StockfishEngine


class StockfishNode(Node):
    """Stockfish ROS 2 node for managing the robot's turn and updating board state."""

    def __init__(self) -> None:
        super().__init__('stockfish_node')

        self.declare_parameter('robot_color', config.ROBOT_COLOR)
        self.declare_parameter('stockfish_path', config.STOCKFISH_BINARY_PATH)
        self.declare_parameter('skill_level', config.STOCKFISH_SKILL_LEVEL)
        self.declare_parameter('depth', config.STOCKFISH_DEPTH)
        self.declare_parameter('think_time_ms', config.STOCKFISH_THINK_TIME_MS)

        self.robot_color = normalize_color(str(self.get_parameter('robot_color').value))
        self.player_color = 'white' if self.robot_color == 'black' else 'black'
        sf_path = str(self.get_parameter('stockfish_path').value)
        skill = int(self.get_parameter('skill_level').value)
        depth = int(self.get_parameter('depth').value)
        think_ms = int(self.get_parameter('think_time_ms').value)

        self._engine = StockfishEngine(
            binary_path=sf_path,
            skill_level=skill,
            depth=depth,
            think_time_ms=think_ms,
        )

        self.current_fen: str = config.INITIAL_FEN
        self.current_turn: str = 'white'
        self.last_move_result: Optional[MoveExecutionResult] = None
        self._step_count = 0

        self._state_sub = self.create_subscription(
            String,
            config.TOPIC_BOARD_STATE,
            self._on_board_state,
            config.QOS_DEPTH,
        )
        self._best_move_pub = self.create_publisher(
            String,
            config.TOPIC_BEST_MOVE,
            config.QOS_DEPTH,
        )

        engine_status = (
            f"{text_ok('READY')} ({self._engine.engine_name} -> {self._engine.binary_path})"
            if self._engine.is_ready
            else f"{text_error('UNAVAILABLE')} (searched path: {sf_path})"
        )
        self.get_logger().info(separator('='))
        self.get_logger().info(f"{node_tag('stockfish_node')} {style('STOCKFISH CHESS ENGINE NODE STARTED', BOLD)}")
        self.get_logger().info(kv_line('UCI Engine', engine_status))
        self.get_logger().info(
            kv_line('Skill / Depth', f"Skill={hl_value(self._engine.skill_level)} | Depth={hl_value(self._engine.depth)}")
        )
        self.get_logger().info(
            kv_line('Assignment', f"Player = {hl_side(self.player_color)} | Robot = {hl_side(self.robot_color)}")
        )
        self.get_logger().info(
            kv_line('ROS 2 Topics', f"{hl_topic(config.TOPIC_BOARD_STATE)} -> {hl_topic(config.TOPIC_BEST_MOVE)}")
        )
        self.get_logger().info(separator('='))

    def process_board_state(self, payload: Dict[str, Any]) -> Optional[MoveExecutionResult]:
        """
        Process a board state payload:
        - If it is an empty passthrough message (without FEN/board), forward the pulse so pipeline tests do not block.
        - If it contains a board and it is NOT the robot's turn, do not move.
        - If it contains a board and it IS the robot's turn, compute the best move with Stockfish, execute it,
          update the internal board, and publish details on `/chess/best_move`.
        """
        self._step_count += 1
        parsed = parse_board_state_payload(payload)

        if parsed is None:
            out_msg = String()
            out_msg.data = json.dumps({
                'step': self._step_count,
                'frame_id': payload.get('frame_id', f'frame_{self._step_count:04d}'),
                'passthrough': True,
            })
            self._best_move_pub.publish(out_msg)
            self.get_logger().info(
                f"{badge_info('PASS')} {node_tag('stockfish_node')} Step #{hl_value(self._step_count)} "
                f"without FEN state (passthrough mode) -> forwarded to {hl_topic(config.TOPIC_BEST_MOVE)}"
            )
            return None

        fen_in, turn_color = parsed
        self.current_fen = fen_in
        self.current_turn = turn_color

        if turn_color != self.robot_color:
            self.get_logger().info(
                f"{badge_wait()} {node_tag('stockfish_node')} State received | "
                f"Current turn: {hl_side(turn_color)} (player). "
                f"Robot plays {hl_side(self.robot_color)} -> waiting."
            )
            return None

        self.get_logger().info(
            f"{badge_turn('ROBOT TURN')} {node_tag('stockfish_node')} Turn {hl_side(self.robot_color)} | "
            f"Input FEN: {hl_value(fen_in)}"
        )

        best_uci = self._engine.get_best_move(fen_in)
        if not best_uci:
            self.get_logger().error(
                f"{badge_error()} {node_tag('stockfish_node')} Stockfish did not return a valid move "
                "(engine unreachable or game over)."
            )
            return None

        result = apply_uci_move(fen_in, best_uci)
        self.current_fen = result.fen_after
        self.current_turn = result.turn_after
        self.last_move_result = result

        # 1. Locate the piece to move on the board (origin square)
        from_sq = result.from_square
        to_sq = result.to_square

        b2i: Optional[np.ndarray] = None
        if 'board_to_image' in payload:
            try:
                b2i = np.asarray(payload['board_to_image'], dtype=float)
            except Exception:
                b2i = None

        square_centers_raw = payload.get('square_centers_raw_px', {})
        square_centers_rect = payload.get('square_centers_rectified_px', {})

        squares_info: Dict[str, Any] = payload.get('squares', {})
        moving_piece_data = squares_info.get(from_sq, {})

        aruco_id: Optional[int] = moving_piece_data.get('aruco_id')
        aruco_center_rectified_px = moving_piece_data.get('center_px')
        from_square_raw_px = moving_piece_data.get('square_center_raw_px') or square_centers_raw.get(from_sq)

        # Resolve coordinates in the ORIGINAL camera image (for TableCalibrator)
        aruco_center_raw_px = resolve_raw_coordinates(
            moving_piece_data,
            from_sq,
            square_centers_raw,
            board_to_image=b2i,
        )

        piece_height_mm = float(
            moving_piece_data.get('height_mm')
            or config.get_piece_height_mm(result.piece_type)
        )

        # Fallback search in the marker list if not present in squares
        if aruco_id is None and 'aruco_detection' in payload:
            for marker_info in payload['aruco_detection'].get('markers', []):
                if marker_info.get('square') == from_sq:
                    aruco_id = marker_info.get('aruco_id')
                    if aruco_center_raw_px is None:
                        aruco_center_raw_px = resolve_raw_coordinates(
                            marker_info,
                            from_sq,
                            square_centers_raw,
                            board_to_image=b2i,
                        )
                    aruco_center_rectified_px = marker_info.get('center_px')
                    break

        # Fallback to aruco_pieces_config.json catalog if no ID has been matched yet
        if aruco_id is None:
            try:
                from chess_irb120.aruco_node.piece_mapper import ArucoPieceMapper
                mapper = ArucoPieceMapper()
                for p_id, spec in mapper.pieces_by_id.items():
                    if spec.color.lower() == result.piece_color.lower() and spec.piece_type.upper() == result.piece_type.upper():
                        if spec.start_square == from_sq:
                            aruco_id = p_id
                            break
            except Exception:
                pass

        # 2. Locate original webcam and rectified coordinates of the target square
        to_square_raw_px = square_centers_raw.get(to_sq)
        if to_square_raw_px is None and b2i is not None and to_sq:
            try:
                c_idx = 'abcdefgh'.index(to_sq[0].lower())
                r_idx = 8 - int(to_sq[1])
                pt_h = np.array([c_idx + 0.5, r_idx + 0.5, 1.0], dtype=float)
                mapped = b2i @ pt_h
                to_square_raw_px = [round(float(mapped[0] / mapped[2]), 2), round(float(mapped[1] / mapped[2]), 2)]
            except Exception:
                pass

        to_square_rectified_px = square_centers_rect.get(to_sq)
        if to_square_rectified_px is None:
            try:
                c_idx = 'abcdefgh'.index(to_sq[0].lower())
                r_idx = 8 - int(to_sq[1])
                to_square_rectified_px = [round(c_idx * 100.0 + 50.0, 1), round(r_idx * 100.0 + 50.0, 1)]
            except Exception:
                to_square_rectified_px = None

        # 3. Captured piece information if applicable
        captured_sq: Optional[str] = None
        captured_aruco_id: Optional[int] = None
        captured_raw_px: Optional[list] = None
        captured_rect_px: Optional[list] = None
        captured_height_mm: Optional[float] = None
        if result.is_capture:
            captured_sq = result.captured_square or to_sq
            captured_piece_data = squares_info.get(captured_sq, {})
            captured_aruco_id = captured_piece_data.get('aruco_id')
            captured_raw_px = resolve_raw_coordinates(
                captured_piece_data,
                captured_sq,
                square_centers_raw,
                board_to_image=b2i,
            )
            captured_rect_px = captured_piece_data.get('center_px')
            captured_height_mm = (
                float(captured_piece_data.get('height_mm'))
                if captured_piece_data.get('height_mm') is not None
                else (config.get_piece_height_mm(result.captured_piece) if result.captured_piece else 133.0)
            )

            # Fallback search in ArUco markers
            if captured_aruco_id is None and 'aruco_detection' in payload:
                for marker_info in payload['aruco_detection'].get('markers', []):
                    if marker_info.get('square') == captured_sq:
                        captured_aruco_id = marker_info.get('aruco_id')
                        if captured_raw_px is None:
                            captured_raw_px = resolve_raw_coordinates(
                                marker_info,
                                captured_sq,
                                square_centers_raw,
                                board_to_image=b2i,
                            )
                        if captured_rect_px is None:
                            captured_rect_px = marker_info.get('center_px')
                        break

            # Fallback to aruco_pieces_config.json catalog
            if captured_aruco_id is None and result.captured_piece:
                try:
                    from chess_irb120.aruco_node.piece_mapper import ArucoPieceMapper
                    mapper = ArucoPieceMapper()
                    cap_color = 'white' if result.captured_piece.isupper() else 'black'
                    for p_id, spec in mapper.pieces_by_id.items():
                        if spec.color.lower() == cap_color and spec.piece_type.upper() == result.captured_piece.upper():
                            if spec.start_square == captured_sq:
                                captured_aruco_id = p_id
                                break
                except Exception:
                    pass

        # 4. Build unified DTO with 1 or 2 motions (removal + move)
        discard_raw_px = list(getattr(config, 'DISCARD_ZONE_RAW_PX', (120.0, 120.0)))
        discard_rect_px = list(getattr(config, 'DISCARD_ZONE_RECTIFIED_PX', (-100.0, -100.0)))

        motions = []
        if result.is_capture:
            # Motion 1: Remove the captured opponent piece off the board to the discard zone
            motions.append({
                'motion_index': 1,
                'motion_type': 'eliminate',
                'action_description': (
                    f"Remove captured piece {result.captured_piece_name} ({captured_sq}) "
                    f"from the board to the discard zone"
                ),
                'piece_name': result.captured_piece_name or 'Captured Piece',
                'piece_type': result.captured_piece.upper() if result.captured_piece else '',
                'piece_color': 'white' if (result.captured_piece and result.captured_piece.isupper()) else 'black',
                'piece_height_mm': captured_height_mm or 133.0,
                'aruco_id': captured_aruco_id,
                'from_square': captured_sq,
                'to_square': 'discard',
                'from_raw_px': captured_raw_px,
                'to_raw_px': discard_raw_px,
                'from_rectified_px': captured_rect_px,
                'to_rectified_px': discard_rect_px,
            })
            # Motion 2: Move the attacking piece to the vacated target square
            motions.append({
                'motion_index': 2,
                'motion_type': 'move',
                'action_description': (
                    f"Move own piece {result.piece_name} from {result.from_square} to {result.to_square}"
                ),
                'piece_name': result.piece_name,
                'piece_type': result.piece_type,
                'piece_color': result.piece_color,
                'piece_height_mm': piece_height_mm,
                'aruco_id': aruco_id,
                'from_square': result.from_square,
                'to_square': result.to_square,
                'from_raw_px': aruco_center_raw_px,
                'to_raw_px': to_square_raw_px,
                'from_rectified_px': aruco_center_rectified_px,
                'to_rectified_px': to_square_rectified_px,
            })
        else:
            # Simple motion: Move own piece to the empty target square
            motions.append({
                'motion_index': 1,
                'motion_type': 'move',
                'action_description': (
                    f"Move own piece {result.piece_name} from {result.from_square} to {result.to_square}"
                ),
                'piece_name': result.piece_name,
                'piece_type': result.piece_type,
                'piece_color': result.piece_color,
                'piece_height_mm': piece_height_mm,
                'aruco_id': aruco_id,
                'from_square': result.from_square,
                'to_square': result.to_square,
                'from_raw_px': aruco_center_raw_px,
                'to_raw_px': to_square_raw_px,
                'from_rectified_px': aruco_center_rectified_px,
                'to_rectified_px': to_square_rectified_px,
            })

        capture_note = (
            style(f' | CAPTURE: {result.captured_piece_name} [{result.captured_piece}]', BOLD, RED)
            if result.is_capture
            else ''
        )
        promo_note = (
            style(f' | PROMOTION: {result.promotion}', BOLD, YELLOW)
            if result.promotion
            else ''
        )
        colored_board = format_colored_board(
            result.board_state,
            from_sq=result.from_square,
            to_sq=result.to_square,
        )

        self.get_logger().info(separator('-'))
        self.get_logger().info(
            f"{badge_ok('BEST MOVE')} {node_tag('stockfish_node')} Move executed: "
            f"{hl_move(result.uci_move)}{capture_note}{promo_note}"
        )
        self.get_logger().info(
            kv_line('Piece', f"{hl_value(result.piece_name)} ({hl_side(result.piece_color)}, FEN='{result.piece_symbol}', h={piece_height_mm:.1f}mm)")
        )
        aruco_str = f"ID {hl_value(aruco_id)}" if aruco_id is not None else hl_value('N/A')
        self.get_logger().info(kv_line('ArUco Marker', aruco_str))
        if aruco_center_raw_px is not None:
            self.get_logger().info(
                kv_line('Webcam ArUco Pixel', f"u={hl_value(f'{aruco_center_raw_px[0]:.1f}')}, v={hl_value(f'{aruco_center_raw_px[1]:.1f}')} px")
            )
        if to_square_raw_px is not None:
            self.get_logger().info(
                kv_line('Webcam Target Pixel', f"u={hl_value(f'{to_square_raw_px[0]:.1f}')}, v={hl_value(f'{to_square_raw_px[1]:.1f}')} px ({hl_square(to_sq)})")
            )
        self.get_logger().info(kv_line('Origin Square', hl_square(result.from_square)))
        self.get_logger().info(kv_line('Target Square', hl_square(result.to_square)))
        self.get_logger().info(kv_line('Updated FEN', hl_value(result.fen_after)))
        self.get_logger().info(kv_line('Next Turn', f"{hl_side(result.turn_after)} (player)"))

        if result.is_capture:
            cap_id_str = str(captured_aruco_id) if captured_aruco_id is not None else 'N/A'
            self.get_logger().info(
                f"{badge_action('CAPTURE SEQUENCE')} {node_tag('stockfish_node')} "
                f"Generated 2-motion sequence in unified DTO:"
            )
            self.get_logger().info(
                f"  {style('[STEP 1/2: REMOVE]', BOLD, RED)} {result.captured_piece_name} "
                f"(ArUco ID {hl_value(cap_id_str)}) from {hl_square(captured_sq or to_sq)} -> DISCARD ZONE"
            )
            self.get_logger().info(
                f"  {style('[STEP 2/2: MOVE]', BOLD, GREEN)} {result.piece_name} "
                f"(ArUco ID {hl_value(aruco_str)}) from {hl_square(result.from_square)} -> {hl_square(result.to_square)}"
            )

        self.get_logger().info('\n' + colored_board)
        self.get_logger().info(separator('-'))

        move_payload = {
            'step': self._step_count,
            'frame_id': payload.get('frame_id', f'frame_{self._step_count:04d}'),
            'uci_move': result.uci_move,
            'num_motions': len(motions),
            'motions': motions,
            'from_square': result.from_square,
            'to_square': result.to_square,
            'captured_square': captured_sq,
            'piece_symbol': result.piece_symbol,
            'piece_type': result.piece_type,
            'piece_color': result.piece_color,
            'piece_name': result.piece_name,
            'piece_height_mm': piece_height_mm,
            'aruco_id': aruco_id,
            'aruco_center_raw_px': aruco_center_raw_px,
            'aruco_center_rectified_px': aruco_center_rectified_px,
            'from_square_raw_px': from_square_raw_px,
            'to_square_raw_px': to_square_raw_px,
            'to_square_rectified_px': to_square_rectified_px,
            'is_capture': result.is_capture,
            'captured_piece': result.captured_piece,
            'captured_piece_name': result.captured_piece_name,
            'captured_piece_height_mm': captured_height_mm,
            'captured_aruco_id': captured_aruco_id,
            'captured_raw_px': captured_raw_px,
            'promotion': result.promotion,
            'is_castling': result.is_castling,
            'fen_before': result.fen_before,
            'fen_after': result.fen_after,
            'turn_before': result.turn_before,
            'turn_after': result.turn_after,
            'board_state': result.board_state,
        }
        out_msg = String()
        out_msg.data = json.dumps(move_payload)
        self._best_move_pub.publish(out_msg)
        return result

    def _on_board_state(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            self.get_logger().error(
                f"{badge_error()} {node_tag('stockfish_node')} Invalid JSON on "
                f"{hl_topic(config.TOPIC_BOARD_STATE)}: {msg.data}"
            )
            return

        try:
            self.process_board_state(payload)
        except Exception as exc:
            self.get_logger().error(
                f"{badge_error()} {node_tag('stockfish_node')} Error processing board state: {exc}"
            )

    def destroy_node(self) -> None:
        self._engine.close()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StockfishNode()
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
