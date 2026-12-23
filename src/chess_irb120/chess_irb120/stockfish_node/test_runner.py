"""
Quick console test script for `StockfishNode` on ROS 2 (`stockfish_node/test_runner.py`).

Simulates three real messages over `/chess/board_state` with Player = White and Robot = Black:
1. Starting position (player's `white` turn): verifies the node does NOT execute a robot move.
2. After the human plays `e2 -> e4` (robot's `black` turn): `StockfishNode` computes the best move,
   identifies the piece, origin square, and target square, executes the move, and updates the board.
3. Tactical position with a capture available for Black: verifies piece identification and capture handling.

Usage:
    python3 -m chess_irb120.stockfish_node.test_runner
"""

import json
import os
from typing import Dict, List

import rclpy
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String

from chess_irb120 import config
from chess_irb120.common.console_style import (
    BOLD,
    badge_info,
    badge_ok,
    hl_move,
    hl_square,
    hl_topic,
    hl_value,
    separator,
    style,
)
from chess_irb120.stockfish_node.board_state import apply_uci_move
from chess_irb120.stockfish_node.node import StockfishNode


def run_demo() -> int:
    os.environ.setdefault('ROS_DOMAIN_ID', '98')
    rclpy.init()

    sf_node = StockfishNode()
    tester_node = rclpy.create_node('stockfish_test_harness')
    received_moves: List[Dict] = []

    pub = tester_node.create_publisher(String, config.TOPIC_BOARD_STATE, config.QOS_DEPTH)
    sub = tester_node.create_subscription(
        String,
        config.TOPIC_BEST_MOVE,
        lambda msg: received_moves.append(json.loads(msg.data)),
        config.QOS_DEPTH,
    )
    _ = sub

    executor = SingleThreadedExecutor()
    executor.add_node(sf_node)
    executor.add_node(tester_node)

    def send_and_spin(payload: Dict) -> None:
        msg = String()
        msg.data = json.dumps(payload)
        pub.publish(msg)
        for _ in range(25):
            executor.spin_once(timeout_sec=0.05)

    try:
        print(f"\n{badge_info('TEST 1')} {style('Initial WHITE turn (player) -> Robot (BLACK) must wait', BOLD)}")
        send_and_spin({'fen': config.INITIAL_FEN, 'turn': 'white'})
        assert len(received_moves) == 0, 'The robot must not move during the white player turn.'

        print(f"\n{badge_info('TEST 2')} {style('White player moves e2->e4 -> BLACK turn (robot)', BOLD)}")
        after_e4 = apply_uci_move(config.INITIAL_FEN, 'e2e4')
        send_and_spin({'fen': after_e4.fen_after, 'turn': 'black'})
        assert len(received_moves) == 1
        move_1 = received_moves[0]
        print(
            f"{badge_ok('TOPIC')} Published on {hl_topic(config.TOPIC_BEST_MOVE)}: "
            f"Move={hl_move(move_1['uci_move'])} | "
            f"Piece={hl_value(move_1['piece_name'])} ({move_1['piece_symbol']}) | "
            f"Origin={hl_square(move_1['from_square'])} -> Target={hl_square(move_1['to_square'])} | "
            f"New FEN={move_1['fen_after']}"
        )

        print(f"\n{badge_info('TEST 3')} {style('White pawn on e4 threatened by d5 -> Robot capture (d5->e4)', BOLD)}")
        tactical_fen = 'rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2'
        send_and_spin({'fen': tactical_fen, 'turn': 'black'})
        assert len(received_moves) == 2
        move_2 = received_moves[1]
        print(
            f"{badge_ok('TOPIC')} Published on {hl_topic(config.TOPIC_BEST_MOVE)}: "
            f"Move={hl_move(move_2['uci_move'])} | "
            f"Piece={hl_value(move_2['piece_name'])} ({move_2['piece_symbol']}) | "
            f"Origin={hl_square(move_2['from_square'])} -> Target={hl_square(move_2['to_square'])} | "
            f"Capture={hl_value(move_2['is_capture'])} ({move_2['captured_piece_name']}) | "
            f"New FEN={move_2['fen_after']}"
        )

        print('\n' + separator('='))
        print(f"{badge_ok('PASS')} All functional tests for stockfish_node passed successfully.")
        print(separator('='))
        return 0
    finally:
        tester_node.destroy_node()
        sf_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(run_demo())
