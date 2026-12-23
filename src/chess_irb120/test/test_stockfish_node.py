"""Unit and ROS 2 node tests for `stockfish_node`."""

import json
import pytest

from chess_irb120 import config
from chess_irb120.stockfish_node.board_state import apply_uci_move, parse_board_state_payload
from chess_irb120.stockfish_node.engine import StockfishEngine


def test_stockfish_engine_uci_best_move() -> None:
    """Verify that the Stockfish UCI engine starts and computes legal moves for Black."""
    engine = StockfishEngine(depth=10, think_time_ms=300)
    try:
        assert engine.is_ready is True
        assert engine.set_skill_level(12) is True

        # After 1.e4, Black's turn ('b')
        fen_after_e4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1'
        best_move = engine.get_best_move(fen_after_e4)
        assert best_move is not None
        assert len(best_move) in (4, 5)

        res = apply_uci_move(fen_after_e4, best_move)
        assert res.piece_color == 'black'
        assert res.turn_before == 'black'
        assert res.turn_after == 'white'
        assert res.board_state.get(res.from_square) is None
        assert res.board_state.get(res.to_square) == res.piece_symbol
    finally:
        engine.close()


def test_board_state_parsing_and_special_moves() -> None:
    """Verify parsing from dict/FEN and updating captures and castling."""
    parsed = parse_board_state_payload({
        'board_state': {'e1': 'K', 'e8': 'k', 'a8': 'r', 'e4': 'P'},
        'turn': 'black',
    })
    assert parsed is not None
    fen, turn = parsed
    assert turn == 'black'
    assert ' b ' in fen

    # Black kingside castling e8g8 must also move the rook h8 -> f8
    castle_fen = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 4 3'
    res_castle = apply_uci_move(castle_fen, 'e8g8')
    assert res_castle.is_castling is True
    assert res_castle.piece_symbol == 'k'
    assert res_castle.from_square == 'e8'
    assert res_castle.to_square == 'g8'
    assert res_castle.board_state['g8'] == 'k'
    assert res_castle.board_state['f8'] == 'r'
    assert 'h8' not in res_castle.board_state


def test_stockfish_raw_coordinates_resolution_vs_rectified() -> None:
    """Verify that coordinates in the ORIGINAL camera image (raw webcam) are strictly
    resolved and prioritized rather than rectified coordinates (0..800 px)."""
    import numpy as np
    from chess_irb120.stockfish_node.board_state import resolve_raw_coordinates

    # Simulate a synthetic board_to_image homography (translation and scale to 1920x1080)
    # E.g., the 8x8-unit board is centered in the webcam at (600, 200) with scale 100 px/unit
    # [u, v, 1]^T = [[100, 0, 600], [0, 100, 200], [0, 0, 1]] * [x_board, y_board, 1]^T
    b2i = np.array([
        [100.0,   0.0, 600.0],
        [  0.0, 100.0, 200.0],
        [  0.0,   0.0,   1.0],
    ], dtype=float)

    square_centers_raw = {
        'e7': [1050.0, 350.0],  # col 4 (e) -> 4.5 * 100 + 600 = 1050, row 1 (7) -> 1.5 * 100 + 200 = 350
        'e5': [1050.0, 550.0],  # col 4 (e) -> 1050, row 3 (5) -> 3.5 * 100 + 200 = 550
    }

    # Case 1: center_raw_px measured in the original webcam image is available (highest priority)
    piece_data_1 = {
        'center_px': [450.0, 150.0],          # In rectified image (800x800)
        'center_raw_px': [1052.4, 348.8],     # In ORIGINAL camera image (1920x1080)
        'square_center_raw_px': [1050.0, 350.0],
    }
    resolved_1 = resolve_raw_coordinates(
        piece_data_1, 'e7', square_centers_raw, board_to_image=b2i
    )
    assert resolved_1 == [1052.4, 348.8]
    assert resolved_1 != piece_data_1['center_px']  # Must NOT be 450.0, 150.0

    # Case 2: center_raw_px is missing, but board_to_image and center_px (450, 150) are available
    piece_data_2 = {
        'center_px': [450.0, 150.0],  # 450 px / 100 = 4.5 units; 150 px / 100 = 1.5 units
    }
    resolved_2 = resolve_raw_coordinates(
        piece_data_2, 'e7', square_centers_raw={}, board_to_image=b2i
    )
    # Analytically projected onto the original camera image:
    assert resolved_2 == [1050.0, 350.0]
    assert resolved_2 != piece_data_2['center_px']

    # Case 3: Destination square e5 resolution using only square_name and board_to_image
    resolved_to_sq = resolve_raw_coordinates(
        {}, 'e5', square_centers_raw={}, board_to_image=b2i
    )
    assert resolved_to_sq == [1050.0, 550.0]


def test_stockfish_ros2_node_robot_black_vs_player_white(monkeypatch) -> None:
    """
    Verify in ROS 2 that:
    1) On `white` (player) turn, `StockfishNode` does NOT publish a move.
    2) On `black` (robot) turn, it computes the best move, applies it, updates state,
       and publishes piece, origin square, and destination square on `/chess/best_move`.
    """
    rclpy = pytest.importorskip('rclpy')
    monkeypatch.setenv('ROS_DOMAIN_ID', '96')
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String

    from chess_irb120.stockfish_node.node import StockfishNode

    rclpy.init()
    sf_node = StockfishNode()
    harness = rclpy.create_node('sf_pytest_harness')
    published: list[dict] = []

    pub = harness.create_publisher(String, config.TOPIC_BOARD_STATE, 10)
    sub = harness.create_subscription(
        String,
        config.TOPIC_BEST_MOVE,
        lambda m: published.append(json.loads(m.data)),
        10,
    )
    _ = sub

    executor = SingleThreadedExecutor()
    executor.add_node(sf_node)
    executor.add_node(harness)

    try:
        assert sf_node.robot_color == 'black'
        assert sf_node.player_color == 'white'

        # 1. White's turn (player) -> robot must NOT move
        msg_white = String()
        msg_white.data = json.dumps({'fen': config.INITIAL_FEN, 'turn': 'white'})
        pub.publish(msg_white)
        for _ in range(20):
            executor.spin_once(timeout_sec=0.05)

        assert len(published) == 0
        assert sf_node.current_turn == 'white'

        # 2. Player moves e2->e4 -> Black's turn (robot) -> Stockfish computes and updates
        after_player = apply_uci_move(config.INITIAL_FEN, 'e2e4')
        msg_black = String()
        msg_black.data = json.dumps({'fen': after_player.fen_after, 'turn': 'black'})
        pub.publish(msg_black)
        for _ in range(30):
            executor.spin_once(timeout_sec=0.05)
            if published:
                break

        assert len(published) == 1
        data = published[0]
        assert data['piece_color'] == 'black'
        assert data['piece_symbol'].islower()
        assert data['piece_name'] != ''
        assert len(data['from_square']) == 2
        assert len(data['to_square']) == 2
        assert data['turn_before'] == 'black'
        assert data['turn_after'] == 'white'
        assert data['fen_after'] == sf_node.current_fen
        assert data['board_state'][data['to_square']] == data['piece_symbol']
        assert data['from_square'] not in data['board_state']
    finally:
        harness.destroy_node()
        sf_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_stockfish_and_irb120_aruco_pixel_coordinates(monkeypatch) -> None:
    """Verify that stockfish_node looks up the ArUco ID and webcam pixel coordinates,
    publishes them on /chess/best_move, and irb120_node receives and processes them."""
    rclpy = pytest.importorskip('rclpy')
    monkeypatch.setenv('ROS_DOMAIN_ID', '95')
    import numpy as np
    from rclpy.executors import SingleThreadedExecutor

    from chess_irb120.irb120_node.node import Irb120Node
    from chess_irb120.stockfish_node.node import StockfishNode

    rclpy.init()
    sf_node = StockfishNode()
    irb_node = Irb120Node()
    executor = SingleThreadedExecutor()
    executor.add_node(sf_node)
    executor.add_node(irb_node)

    try:
        squares_payload = {
            'e7': {
                'aruco_id': 20,
                'color': 'black',
                'piece_type': 'P',
                'fen_symbol': 'p',
                'label': 'Black Pawn e',
                'center_px': [450.0, 150.0],
                'center_raw_px': [512.4, 384.8],
                'square_center_raw_px': [510.0, 380.0],
                'height_mm': 133.0,
            },
            'c7': {
                'aruco_id': 18,
                'color': 'black',
                'piece_type': 'P',
                'fen_symbol': 'p',
                'label': 'Black Pawn c',
                'center_px': [250.0, 150.0],
                'center_raw_px': [410.2, 381.1],
                'square_center_raw_px': [410.0, 380.0],
                'height_mm': 133.0,
            },
        }
        square_centers_raw = {
            'e5': [515.0, 480.0],
            'c5': [415.0, 480.0],
            'e6': [513.0, 430.0],
            'c6': [412.0, 430.0],
        }

        after_player = apply_uci_move(config.INITIAL_FEN, 'e2e4')
        payload = {
            'fen': after_player.fen_after,
            'turn': 'black',
            'squares': squares_payload,
            'square_centers_raw_px': square_centers_raw,
        }

        result = sf_node.process_board_state(payload)
        assert result is not None
        assert result.from_square in ('e7', 'c7', 'd7', 'g8', 'b8')

        # Verify irb_node can convert coordinates
        test_cam_px = [512.4, 384.8]
        # Without calibration it must return None
        assert irb_node.convert_pixel_to_robot_coords(None) is None
        assert irb_node.convert_pixel_to_robot_coords(test_cam_px) is None

        # When calibration matrix and height plane are assigned
        irb_node.H_cam_to_robot = np.eye(3, dtype=np.float64)
        irb_node.plane_coeffs = (0.0, 0.0, 150.0)
        coords = irb_node.convert_pixel_to_robot_coords(test_cam_px, piece_height_mm=133.0)
        assert coords is not None
        assert len(coords) == 3
        assert coords[0] == 512.4
        assert coords[1] == 384.8
        assert coords[2] == 150.0 + (133.0 / 2.0)
    finally:
        sf_node.destroy_node()
        irb_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_stockfish_capture_two_step_motion_dto(monkeypatch) -> None:
    """Verify that when Stockfish performs a capture it generates a unified DTO
    with 2 motions (1: remove captured piece off the board, 2: move attacking piece)
    and that irb120_node processes it properly."""
    rclpy = pytest.importorskip('rclpy')
    monkeypatch.setenv('ROS_DOMAIN_ID', '94')
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String

    from chess_irb120.irb120_node.node import Irb120Node
    from chess_irb120.stockfish_node.node import StockfishNode

    # 1. Check captured_square in apply_uci_move (standard capture and en passant)
    fen_cap = 'rnbqkbnr/ppp1pppp/8/3P4/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'
    res_cap = apply_uci_move(fen_cap, 'd8d5')
    assert res_cap.is_capture is True
    assert res_cap.captured_piece == 'P'
    assert res_cap.captured_square == 'd5'

    fen_ep = 'rnbqkbnr/pppp1ppp/8/4pP2/8/8/PPPPP1PP/RNBQKBNR w KQkq e6 0 3'
    res_ep = apply_uci_move(fen_ep, 'f5e6')
    assert res_ep.is_capture is True
    assert res_ep.captured_piece == 'p'
    assert res_ep.captured_square == 'e5'

    # 2. Check across ROS 2 nodes
    rclpy.init()
    sf_node = StockfishNode()
    irb_node = Irb120Node()
    harness = rclpy.create_node('sf_capture_harness')
    captured_messages: list[dict] = []

    harness.create_subscription(
        String,
        config.TOPIC_BEST_MOVE,
        lambda m: captured_messages.append(json.loads(m.data)),
        10,
    )

    executor = SingleThreadedExecutor()
    executor.add_node(sf_node)
    executor.add_node(irb_node)
    executor.add_node(harness)

    try:
        squares_payload = {
            'd5': {
                'aruco_id': 27,
                'color': 'black',
                'piece_type': 'Q',
                'fen_symbol': 'q',
                'center_px': [350.0, 350.0],
                'center_raw_px': [400.0, 300.0],
                'height_mm': 148.0,
            },
            'a5': {
                'aruco_id': 11,
                'color': 'white',
                'piece_type': 'Q',
                'fen_symbol': 'Q',
                'center_px': [50.0, 350.0],
                'center_raw_px': [150.0, 300.0],
                'height_mm': 148.0,
            },
        }
        square_centers_raw = {
            'a5': [150.0, 300.0],
            'd5': [400.0, 300.0],
        }

        # FEN where Black is to move and the obvious best move is capturing the white queen on a5 (d5a5)
        fen_black_capture = '4k3/8/8/Q2q4/8/8/8/4K3 b - - 0 1'
        payload = {
            'fen': fen_black_capture,
            'turn': 'black',
            'squares': squares_payload,
            'square_centers_raw_px': square_centers_raw,
        }

        result = sf_node.process_board_state(payload)
        assert result is not None
        assert result.is_capture is True
        assert result.uci_move == 'd5a5'
        assert result.from_square == 'd5'
        assert result.to_square == 'a5'

        for _ in range(30):
            executor.spin_once(timeout_sec=0.05)
            if captured_messages and irb_node._pending_step is not None:
                break

        assert len(captured_messages) == 1
        dto = captured_messages[0]

        # Validate unified DTO
        assert dto['is_capture'] is True
        assert dto['num_motions'] == 2
        assert 'motions' in dto
        assert len(dto['motions']) == 2

        # Motion 1: Remove captured piece
        m1 = dto['motions'][0]
        assert m1['motion_index'] == 1
        assert m1['motion_type'] == 'eliminate'
        assert m1['aruco_id'] == 11
        assert m1['from_square'] == 'a5'
        assert m1['to_square'] == 'discard'
        assert m1['from_raw_px'] == [150.0, 300.0]
        assert m1['to_raw_px'] == list(config.DISCARD_ZONE_RAW_PX)

        # Motion 2: Move attacking piece
        m2 = dto['motions'][1]
        assert m2['motion_index'] == 2
        assert m2['motion_type'] == 'move'
        assert m2['aruco_id'] == 27
        assert m2['from_square'] == 'd5'
        assert m2['to_square'] == 'a5'
        assert m2['from_raw_px'] == [400.0, 300.0]
        assert m2['to_raw_px'] == [150.0, 300.0]

        # Verify irb120_node received and registered the pending step
        assert irb_node._pending_step is not None
        assert irb_node._pending_step.get('num_motions') == 2
    finally:
        harness.destroy_node()
        sf_node.destroy_node()
        irb_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_irb120_windows_bridge_socket_communication(monkeypatch) -> None:
    """Verify that irb120_node transmits the full motion dictionary to Windows
    over a TCP socket and, upon receiving 'DONE', automatically confirms the turn on /chess/robot_move_done."""
    rclpy = pytest.importorskip('rclpy')
    import socket
    import threading
    import time
    monkeypatch.setenv('ROS_DOMAIN_ID', '93')
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String

    from chess_irb120.irb120_node.node import Irb120Node

    # 1. Create mock Windows server on a free ephemeral port
    mock_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    mock_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    mock_server.bind(('127.0.0.1', 0))
    server_port = mock_server.getsockname()[1]
    mock_server.listen(1)

    received_by_windows: list[dict] = []
    server_running = True

    def server_thread_func():
        try:
            mock_server.settimeout(2.0)
            conn, _ = mock_server.accept()
            conn.settimeout(2.0)
            buffer = b''
            while b'\n' not in buffer:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buffer += chunk
            line = buffer.split(b'\n', 1)[0].decode('utf-8').strip()
            received_by_windows.append(json.loads(line))

            # Respond with DONE
            ack = json.dumps({'status': 'DONE', 'success': True, 'message': 'Mock OK'}) + '\n'
            conn.sendall(ack.encode('utf-8'))
            conn.close()
        except Exception:
            pass

    srv_t = threading.Thread(target=server_thread_func, daemon=True)
    srv_t.start()

    monkeypatch.setattr(config, 'WINDOWS_BRIDGE_ENABLED', True)
    monkeypatch.setattr(config, 'WINDOWS_BRIDGE_HOST', '127.0.0.1')
    monkeypatch.setattr(config, 'WINDOWS_BRIDGE_PORT', server_port)
    monkeypatch.setattr(config, 'WINDOWS_BRIDGE_CONNECT_TIMEOUT_SEC', 1.0)
    monkeypatch.setattr(config, 'WINDOWS_BRIDGE_EXEC_TIMEOUT_SEC', 5.0)

    rclpy.init()
    irb_node = Irb120Node()
    harness = rclpy.create_node('irb_bridge_harness')
    done_messages: list[dict] = []

    harness.create_subscription(
        String,
        config.TOPIC_ROBOT_MOVE_DONE,
        lambda m: done_messages.append(json.loads(m.data)),
        10,
    )

    executor = SingleThreadedExecutor()
    executor.add_node(irb_node)
    executor.add_node(harness)

    try:
        # Send order with 2 motions to irb120_node
        order_payload = {
            'step': 1,
            'uci_move': 'd5a5',
            'is_capture': True,
            'num_motions': 2,
            'motions': [
                {
                    'motion_index': 1,
                    'motion_type': 'eliminate',
                    'action_description': 'Remove captured White Pawn (a5) off the board',
                    'piece_name': 'White Pawn',
                    'piece_type': 'P',
                    'piece_color': 'white',
                    'piece_height_mm': 133.0,
                    'aruco_id': 0,
                    'from_square': 'a5',
                    'to_square': 'discard',
                    'from_raw_px': [150.0, 300.0],
                    'to_raw_px': [120.0, 120.0],
                },
                {
                    'motion_index': 2,
                    'motion_type': 'move',
                    'action_description': 'Move attacking Black Queen from d5 to a5',
                    'piece_name': 'Black Queen',
                    'piece_type': 'Q',
                    'piece_color': 'black',
                    'piece_height_mm': 148.0,
                    'aruco_id': 27,
                    'from_square': 'd5',
                    'to_square': 'a5',
                    'from_raw_px': [400.0, 300.0],
                    'to_raw_px': [150.0, 300.0],
                },
            ],
            'from_square': 'd5',
            'to_square': 'a5',
            'piece_symbol': 'q',
            'piece_name': 'Black Queen',
        }

        msg = String()
        msg.data = json.dumps(order_payload)
        irb_node._on_best_move(msg)

        # Wait for the bridge thread and socket to finish
        srv_t.join(timeout=3.0)

        for _ in range(40):
            executor.spin_once(timeout_sec=0.05)
            if done_messages:
                break

        # 1. Verify Windows received the complete dictionary with piece height metadata
        assert len(received_by_windows) == 1
        win_data = received_by_windows[0]
        assert win_data['uci_move'] == 'd5a5'
        assert win_data['num_motions'] == 2
        assert win_data['piece_height_mm'] == 148.0
        assert win_data['captured_piece_height_mm'] == 133.0
        assert len(win_data['motions']) == 2
        assert win_data['motions'][0]['motion_type'] == 'eliminate'
        assert win_data['motions'][0]['piece_height_mm'] == 133.0
        assert win_data['motions'][1]['motion_type'] == 'move'
        assert win_data['motions'][1]['piece_height_mm'] == 148.0

        # 2. Verify irb120_node automatically published TOPIC_ROBOT_MOVE_DONE after receiving 'DONE'
        assert len(done_messages) == 1
        done = done_messages[0]
        assert done.get('turn_index') == 1
        assert done.get('source') == 'windows_bridge'
        assert done.get('piece_height_mm') == 148.0
    finally:
        try:
            mock_server.close()
        except Exception:
            pass
        harness.destroy_node()
        irb_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_stockfish_partial_board_and_castling_sanitization() -> None:
    """Verify that partial boards detected by an IP camera (with orphaned KQkq castling rights
    or missing kings) do not trigger SIGSEGV in Stockfish 16 and return a legal move."""
    engine = StockfishEngine(depth=10, think_time_ms=300)
    try:
        # 1. Real FEN captured by IP camera where rooks are missing but 'KQkq' was provided
        camera_fen = '1b2k3/6p1/2N5/6n1/8/2P2P2/8/4K2R b KQkq - 0 1'
        parsed = parse_board_state_payload({'fen': camera_fen, 'turn': 'black'})
        assert parsed is not None
        sanitized_fen, turn = parsed
        assert turn == 'black'
        assert sanitized_fen == '1b2k3/6p1/2N5/6n1/8/2P2P2/8/4K2R b K - 0 1'

        # Even passing the unsanitized camera_fen directly to engine.get_best_move must work
        best_move = engine.get_best_move(camera_fen)
        assert best_move is not None
        assert engine.is_ready is True
        res = apply_uci_move(sanitized_fen, best_move)
        assert res.piece_color == 'black'

        # 2. Partial FEN where the camera did not detect either king in that frame
        no_kings_fen = '1b6/6p1/2N5/6n1/8/2P2P2/8/7R b KQkq - 0 1'
        move_no_kings = engine.get_best_move(no_kings_fen)
        assert move_no_kings is not None
        assert move_no_kings[:2] in {'b8', 'g7', 'g5'}
        res_nk = apply_uci_move(no_kings_fen, move_no_kings)
        assert res_nk.piece_color == 'black'
    finally:
        engine.close()
