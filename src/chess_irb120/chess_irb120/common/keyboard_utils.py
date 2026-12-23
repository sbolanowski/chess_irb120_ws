"""
Utility for non-blocking [SPACE] key capture on the console without interfering
with the ROS 2 event loop (rclpy.spin).
"""

import atexit
import select
import sys
import termios
import threading
import tty
from typing import Callable, Optional


class SpaceKeyListener:
    """Listen in the background for [SPACE] on sys.stdin in cbreak mode."""

    def __init__(self, on_space: Callable[[], None], logger=None) -> None:
        self._on_space = on_space
        self._logger = logger
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._fd: Optional[int] = None
        self._old_settings = None

    def start(self) -> bool:
        """Start the reader thread if stdin is attached to an interactive TTY."""
        if not sys.stdin.isatty():
            if self._logger is not None:
                self._logger.debug(
                    'stdin is not an interactive terminal (TTY); '
                    '[SPACE] key listening disabled in this process.'
                )
            return False

        try:
            self._fd = sys.stdin.fileno()
            self._old_settings = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            atexit.register(self.stop)
        except termios.error as exc:
            if self._logger is not None:
                self._logger.warn(f'Could not configure terminal in cbreak mode: {exc}')
            return False

        self._thread = threading.Thread(
            target=self._listen_loop,
            name='space_key_listener',
            daemon=True,
        )
        self._thread.start()
        return True

    def _listen_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if ready:
                    ch = sys.stdin.read(1)
                    if ch == ' ':
                        self._on_space()
            except Exception as exc:  # pragma: no cover
                if not self._stop_event.is_set() and self._logger is not None:
                    self._logger.debug(f'Stopping keyboard listener: {exc}')
                break

    def stop(self) -> None:
        """Stop the reader thread and restore original terminal settings."""
        self._stop_event.set()
        if self._fd is not None and self._old_settings is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            except termios.error:
                pass
            self._old_settings = None
