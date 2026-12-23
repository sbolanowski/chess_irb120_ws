"""
Video sources for webcam_node:
- IpWebcamSource  : IP camera connection (HTTP MJPEG, RTSP, or JPEG snapshot) with fast
                    TCP connectivity probing, continuous anti-lag draining, and reconnection.
- MockVideoSource : Webcam simulation playing a video file in a loop at real-time FPS.
"""

import os

# Silence non-critical FFmpeg/MJPEG decoder warnings (avoids logs like 'overread 8')
os.environ.setdefault('OPENCV_FFMPEG_LOGLEVEL', '0')
os.environ.setdefault('OPENCV_LOG_LEVEL', 'ERROR')

from pathlib import Path
import socket
import threading
import time
from typing import Callable, Dict, Optional, Tuple
from urllib.parse import urlparse
import urllib.request

import cv2
import numpy as np


def ensure_mock_video_exists(
    video_path: Path,
    frames_dir: Path,
    fps: float = 15.0,
    seconds_per_keyframe: float = 2.0,
) -> bool:
    """
    If the mock video file does not yet exist on disk (e.g., because it is git-ignored)
    and real frames are available in `chess_cv/frames/`, automatically generates the
    test MP4 so mock mode can be used right away.
    """
    if video_path.is_file() and video_path.stat().st_size > 0:
        return True

    if not frames_dir.is_dir():
        return False

    png_files = sorted(frames_dir.glob('*.png'))
    if not png_files:
        return False

    first = cv2.imread(str(png_files[0]))
    if first is None:
        return False

    height, width = first.shape[:2]
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        return False

    repeats = max(1, int(round(fps * seconds_per_keyframe)))
    try:
        for png in png_files:
            img = cv2.imread(str(png))
            if img is None:
                continue
            if img.shape[:2] != (height, width):
                img = cv2.resize(img, (width, height))
            for _ in range(repeats):
                writer.write(img)
    finally:
        writer.release()

    return video_path.is_file() and video_path.stat().st_size > 0


class IpWebcamSource:
    """Manages connection, monitoring, and fresh frame capture from an IP webcam."""

    def __init__(
        self,
        ip_url: str,
        connect_timeout: float = 2.5,
        reconnect_interval: float = 3.0,
        on_status_change: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        raw = ip_url.strip()
        if '://' not in raw:
            raw = f'http://{raw}/video'
        self.ip_url = raw
        self.connect_timeout = connect_timeout
        self.reconnect_interval = reconnect_interval
        self._on_status_change = on_status_change

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._connected: bool = False
        self._status_detail: str = 'Initializing connection...'
        self._resolution: Tuple[int, int] = (0, 0)
        self._thread: Optional[threading.Thread] = None

        parsed = urlparse(self.ip_url)
        self._host = parsed.hostname or ''
        default_port = 554 if parsed.scheme == 'rtsp' else (443 if parsed.scheme == 'https' else 80)
        self._port = parsed.port or default_port
        self._is_snapshot_url = parsed.path.lower().endswith(('.jpg', '.jpeg', '.png'))

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def status_detail(self) -> str:
        with self._lock:
            return self._status_detail

    @property
    def resolution(self) -> Tuple[int, int]:
        with self._lock:
            return self._resolution

    def _probe_tcp(self) -> Tuple[bool, str]:
        if not self._host:
            return False, f'Invalid URL ({self.ip_url})'
        try:
            with socket.create_connection((self._host, self._port), timeout=self.connect_timeout):
                return True, 'Host reachable'
        except OSError as exc:
            return False, f'No response at {self._host}:{self._port} ({exc})'

    def _fetch_snapshot(self) -> Optional[np.ndarray]:
        req = urllib.request.Request(self.ip_url, headers={'User-Agent': 'ROS2-Chess-Webcam/1.0'})
        with urllib.request.urlopen(req, timeout=self.connect_timeout) as resp:
            data = np.frombuffer(resp.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def try_connect(self) -> bool:
        """Performs an immediate connection attempt and validates frame reading."""
        reachable, reason = self._probe_tcp()
        if not reachable:
            self._update_status(False, reason)
            return False

        if self._is_snapshot_url:
            try:
                frame = self._fetch_snapshot()
                if frame is not None:
                    h, w = frame.shape[:2]
                    with self._lock:
                        self._latest_frame = frame
                        self._resolution = (w, h)
                    self._update_status(True, f'Connected via HTTP Snapshot ({w}x{h})')
                    return True
            except Exception as exc:
                self._update_status(False, f'Error reading HTTP snapshot: {exc}')
                return False

        cap = cv2.VideoCapture(self.ip_url)
        if not cap.isOpened():
            cap.release()
            self._update_status(False, f'Stream unavailable at {self.ip_url}')
            return False

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release()
            self._update_status(False, f'Connected to {self.ip_url}, but no video frames are being delivered')
            return False

        h, w = frame.shape[:2]
        with self._lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = cap
            self._latest_frame = frame
            self._resolution = (w, h)

        self._update_status(True, f'Active stream ({w}x{h})')
        return True

    def _update_status(self, connected: bool, detail: str, notify: bool = False) -> None:
        changed = False
        with self._lock:
            if self._connected != connected:
                changed = True
            self._connected = connected
            self._status_detail = detail

        if notify and changed and self._on_status_change is not None:
            self._on_status_change(connected, detail)

    def start(self) -> bool:
        """Performs the initial check and starts the background reader/reconnector thread."""
        initial_ok = self.try_connect()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name='ip_webcam_worker',
            daemon=True,
        )
        self._thread.start()
        return initial_ok

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self.is_connected:
                if self._stop_event.wait(self.reconnect_interval):
                    break
                reachable, reason = self._probe_tcp()
                if not reachable:
                    self._update_status(False, reason, notify=False)
                    continue
                was_connected = self.is_connected
                if self.try_connect() and not was_connected and self._on_status_change is not None:
                    self._on_status_change(True, self.status_detail)
                continue

            if self._is_snapshot_url:
                if self._stop_event.wait(1.0):
                    break
                continue

            with self._lock:
                cap = self._cap

            if cap is None or not cap.isOpened():
                self._update_status(False, 'Stream closed unexpectedly', notify=True)
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                with self._lock:
                    if self._cap is not None:
                        self._cap.release()
                        self._cap = None
                self._update_status(False, f'Lost video signal from {self.ip_url}', notify=True)
                continue

            h, w = frame.shape[:2]
            with self._lock:
                self._latest_frame = frame
                self._resolution = (w, h)

    def capture_frame(self) -> Tuple[Optional[np.ndarray], Dict]:
        """Returns the most recent available frame from the IP camera."""
        if not self.is_connected:
            self.try_connect()

        if self._is_snapshot_url and self.is_connected:
            try:
                snap = self._fetch_snapshot()
                if snap is not None:
                    h, w = snap.shape[:2]
                    with self._lock:
                        self._latest_frame = snap
                        self._resolution = (w, h)
            except Exception as exc:
                self._update_status(False, f'Failed to refresh snapshot: {exc}', notify=True)
                return None, {'error': str(exc), 'ip_url': self.ip_url}

        with self._lock:
            if not self._connected or self._latest_frame is None:
                return None, {'error': self._status_detail, 'ip_url': self.ip_url}
            frame_copy = self._latest_frame.copy()
            w, h = self._resolution

        return frame_copy, {
            'source_type': 'ip',
            'ip_url': self.ip_url,
            'width': w,
            'height': h,
        }

    def peek_frame(self) -> Tuple[Optional[np.ndarray], Dict]:
        """Returns the latest live frame without triggering a blocking reconnection."""
        with self._lock:
            if not self._connected or self._latest_frame is None:
                return None, {'error': self._status_detail, 'ip_url': self.ip_url}
            frame_copy = self._latest_frame.copy()
            w, h = self._resolution
        return frame_copy, {
            'source_type': 'ip',
            'ip_url': self.ip_url,
            'width': w,
            'height': h,
        }

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None


class MockVideoSource:
    """Simulates a live webcam by playing a video file in a loop."""

    def __init__(
        self,
        video_path: Path,
        target_fps: float = 15.0,
        fallback_frames_dir: Optional[Path] = None,
        seconds_per_keyframe: float = 2.0,
    ) -> None:
        self.video_path = Path(video_path)
        self.target_fps = max(1.0, float(target_fps))
        self._fallback_frames_dir = fallback_frames_dir
        self._seconds_per_keyframe = seconds_per_keyframe

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._playback_started = threading.Event()
        self._cap: Optional[cv2.VideoCapture] = None
        self._current_frame: Optional[np.ndarray] = None
        self._frame_index: int = 0
        self._total_frames: int = 0
        self._resolution: Tuple[int, int] = (0, 0)
        self._connected: bool = False
        self._status_detail: str = 'Uninitialized'
        self._auto_generated: bool = False
        self._thread: Optional[threading.Thread] = None

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def status_detail(self) -> str:
        with self._lock:
            return self._status_detail

    def start(self) -> bool:
        if not self.video_path.is_file() and self._fallback_frames_dir is not None:
            if ensure_mock_video_exists(
                self.video_path,
                self._fallback_frames_dir,
                fps=self.target_fps,
                seconds_per_keyframe=self._seconds_per_keyframe,
            ):
                self._auto_generated = True

        if not self.video_path.is_file():
            with self._lock:
                self._connected = False
                self._status_detail = f'Video file not found: {self.video_path}'
            return False

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            cap.release()
            with self._lock:
                self._connected = False
                self._status_detail = f'Could not open video: {self.video_path}'
            return False

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if 1.0 <= native_fps <= 120.0:
            self.target_fps = native_fps

        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            cap.release()
            with self._lock:
                self._connected = False
                self._status_detail = f'Video file contains no readable frames: {self.video_path}'
            return False

        h, w = first_frame.shape[:2]
        gen_note = ' [auto-generated from chess_cv/frames]' if self._auto_generated else ''
        with self._lock:
            self._cap = cap
            self._current_frame = first_frame
            self._frame_index = 1
            self._total_frames = max(total, 1)
            self._resolution = (w, h)
            self._connected = True
            self._status_detail = (
                f'Video loaded ({w}x{h} | {self._total_frames} frames @ {self.target_fps:.1f} FPS){gen_note}'
            )

        self._thread = threading.Thread(
            target=self._playback_loop,
            name='mock_video_worker',
            daemon=True,
        )
        self._thread.start()
        return True

    def _playback_loop(self) -> None:
        # Hold the initial frame (clean starting position) until the first capture is triggered
        # with [SPACE], avoiding calibration over moving hands.
        while not self._stop_event.is_set() and not self._playback_started.is_set():
            self._stop_event.wait(0.05)

        interval = 1.0 / self.target_fps
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            with self._lock:
                cap = self._cap
                if cap is None or not cap.isOpened():
                    break
                ret, frame = cap.read()
                if not ret or frame is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                if ret and frame is not None:
                    self._current_frame = frame
                    self._frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

            elapsed = time.monotonic() - t0
            wait_sec = max(0.005, interval - elapsed)
            if self._stop_event.wait(wait_sec):
                break

    def capture_frame(self) -> Tuple[Optional[np.ndarray], Dict]:
        with self._lock:
            if not self._connected or self._current_frame is None:
                return None, {'error': self._status_detail, 'video_path': str(self.video_path)}
            frame_copy = self._current_frame.copy()
            idx = self._frame_index
            total = self._total_frames
            w, h = self._resolution

        # After the first capture, advance the video in real time to simulate a live camera
        self._playback_started.set()

        return frame_copy, {
            'source_type': 'mock',
            'video_file': self.video_path.name,
            'video_path': str(self.video_path),
            'frame_index': idx,
            'total_frames': total,
            'width': w,
            'height': h,
        }

    def peek_frame(self) -> Tuple[Optional[np.ndarray], Dict]:
        """Returns the current live frame for preview without advancing turns."""
        with self._lock:
            if not self._connected or self._current_frame is None:
                return None, {'error': self._status_detail, 'video_path': str(self.video_path)}
            frame_copy = self._current_frame.copy()
            idx = self._frame_index
            total = self._total_frames
            w, h = self._resolution
        return frame_copy, {
            'source_type': 'mock',
            'video_file': self.video_path.name,
            'video_path': str(self.video_path),
            'frame_index': idx,
            'total_frames': total,
            'width': w,
            'height': h,
        }

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
