# ==============================================================================
# Optional ROS 2 Jazzy Docker Image for chess_irb120_ws
# Builds the chess_irb120 workspace with OpenCV, matplotlib, and Stockfish UCI
# so the full ROS 2 chess pipeline can run inside Docker without a local ROS 2
# installation.
# ==============================================================================
FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    RCUTILS_COLORIZED_OUTPUT=1 \
    OPENCV_FFMPEG_LOGLEVEL=0 \
    OPENCV_LOG_LEVEL=ERROR \
    WS_DIR=/ws

# Install ROS 2 Jazzy dependencies, OpenCV/matplotlib, Stockfish UCI, and tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-cv-bridge \
    ros-jazzy-sensor-msgs \
    ros-jazzy-std-msgs \
    ros-jazzy-launch-ros \
    python3-colcon-common-extensions \
    python3-numpy \
    python3-opencv \
    python3-matplotlib \
    python3-pytest \
    stockfish \
    procps \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws

# Copy workspace sources and helper scripts
COPY src/ /ws/src/
COPY scripts/ /ws/scripts/
COPY launch_chess.sh /ws/launch_chess.sh
COPY docker/entrypoint.sh /ws/docker/entrypoint.sh
COPY .env.example /ws/.env.example
COPY table_calibration.json /ws/table_calibration.json
COPY media/ /ws/media/

RUN chmod +x /ws/launch_chess.sh /ws/docker/entrypoint.sh /ws/scripts/windows_robot_bridge.py \
    && mkdir -p /ws/log

# Build the ROS 2 Jazzy workspace
RUN bash -c "source /opt/ros/jazzy/setup.bash && colcon build --symlink-install"

# Automatically source ROS 2 and the workspace in interactive shells
RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc \
    && echo "source /ws/install/setup.bash" >> /root/.bashrc

EXPOSE 8090

HEALTHCHECK --interval=5s --timeout=3s --start-period=15s --retries=10 \
    CMD curl -fsS "http://localhost:${WEB_BRIDGE_PORT:-8090}/api/health" >/dev/null || exit 1

ENTRYPOINT ["/ws/docker/entrypoint.sh"]
CMD ["start-stack"]
