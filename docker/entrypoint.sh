#!/usr/bin/env bash
# ==============================================================================
# Docker Entrypoint for chess_irb120_ws (ROS 2 Jazzy)
# ==============================================================================
# Modes:
#   start-stack  (default) Launches all ROS 2 chess nodes via launch_chess.sh
#                          (--no-front), streams node logs, and handles graceful
#                          shutdown on SIGINT/SIGTERM.
#   ros2-launch            Runs `ros2 launch chess_irb120 chess_pipeline.launch.py`.
#   <any command>          Executes the provided command inside the sourced
#                          ROS 2 Jazzy + workspace environment (e.g. bash, pytest).
# ==============================================================================

set -eo pipefail

WS_DIR="${WS_DIR:-/ws}"
ROS_SETUP="/opt/ros/jazzy/setup.bash"

# Source ROS 2 Jazzy and workspace overlays (ROS setup scripts may read unset vars)
set +u
source "${ROS_SETUP}"
if [[ -f "${WS_DIR}/install/setup.bash" ]]; then
    source "${WS_DIR}/install/setup.bash"
fi
set -u

cd "${WS_DIR}"

CMD="${1:-start-stack}"

case "${CMD}" in
    start-stack)
        VISION_MODE="${VISION_MODE:-aruco}"
        CAMERA_MODE="${CAMERA_MODE:-mock}"

        LAUNCH_ARGS=(
            --mode "${VISION_MODE}"
            --camera "${CAMERA_MODE}"
            --no-front
        )

        if [[ "${CAMERA_MODE}" == "ip" && -n "${WEBCAM_IP_URL:-}" ]]; then
            LAUNCH_ARGS+=(--ip "${WEBCAM_IP_URL}")
        fi

        if [[ -n "${MOCK_VIDEO_PATH:-}" ]]; then
            LAUNCH_ARGS+=(--video "${MOCK_VIDEO_PATH}")
        fi

        mkdir -p "${WS_DIR}/log"
        # Reset old logs so docker compose logs reflects the current session cleanly
        rm -f "${WS_DIR}/log/"*.log

        TAIL_PID=""
        cleanup() {
            echo "[DOCKER] Shutdown signal received. Stopping ROS 2 nodes..."
            if [[ -n "${TAIL_PID}" ]]; then
                kill "${TAIL_PID}" 2>/dev/null || true
            fi
            bash "${WS_DIR}/launch_chess.sh" --kill-nodes || true
            pkill -f "chess_irb120/web_bridge_node" 2>/dev/null || true
            exit 0
        }
        trap cleanup SIGINT SIGTERM

        echo "[DOCKER] Starting chess_irb120 ROS 2 stack (mode=${VISION_MODE}, camera=${CAMERA_MODE})..."
        bash "${WS_DIR}/launch_chess.sh" "${LAUNCH_ARGS[@]}"

        # Wait briefly for web_bridge_node to appear before entering the watchdog loop
        for _ in $(seq 1 20); do
            if pgrep -f "chess_irb120/web_bridge_node" >/dev/null 2>&1; then
                break
            fi
            sleep 0.25
        done

        # Stream node logs to container stdout
        shopt -s nullglob
        LOG_FILES=("${WS_DIR}/log/"*.log)
        if [[ ${#LOG_FILES[@]} -gt 0 ]]; then
            tail -n +1 -F "${LOG_FILES[@]}" &
            TAIL_PID=$!
        fi
        shopt -u nullglob

        # Keep container alive while web_bridge_node is running
        # (Web Dashboard --kill stops game nodes only and keeps web_bridge_node alive)
        while pgrep -f "chess_irb120/web_bridge_node" >/dev/null 2>&1; do
            sleep 1
        done

        echo "[DOCKER] web_bridge_node stopped; exiting container."
        if [[ -n "${TAIL_PID}" ]]; then
            kill "${TAIL_PID}" 2>/dev/null || true
        fi
        exit 1
        ;;

    ros2-launch)
        VISION_MODE="${VISION_MODE:-aruco}"
        CAMERA_MODE="${CAMERA_MODE:-mock}"
        exec ros2 launch chess_irb120 chess_pipeline.launch.py \
            "vision_mode:=${VISION_MODE}" \
            "camera_mode:=${CAMERA_MODE}"
        ;;

    *)
        exec "$@"
        ;;
esac
