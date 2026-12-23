"use client";

import React, { useState, useEffect, useCallback } from "react";
import { HeaderBar, WorkspaceLayout } from "@/components/HeaderBar";
import { ControlPanel } from "@/components/ControlPanel";
import { WebcamLivePanel } from "@/components/WebcamLivePanel";
import {
  RectifiedWindow,
  DigitalBoardWindow,
} from "@/components/VisionQuadPanel";
import { StockfishPanel } from "@/components/StockfishPanel";

const DEFAULT_BRIDGE_URL =
  process.env.NEXT_PUBLIC_BRIDGE_URL || "http://localhost:8090";
const DEFAULT_WEBCAM_IP_URL =
  process.env.NEXT_PUBLIC_WEBCAM_IP_URL || "http://172.27.184.222:8080/video";

type WindowId = "rectified" | "digital" | "webcam" | "stockfish";

export default function ChessDashboardPage() {
  const [bridgeBaseUrl, setBridgeBaseUrl] = useState<string>(DEFAULT_BRIDGE_URL);
  const [bridgeConnected, setBridgeConnected] = useState<boolean>(false);
  const [stateData, setStateData] = useState<any | null>(null);
  const [actionLoading, setActionLoading] = useState<string | null>(null);
  const [layoutMode, setLayoutMode] = useState<WorkspaceLayout>("all");
  const [maximizedWindow, setMaximizedWindow] = useState<WindowId | null>(null);
  const [toastMsg, setToastMsg] = useState<{
    text: string;
    type: "ok" | "error";
  } | null>(null);

  useEffect(() => {
    if (typeof window !== "undefined" && !process.env.NEXT_PUBLIC_BRIDGE_URL) {
      const host = window.location.hostname || "localhost";
      setBridgeBaseUrl(`http://${host}:8090`);
    }
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && maximizedWindow !== null) {
        setMaximizedWindow(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [maximizedWindow]);

  const showToast = (text: string, type: "ok" | "error" = "ok") => {
    setToastMsg({ text, type });
    setTimeout(() => {
      setToastMsg((prev) => (prev?.text === text ? null : prev));
    }, 3500);
  };

  const fetchState = useCallback(async () => {
    try {
      const res = await fetch(`${bridgeBaseUrl}/api/state`, {
        cache: "no-store",
      });
      if (res.ok) {
        const json = await res.json();
        setStateData(json);
        setBridgeConnected(true);
      } else {
        setBridgeConnected(false);
      }
    } catch {
      setBridgeConnected(false);
    }
  }, [bridgeBaseUrl]);

  useEffect(() => {
    fetchState();
    const timer = setInterval(fetchState, 800);
    return () => clearInterval(timer);
  }, [fetchState]);

  const triggerAction = async (endpoint: string, label: string) => {
    setActionLoading(endpoint);
    try {
      const res = await fetch(`${bridgeBaseUrl}/api/action/${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });
      const data = await res.json();
      if (res.ok && data.ok !== false) {
        showToast(data.message || `${label} OK`, "ok");
        await fetchState();
      } else {
        showToast(data.message || `${label} FAILED`, "error");
      }
    } catch (err: any) {
      showToast(
        `BRIDGE_ERR (${bridgeBaseUrl}): ${err?.message || "Network error"}`,
        "error"
      );
    } finally {
      setActionLoading(null);
    }
  };

  const toggleMaximize = (win: WindowId) => {
    setMaximizedWindow((curr) => (curr === win ? null : win));
  };

  const envConfig = stateData?.env_config || null;
  const gameStatus = stateData?.game_status || null;
  const framesInfo = stateData?.frames || null;
  const tableCalib = stateData?.table_calibration || null;
  const boardMetadata = stateData?.board_metadata || null;
  const boardState = stateData?.board_state || null;
  const stockfishData = stateData?.stockfish || null;

  const webcamIpUrl = envConfig?.webcam_ip_url || DEFAULT_WEBCAM_IP_URL;
  const cameraMode = envConfig?.camera_mode || "ip";
  const visionMode = envConfig?.vision_mode || "aruco";
  const isCalibrated = Boolean(tableCalib?.is_calibrated);
  const rmseMm = tableCalib?.rmse_mm ?? null;
  const gamePhase = gameStatus?.game_phase || "WAITING_START";
  const robotPending = Boolean(gameStatus?.robot_pending);
  const currentMove = stockfishData?.current_move || null;
  const currentMoveUci = currentMove?.uci_move || null;
  const rectifiedSeq = framesInfo?.rectified_seq ?? framesInfo?.vision_seq ?? 0;

  const controlDock = (
    <ControlPanel
      gamePhase={gamePhase}
      robotPending={robotPending}
      actionLoading={actionLoading}
      lastEventMessage={gameStatus?.last_event_message}
      lastUpdateTs={gameStatus?.last_update_ts}
      onStartGame={() => triggerAction("start", "Start game")}
      onConfirmHumanMove={() => triggerAction("human-done", "Human move")}
      onConfirmRobotMove={() => triggerAction("robot-done", "Release robot")}
      onKillSystem={() => triggerAction("kill", "Stop nodes")}
      onRelaunchNodes={() => triggerAction("relaunch", "Restart nodes")}
      className="shrink-0"
    />
  );

  const webcamWin = (
    <WebcamLivePanel
      bridgeBaseUrl={bridgeBaseUrl}
      webcamIpUrl={webcamIpUrl}
      cameraMode={cameraMode}
      webcamSeq={framesInfo?.webcam_seq ?? 0}
      hasWebcamFrame={Boolean(framesInfo?.has_webcam_frame)}
      isMaximized={maximizedWindow === "webcam"}
      onToggleMaximize={() => toggleMaximize("webcam")}
      className="h-full"
    />
  );

  const rectifiedWin = (
    <RectifiedWindow
      bridgeBaseUrl={bridgeBaseUrl}
      rectifiedSeq={rectifiedSeq}
      boardMetadata={boardMetadata}
      isMaximized={maximizedWindow === "rectified"}
      onToggleMaximize={() => toggleMaximize("rectified")}
      className="h-full"
    />
  );

  const digitalWin = (
    <DigitalBoardWindow
      boardState={boardState}
      currentMove={currentMove}
      isMaximized={maximizedWindow === "digital"}
      onToggleMaximize={() => toggleMaximize("digital")}
      className="flex-1 min-h-0"
    />
  );

  const stockfishWin = (
    <StockfishPanel
      stockfishData={stockfishData}
      boardState={boardState}
      envConfig={envConfig}
      isMaximized={maximizedWindow === "stockfish"}
      onToggleMaximize={() => toggleMaximize("stockfish")}
      className="h-full"
    />
  );

  return (
    <div className="min-h-screen lg:h-screen lg:overflow-hidden flex flex-col">
      {/* Floating Capsule Top Bar */}
      <HeaderBar
        bridgeConnected={bridgeConnected}
        webcamIpUrl={webcamIpUrl}
        cameraMode={cameraMode}
        visionMode={visionMode}
        isCalibrated={isCalibrated}
        rmseMm={rmseMm}
        gameStatus={gameStatus}
        currentMoveUci={currentMoveUci}
        layoutMode={layoutMode}
        onChangeLayout={(mode) => {
          setMaximizedWindow(null);
          setLayoutMode(mode);
        }}
      />

      {/* Floating Capsule Toast */}
      {toastMsg && (
        <div className="fixed bottom-5 right-5 z-[70] max-w-sm">
          <div
            className={`px-4 py-2.5 rounded-lg border text-xs font-bold backdrop-blur-xl ${
              toastMsg.type === "ok"
                ? "bg-[#04100D]/95 border-neon/50 text-neon"
                : "bg-[#120408]/95 border-crimsonHud/50 text-crimsonHud"
            }`}
          >
            {toastMsg.text}
          </div>
        </div>
      )}

      {/* Spacious 3-Column Futuristic Cockpit (Zero Scroll Desktop / Responsive Mobile) */}
      <main className="flex-1 min-h-0 px-5 lg:px-7 py-5 overflow-y-auto lg:overflow-hidden">
        {layoutMode === "all" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 lg:gap-6 lg:h-full">
            {/* Left 4 cols: Camera Feeds (natural aspect ratios, plenty of breathing room) */}
            <div className="lg:col-span-4 flex flex-col lg:grid lg:grid-rows-[minmax(0,46%)_minmax(0,54%)] gap-5 lg:gap-6 min-h-0">
              {webcamWin}
              {rectifiedWin}
            </div>

            {/* Center 5 cols: Hero Holographic 8x8 Board + Floating Control Dock */}
            <div className="lg:col-span-5 flex flex-col gap-5 min-h-0">
              {digitalWin}
              {controlDock}
            </div>

            {/* Right 3 cols: Full-Height Stockfish Telemetry */}
            <div className="lg:col-span-3 flex flex-col min-h-0">
              {stockfishWin}
            </div>
          </div>
        )}

        {layoutMode === "vision" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 lg:gap-6 lg:h-full">
            <div className="lg:col-span-7 flex flex-col gap-5 min-h-0">
              <div className="flex-1 min-h-0">{webcamWin}</div>
              {controlDock}
            </div>
            <div className="lg:col-span-5 flex flex-col lg:grid lg:grid-rows-2 gap-5 lg:gap-6 min-h-0">
              {rectifiedWin}
              {digitalWin}
            </div>
          </div>
        )}

        {layoutMode === "engine" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 lg:gap-6 lg:h-full">
            <div className="lg:col-span-5 flex flex-col gap-5 min-h-0">
              {digitalWin}
              {controlDock}
            </div>
            <div className="lg:col-span-7 flex flex-col min-h-0">
              {stockfishWin}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
