"use client";

import React, { useState } from "react";
import { Radio, ExternalLink, RefreshCw } from "lucide-react";
import { HudWindow } from "@/components/HudWindow";

interface WebcamLivePanelProps {
  bridgeBaseUrl: string;
  webcamIpUrl: string;
  cameraMode: string;
  webcamSeq: number;
  hasWebcamFrame: boolean;
  isMaximized?: boolean;
  onToggleMaximize?: () => void;
  className?: string;
}

export const WebcamLivePanel: React.FC<WebcamLivePanelProps> = ({
  bridgeBaseUrl,
  webcamIpUrl,
  cameraMode,
  webcamSeq,
  hasWebcamFrame,
  isMaximized = false,
  onToggleMaximize,
  className = "",
}) => {
  const [sourceMode, setSourceMode] = useState<"bridge" | "direct_ip">("bridge");
  const [directIpError, setDirectIpError] = useState<boolean>(false);
  const [streamReloadKey, setStreamReloadKey] = useState<number>(0);

  const bridgeStreamUrl = `${bridgeBaseUrl}/api/stream/webcam?overlay=false&k=${streamReloadKey}`;
  const activeSrc =
    sourceMode === "direct_ip" && !directIpError ? webcamIpUrl : bridgeStreamUrl;

  return (
    <HudWindow
      winId="01"
      title="LIVE CAMERA"
      isMaximized={isMaximized}
      onToggleMaximize={onToggleMaximize}
      className={className}
      badge={
        <span className="px-2 py-0.5 rounded-md bg-neon/8 border border-neon/15 text-[10px] text-neonMuted">
          {hasWebcamFrame ? `#${webcamSeq}` : cameraMode.toUpperCase()}
        </span>
      }
      actions={
        <>
          <button
            onClick={() => {
              setDirectIpError(false);
              setSourceMode(sourceMode === "bridge" ? "direct_ip" : "bridge");
            }}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-md text-[10px] font-bold border transition-all ${
              sourceMode === "direct_ip" && !directIpError
                ? "bg-neon text-[#020605] border-neon"
                : "text-neon/80 bg-neon/8 border-neon/20 hover:bg-neon/20"
            }`}
            title="Toggle between ROS 2 stream and direct .env IP"
          >
            <Radio className="w-3 h-3" />
            <span>
              {sourceMode === "direct_ip" && !directIpError ? "IP" : "ROS2"}
            </span>
          </button>

          <button
            onClick={() => {
              setDirectIpError(false);
              setStreamReloadKey((k) => k + 1);
            }}
            className="w-7 h-7 rounded-md flex items-center justify-center text-neon/75 hover:text-[#020605] hover:bg-neon bg-neon/8 border border-neon/20 transition-all"
            title="Reload camera stream"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>

          <a
            href={webcamIpUrl}
            target="_blank"
            rel="noreferrer"
            className="w-7 h-7 rounded-md flex items-center justify-center text-neon/75 hover:text-[#020605] hover:bg-neon bg-neon/8 border border-neon/20 transition-all"
            title={`Open ${webcamIpUrl}`}
          >
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </>
      }
      bodyClassName="px-4 pb-4 pt-1 overflow-hidden"
    >
      <div className="relative w-full h-full min-h-[190px] lg:min-h-0 rounded-lg bg-black/80 border border-neon/15 flex items-center justify-center overflow-hidden">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={activeSrc}
          alt="Live Webcam Feed"
          onError={() => {
            if (sourceMode === "direct_ip" && !directIpError) {
              setDirectIpError(true);
            }
          }}
          className="w-full h-full object-contain block"
        />

        <span className="pointer-events-none absolute bottom-2.5 left-3 px-2.5 py-0.5 rounded-md bg-black/75 backdrop-blur border border-neon/20 text-[10px] text-neonSoft/80">
          {webcamIpUrl}
        </span>
      </div>
    </HudWindow>
  );
};
