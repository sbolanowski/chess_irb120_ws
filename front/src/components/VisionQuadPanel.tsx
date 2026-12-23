"use client";

import React, { useState } from "react";
import { RefreshCw } from "lucide-react";
import { HudWindow } from "@/components/HudWindow";

const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
const PIECE_GLYPHS: Record<string, string> = {
  K: "♚",
  Q: "♛",
  R: "♜",
  B: "♝",
  N: "♞",
  P: "♟",
};

interface RectifiedWindowProps {
  bridgeBaseUrl: string;
  rectifiedSeq: number;
  boardMetadata: any | null;
  isMaximized?: boolean;
  onToggleMaximize?: () => void;
  className?: string;
}

export const RectifiedWindow: React.FC<RectifiedWindowProps> = ({
  bridgeBaseUrl,
  rectifiedSeq,
  boardMetadata,
  isMaximized = false,
  onToggleMaximize,
  className = "",
}) => {
  const [reloadKey, setReloadKey] = useState<number>(0);
  const rectifiedImgUrl = `${bridgeBaseUrl}/api/frame/rectified?seq=${rectifiedSeq}&k=${reloadKey}`;

  const occCount: number = boardMetadata?.pieces_count ?? 0;
  const occWhite: number = boardMetadata?.white_count ?? 0;
  const occBlack: number = boardMetadata?.black_count ?? 0;

  return (
    <HudWindow
      winId="02"
      title="RECTIFIED BOARD"
      isMaximized={isMaximized}
      onToggleMaximize={onToggleMaximize}
      className={className}
      badge={
        <span className="px-2 py-0.5 rounded-md bg-neon/8 border border-neon/15 text-[10px] text-neonMuted">
          {occCount}p · W{occWhite}/B{occBlack}
        </span>
      }
      actions={
        <button
          onClick={() => setReloadKey((k) => k + 1)}
          className="w-7 h-7 rounded-md flex items-center justify-center text-neon/75 hover:text-[#020605] hover:bg-neon bg-neon/8 border border-neon/20 transition-all"
          title="Refresh rectified frame"
        >
          <RefreshCw className="w-3.5 h-3.5" />
        </button>
      }
      bodyClassName="px-4 pb-4 pt-1 items-center justify-center overflow-hidden"
    >
      <div className="w-full h-full min-h-[200px] lg:min-h-0 rounded-lg bg-black/75 border border-neon/15 p-2 flex items-center justify-center overflow-hidden">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={rectifiedImgUrl}
          alt="Rectified 800x800 Board"
          className="max-w-full max-h-full object-contain rounded-md block"
        />
      </div>
    </HudWindow>
  );
};

interface DigitalBoardWindowProps {
  boardState: any | null;
  currentMove: any | null;
  isMaximized?: boolean;
  onToggleMaximize?: () => void;
  className?: string;
}

export const DigitalBoardWindow: React.FC<DigitalBoardWindowProps> = ({
  boardState,
  currentMove,
  isMaximized = false,
  onToggleMaximize,
  className = "",
}) => {
  const pieceGrid: string[][] =
    boardState?.grid ||
    Array.from({ length: 8 }, () => Array(8).fill("."));

  let digitalWhite = 0;
  let digitalBlack = 0;
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const ch = pieceGrid[r]?.[c];
      if (ch && ch !== "." && /^[a-zA-Z]$/.test(ch)) {
        if (ch === ch.toUpperCase()) digitalWhite++;
        else digitalBlack++;
      }
    }
  }

  const fromSq = currentMove?.from_square || null;
  const toSq = currentMove?.to_square || null;

  return (
    <HudWindow
      winId="03"
      title="DIGITAL BOARD"
      rounded="3xl"
      isMaximized={isMaximized}
      onToggleMaximize={onToggleMaximize}
      className={className}
      badge={
        <span className="px-2.5 py-0.5 rounded-md bg-neon/8 border border-neon/15 text-[10px] text-neonMuted">
          {digitalWhite + digitalBlack} pieces · W{digitalWhite} / B{digitalBlack}
        </span>
      }
      bodyClassName="px-5 pb-5 pt-2 items-center justify-center overflow-hidden"
    >
      <div className="w-full h-full min-h-[260px] lg:min-h-0 flex items-center justify-center overflow-hidden">
        <div className="h-full max-h-full max-w-full aspect-square p-2 rounded-xl bg-[#030A08]/90 border border-neon/25">
          <div className="w-full h-full grid grid-cols-8 grid-rows-8 gap-[2px] rounded-md overflow-hidden">
            {pieceGrid.map((row, rIdx) =>
              row.map((ch, cIdx) => {
                const sqName = `${FILES[cIdx]}${8 - rIdx}`;
                const isLight = (rIdx + cIdx) % 2 === 0;
                const isFrom = fromSq === sqName;
                const isTo = toSq === sqName;
                const hasPiece = ch && ch !== "." && /^[a-zA-Z]$/.test(ch);
                const isWhitePiece = hasPiece && ch === ch.toUpperCase();
                const glyph = hasPiece ? PIECE_GLYPHS[ch.toUpperCase()] || ch : "";

                let bgStyle = isLight ? "#0F342B" : "#061813";
                if (isFrom) bgStyle = "rgba(255, 184, 77, 0.36)";
                if (isTo) bgStyle = "rgba(43, 255, 178, 0.36)";

                return (
                  <div
                    key={`dig-${rIdx}-${cIdx}`}
                    style={{ backgroundColor: bgStyle }}
                    className={`relative rounded-[4px] flex items-center justify-center select-none transition-colors ${
                      isFrom
                        ? "ring-1 ring-amberHud"
                        : isTo
                        ? "ring-1 ring-neon"
                        : ""
                    }`}
                    title={`${sqName}${hasPiece ? ` (${ch})` : ""}`}
                  >
                    {cIdx === 0 && (
                      <span className="absolute top-0.5 left-1 text-[9px] font-bold text-neon/45 leading-none">
                        {8 - rIdx}
                      </span>
                    )}
                    {rIdx === 7 && (
                      <span className="absolute bottom-0.5 right-1 text-[9px] font-bold text-neon/45 leading-none">
                        {FILES[cIdx]}
                      </span>
                    )}
                    {hasPiece && (
                      <span
                        className={`leading-none ${
                          isMaximized
                            ? "text-[clamp(2rem,6vh,4.5rem)]"
                            : "text-[clamp(1.3rem,3.4vh,2.9rem)]"
                        } ${
                          isWhitePiece
                            ? "text-[#ecfff8]"
                            : "text-[#050d0a] [-webkit-text-stroke:1px_rgba(43,255,178,0.65)]"
                        }`}
                      >
                        {glyph}
                      </span>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>
    </HudWindow>
  );
};

/* Compatibility wrapper */
export const VisionQuadPanel: React.FC<{
  bridgeBaseUrl: string;
  rectifiedSeq: number;
  boardMetadata: any | null;
  boardState: any | null;
  currentMove: any | null;
}> = ({ bridgeBaseUrl, rectifiedSeq, boardMetadata, boardState, currentMove }) => (
  <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 h-full min-h-0">
    <RectifiedWindow
      bridgeBaseUrl={bridgeBaseUrl}
      rectifiedSeq={rectifiedSeq}
      boardMetadata={boardMetadata}
    />
    <DigitalBoardWindow boardState={boardState} currentMove={currentMove} />
  </div>
);
