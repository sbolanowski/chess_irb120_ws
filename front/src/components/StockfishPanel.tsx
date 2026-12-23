"use client";

import React, { useState } from "react";
import {
  ArrowRight,
  Swords,
  CheckCircle2,
  Clock,
  Copy,
  Check,
} from "lucide-react";
import { HudWindow } from "@/components/HudWindow";

interface StockfishPanelProps {
  stockfishData: {
    current_move: any | null;
    move_history: any[];
    total_moves: number;
  } | null;
  boardState: any | null;
  envConfig: any | null;
  isMaximized?: boolean;
  onToggleMaximize?: () => void;
  className?: string;
}

type EngineTab = "move" | "log" | "fen";

function formatXyz(xyz: number[] | null | undefined): string {
  if (!xyz || xyz.length < 3) return "PENDING_CAL";
  return `${Number(xyz[0]).toFixed(1)}, ${Number(xyz[1]).toFixed(1)}, ${Number(
    xyz[2]
  ).toFixed(1)} mm`;
}

function formatPx(px: number[] | null | undefined): string {
  if (!px || px.length < 2) return "--";
  return `${Number(px[0]).toFixed(0)}, ${Number(px[1]).toFixed(0)} px`;
}

export const StockfishPanel: React.FC<StockfishPanelProps> = ({
  stockfishData,
  boardState,
  envConfig,
  isMaximized = false,
  onToggleMaximize,
  className = "",
}) => {
  const [activeTab, setActiveTab] = useState<EngineTab>("move");
  const [copied, setCopied] = useState<boolean>(false);

  const move = stockfishData?.current_move || null;
  const history = stockfishData?.move_history || [];
  const motions: any[] = move?.motions || [];

  const activeFen =
    move?.fen_after ||
    boardState?.fen ||
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

  const copyFen = () => {
    if (typeof navigator !== "undefined" && navigator.clipboard) {
      navigator.clipboard.writeText(activeFen).catch(() => {});
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    }
  };

  return (
    <HudWindow
      winId="04"
      title="STOCKFISH"
      isMaximized={isMaximized}
      onToggleMaximize={onToggleMaximize}
      className={className}
      actions={
        <div className="flex items-center p-0.5 rounded-lg border border-neon/20 bg-black/55 text-[10px]">
          {(
            [
              { id: "move", label: "MOVE" },
              { id: "log", label: `HISTORY (${history.length})` },
              { id: "fen", label: "FEN" },
            ] as const
          ).map(({ id, label }) => (
            <button
              key={id}
              onClick={() => setActiveTab(id)}
              className={`px-2 py-0.5 rounded-md font-bold tracking-wider transition-all ${
                activeTab === id
                  ? "bg-neon text-[#020605]"
                  : "text-neon/70 hover:text-neon"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      }
      bodyClassName="px-4 pb-4 pt-2 overflow-y-auto gap-4"
    >
      {/* TAB 1: CURRENT MOVE & MOTIONS */}
      {activeTab === "move" && (
        <>
          {move ? (
            <div className="space-y-4">
              {/* Futuristic Hero Move Pill Card */}
              <div
                className={`p-4 rounded-xl border ${
                  move.is_capture
                    ? "border-crimsonHud/40 bg-crimsonHud/10"
                    : "border-neon/25 bg-neon/[0.06]"
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-3.5">
                  <div className="flex items-center gap-2.5">
                    <span className="px-2.5 py-1 rounded-md bg-neon text-[#020605] font-black text-sm tracking-wider">
                      {move.uci_move}
                    </span>
                    <span className="flex items-center gap-1.5 text-sm font-bold">
                      <span className="text-amberHud">{move.from_square}</span>
                      <ArrowRight className="w-3.5 h-3.5 text-neonMuted" />
                      <span className="text-neon">{move.to_square}</span>
                    </span>
                  </div>

                  {move.is_capture ? (
                    <span className="flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-bold bg-crimsonHud/20 text-crimsonHud border border-crimsonHud/40">
                      <Swords className="w-3 h-3" />
                      <span>CAP×{move.num_motions || 2}</span>
                    </span>
                  ) : (
                    <span className="px-2 py-0.5 rounded-md text-[10px] font-bold bg-neon/12 text-neon border border-neon/25">
                      1 STEP
                    </span>
                  )}
                </div>

                {/* Clean 3-stat row (no nested boxes!) */}
                <div className="grid grid-cols-3 gap-2 pt-3 border-t border-neon/12 text-[11px]">
                  <div>
                    <div className="text-[9px] tracking-widest text-neonMuted">PIECE</div>
                    <div className="font-bold text-neonSoft truncate mt-0.5">
                      {move.piece_name}
                    </div>
                  </div>
                  <div>
                    <div className="text-[9px] tracking-widest text-neonMuted">ARUCO</div>
                    <div className="font-bold text-cyberCyan mt-0.5">
                      #{move.aruco_id ?? "--"}
                    </div>
                  </div>
                  <div>
                    <div className="text-[9px] tracking-widest text-neonMuted">HEIGHT</div>
                    <div className="font-bold text-neon mt-0.5">
                      {Number(move.piece_height_mm ?? 133.0).toFixed(0)} mm
                    </div>
                  </div>
                </div>
              </div>

              {/* Sub-motions */}
              <div className="space-y-3">
                {motions.map((m: any, idx: number) => {
                  const isElim = m.motion_type === "eliminate";
                  return (
                    <div
                      key={`motion-${idx}`}
                      className={`p-3.5 rounded-lg border text-[11px] space-y-2.5 ${
                        isElim
                          ? "border-crimsonHud/30 bg-crimsonHud/[0.06]"
                          : "border-neon/15 bg-black/45"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className={`font-bold uppercase tracking-wider text-[10px] ${
                            isElim ? "text-crimsonHud" : "text-neon"
                          }`}
                        >
                          {m.motion_index || idx + 1}/{motions.length} ·{" "}
                          {isElim ? "DISCARD" : "MOVE"} ({m.piece_name})
                        </span>
                        <span className="text-[10px] text-neonMuted">
                          h={Number(m.piece_height_mm ?? 133.0).toFixed(0)}mm
                        </span>
                      </div>

                      <div className="space-y-1.5 text-[11px]">
                        <div className="flex items-center justify-between gap-2 px-3 py-1.5 rounded-md bg-black/55">
                          <span className="text-amberHud font-bold">
                            {m.from_square}
                          </span>
                          <span className="text-neonSoft/90 truncate">
                            {formatXyz(m.from_robot_xyz_mm)}
                          </span>
                          <span className="text-[10px] text-neonMuted shrink-0">
                            {formatPx(m.from_raw_px)}
                          </span>
                        </div>

                        <div className="flex items-center justify-between gap-2 px-3 py-1.5 rounded-md bg-black/55">
                          <span className="text-neon font-bold">
                            {m.to_square === "discard" ? "DISCARD" : m.to_square}
                          </span>
                          <span className="text-neonSoft/90 truncate">
                            {formatXyz(m.to_robot_xyz_mm)}
                          </span>
                          <span className="text-[10px] text-neonMuted shrink-0">
                            {formatPx(m.to_raw_px)}
                          </span>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="flex-1 flex flex-col items-center justify-center rounded-lg border border-dashed border-neon/18 bg-black/30 p-6 text-center gap-2.5">
              <div className="w-10 h-10 rounded-lg border border-neon/30 bg-neon/10 flex items-center justify-center text-neon text-lg">
                ♟
              </div>
              <div className="text-xs font-bold tracking-[0.2em] text-neon">
                ENGINE READY
              </div>
              <div className="text-[11px] text-neonMuted">
                {(envConfig?.player_color || "white").toUpperCase()} vs{" "}
                {(envConfig?.robot_color || "black").toUpperCase()}
              </div>
            </div>
          )}
        </>
      )}

      {/* TAB 2: MOVE HISTORY LOG */}
      {activeTab === "log" && (
        <div className="space-y-2 text-[11px]">
          {history.length === 0 ? (
            <div className="p-6 rounded-lg text-center text-neonMuted border border-dashed border-neon/18">
              No moves yet
            </div>
          ) : (
            history.map((hItem, idx) => (
              <div
                key={`hist-${hItem.step}-${idx}`}
                className="px-3.5 py-2.5 rounded-lg bg-black/45 border border-neon/15 flex items-center justify-between gap-2.5"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <span className="text-neonMuted text-[10px]">#{hItem.step}</span>
                  <span className="px-2 py-0.5 rounded-md bg-neon/15 text-neon font-bold text-[10px]">
                    {hItem.uci_move}
                  </span>
                  <span className="text-neonSoft truncate">
                    {hItem.piece_name}
                  </span>
                  {hItem.is_capture && (
                    <span className="text-crimsonHud font-bold text-[10px]">
                      ×{hItem.captured_piece_name}
                    </span>
                  )}
                </div>
                {hItem.robot_confirmed ? (
                  <CheckCircle2 className="w-4 h-4 text-neon shrink-0" />
                ) : (
                  <Clock className="w-4 h-4 text-amberHud animate-spin shrink-0" />
                )}
              </div>
            ))
          )}
        </div>
      )}

      {/* TAB 3: FEN & SIDES */}
      {activeTab === "fen" && (
        <div className="space-y-3 text-[11px]">
          <div className="flex items-center justify-between gap-2">
            <span className="text-neonMuted text-[10px] tracking-wider">
              HUMAN{" "}
              <strong className="text-neon uppercase">
                {envConfig?.player_color || "white"}
              </strong>{" "}
              · ROBOT{" "}
              <strong className="text-cyberCyan uppercase">
                {envConfig?.robot_color || "black"}
              </strong>
            </span>
            <button
              onClick={copyFen}
              className="flex items-center gap-1.5 px-3 py-1 rounded-md border border-neon/35 bg-neon/10 text-neon hover:bg-neon hover:text-[#020605] transition-all text-[10px] font-bold"
            >
              {copied ? (
                <>
                  <Check className="w-3 h-3" />
                  <span>COPIED</span>
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" />
                  <span>COPY</span>
                </>
              )}
            </button>
          </div>

          <div className="p-3.5 rounded-lg bg-black/55 border border-neon/20 text-neon break-all leading-relaxed">
            <div className="text-[9px] tracking-widest text-neonMuted mb-1">
              ACTIVE FEN
            </div>
            {activeFen}
          </div>

          {move?.fen_before && (
            <div className="p-3.5 rounded-lg bg-black/40 border border-neon/12 text-neonMuted break-all leading-relaxed">
              <div className="text-[9px] tracking-widest mb-1">PREVIOUS FEN</div>
              {move.fen_before}
            </div>
          )}
        </div>
      )}
    </HudWindow>
  );
};
