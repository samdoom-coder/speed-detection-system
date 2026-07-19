import React, { useState } from "react";
import { X, Calendar, MapPin, Gauge, DollarSign, ShieldAlert, Printer, AlertTriangle } from "lucide-react";

interface Infraction {
  id: number;
  type: string;
  speed: number;
  lane: number;
  timestamp: string;
  color: string;
}

interface InfractionModalProps {
  infraction: Infraction | null;
  speedLimit: number;
  onClose: () => void;
}

export function InfractionModal({ infraction, speedLimit, onClose }: InfractionModalProps) {
  const [printed, setPrinted] = useState(false);

  if (!infraction) return null;

  const excessSpeed = infraction.speed - speedLimit;
  // Dynamic fine calculation: base $150 + $15 for every km/h over limit
  const fineAmount = 150 + excessSpeed * 15;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[#050505]/90 backdrop-blur-sm" id="infraction_ticket_modal">
      <div className="relative w-full max-w-2xl bg-[#0F0F0F] rounded border border-[#333] shadow-2xl overflow-hidden text-[#E0E0E0] flex flex-col max-h-[90vh]">
        
        {/* Modal Header */}
        <div className="px-6 py-4 bg-red-950/20 border-b border-[#333] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <ShieldAlert className="w-5 h-5 text-red-500" />
            <h3 className="font-mono font-bold text-sm text-red-400 tracking-wide uppercase">Speed Infraction Captured</h3>
          </div>
          <button
            onClick={onClose}
            className="p-1 hover:bg-[#222] rounded transition-all text-[#888] hover:text-white cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Scrollable Ticket Body */}
        <div className="flex-1 overflow-y-auto p-6 flex flex-col gap-6">
          
          {/* Main Visual: Camera Capture replication */}
          <div className="relative rounded border border-[#333] overflow-hidden bg-[#0A0A0A] aspect-[16/10] flex flex-col items-center justify-center">
            {/* Captured overlay elements */}
            <div className="absolute top-4 left-4 font-mono text-[9px] text-red-500 bg-black/80 px-2.5 py-1 rounded border border-[#222] flex flex-col gap-0.5">
              <span>CAMERA ID: HWY_OVERSPEED_C04</span>
              <span>GPS: 40.7128° N, 74.0060° W</span>
              <span>TIME: {infraction.timestamp}</span>
            </div>

            <div className="absolute bottom-4 right-4 bg-red-600 text-white font-mono font-bold px-3 py-1 text-[10px] uppercase tracking-wider rounded">
              Captured Frame
            </div>

            {/* Simulated Vector Car drawing */}
            <div className="flex flex-col items-center gap-4">
              <svg
                viewBox="0 0 100 60"
                className="w-40 h-24 drop-shadow-[0_4px_12px_rgba(231,76,60,0.3)]"
              >
                {/* Wheels */}
                <circle cx="25" cy="48" r="8" fill="#111" stroke="#e74c3c" strokeWidth="2" />
                <circle cx="75" cy="48" r="8" fill="#111" stroke="#e74c3c" strokeWidth="2" />
                <circle cx="25" cy="48" r="3" fill="#ffffff" />
                <circle cx="75" cy="48" r="3" fill="#ffffff" />
                {/* Body shape based on vehicle type */}
                {infraction.type === "car" && (
                  <path d="M 10 38 Q 15 24 30 22 L 70 22 Q 85 24 90 38 L 92 44 Q 92 46 88 46 L 12 46 Q 8 46 8 44 Z" fill={infraction.color} stroke="#000" strokeWidth="1.5" />
                )}
                {infraction.type === "truck" && (
                  <path d="M 8 46 L 8 20 Q 8 16 12 16 L 62 16 L 62 46 Z M 62 46 L 62 26 L 82 26 L 92 36 L 92 46 Z" fill={infraction.color} stroke="#000" strokeWidth="1.5" />
                )}
                {infraction.type === "bus" && (
                  <path d="M 8 46 L 8 16 L 88 16 Q 92 16 92 20 L 92 46 Z" fill={infraction.color} stroke="#000" strokeWidth="1.5" />
                )}
                {infraction.type === "motorcycle" && (
                  <path d="M 15 46 Q 30 16 50 16 Q 70 16 85 46 Z" fill={infraction.color} stroke="#000" strokeWidth="1.5" />
                )}
                {/* Windows for car */}
                {infraction.type === "car" && (
                  <path d="M 28 25 L 48 25 L 48 35 L 18 35 Z M 52 25 L 72 25 L 82 35 L 52 35 Z" fill="#000000" opacity="0.7" />
                )}
              </svg>
              <span className="text-[10px] font-mono font-semibold px-2.5 py-1 bg-[#141414] border border-[#222] rounded text-[#888]">
                VEHICLE: {infraction.color.toUpperCase()} {infraction.type.toUpperCase()}
              </span>
            </div>

            {/* Image Picture-in-picture Inset Crop representation */}
            <div className="absolute top-4 right-4 w-28 h-20 bg-black/90 border border-[#333] rounded overflow-hidden flex flex-col items-center justify-center shadow-lg">
              <span className="text-[8px] text-red-500 font-bold uppercase tracking-wider mb-1 font-mono">OCR Plate Crop</span>
              <div className="w-20 py-1 px-1 bg-white border border-slate-300 rounded font-mono text-center text-slate-800 font-extrabold text-[9px] tracking-widest uppercase">
                YOL0-{infraction.id}
              </div>
              <span className="text-[7px] text-slate-500 mt-1 font-mono">LANE {infraction.lane}</span>
            </div>

            {/* Target red box overlay */}
            <div className="absolute inset-x-12 inset-y-10 border-2 border-dashed border-red-600/40 pointer-events-none rounded" />
          </div>

          {/* Ticket Information grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            
            {/* Infraction Details Card */}
            <div className="p-4 bg-[#141414] rounded border border-[#222] flex flex-col gap-3">
              <h4 className="text-[10px] font-bold text-[#666] font-mono uppercase tracking-wider mb-1">Violation Details</h4>
              
              <div className="flex items-center gap-3">
                <div className="p-2 bg-red-950/20 border border-red-500/20 rounded text-red-400">
                  <Gauge className="w-4 h-4" />
                </div>
                <div>
                  <div className="text-[9px] text-[#666] font-mono uppercase">Captured Speed</div>
                  <div className="text-sm font-bold text-red-400 font-mono">
                    {infraction.speed} km/h <span className="text-xs font-normal text-slate-400">(Limit {speedLimit})</span>
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-3">
                <div className="p-2 bg-[#222] rounded text-[#888]">
                  <Calendar className="w-4 h-4" />
                </div>
                <div>
                  <div className="text-[9px] text-[#666] font-mono uppercase">Capture Timestamp</div>
                  <div className="text-sm font-semibold text-slate-300 font-mono">{infraction.timestamp}</div>
                </div>
              </div>

              <div className="flex items-center gap-3">
                <div className="p-2 bg-[#222] rounded text-[#888]">
                  <MapPin className="w-4 h-4" />
                </div>
                <div>
                  <div className="text-[9px] text-[#666] font-mono uppercase">Target Location</div>
                  <div className="text-sm font-semibold text-slate-300 font-mono">
                    Lane {infraction.lane} <span className="text-xs text-slate-500">({infraction.lane === 1 ? "Fast Lane" : infraction.lane === 2 ? "Middle" : "Slow Lane"})</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Penalty fine Details Card */}
            <div className="p-4 bg-[#141414] rounded border border-[#222] flex flex-col gap-3">
              <h4 className="text-[10px] font-bold text-[#666] font-mono uppercase tracking-wider mb-1">Administrative Fine</h4>
              
              <div className="flex items-center gap-3">
                <div className="p-2 bg-amber-950/20 border border-amber-500/20 rounded text-amber-400">
                  <DollarSign className="w-4 h-4" />
                </div>
                <div>
                  <div className="text-[9px] text-[#666] font-mono uppercase">Total Penalty Fine</div>
                  <div className="text-xl font-bold text-amber-400 font-mono">${fineAmount.toFixed(2)}</div>
                </div>
              </div>

              <div className="p-3 bg-amber-950/10 border border-amber-500/10 rounded flex gap-2 text-[11px] leading-relaxed text-amber-500/80">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <div>
                  Vehicle was tracked exceeding the configured speed limit by{" "}
                  <strong className="text-amber-500 font-mono">{excessSpeed} km/h</strong>. This penalty is generated under Section 404 Road safety code automatically.
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Modal Actions */}
        <div className="px-6 py-4 bg-[#141414] border-t border-[#333] flex items-center justify-between gap-3">
          <div>
            {printed && (
              <span className="text-[10px] text-green-400 font-mono uppercase font-bold animate-pulse">
                ✓ Sent to printer queue
              </span>
            )}
          </div>
          <div className="flex gap-2">
            <button
              onClick={() => {
                setPrinted(true);
                setTimeout(() => setPrinted(false), 3000);
              }}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-[#222] hover:bg-[#333] text-[#888] hover:text-white rounded border border-[#444] text-[10px] font-bold font-mono uppercase tracking-widest cursor-pointer transition-all active:scale-95"
            >
              <Printer className="w-3.5 h-3.5" />
              Print Ticket
            </button>
            <button
              onClick={onClose}
              className="px-4 py-1.5 bg-cyan-600 hover:bg-cyan-500 text-white rounded text-[10px] font-bold font-mono uppercase tracking-widest cursor-pointer transition-all active:scale-95"
            >
              Acknowledge
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
