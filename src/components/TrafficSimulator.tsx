import React, { useRef, useEffect, useState } from "react";
import { Play, Pause, Grid, Flame, RefreshCw, Layers } from "lucide-react";

interface VehicleSim {
  id: number;
  type: "car" | "motorcycle" | "bus" | "truck";
  color: string;
  speed: number; // km/h
  lane: number; // 1, 2, or 3
  y: number; // 0 to 450 (relative positions)
  x: number; // calculated based on lane and y perspective
  width: number;
  height: number;
  confidence: number;
  crossedLine1: boolean;
  crossedLine1Frame: number;
  crossedLine2: boolean;
  crossedLine2Frame: number;
  finalSpeed: number | null;
  history: { x: number; y: number }[];
  captured: boolean;
}

interface TrafficSimulatorProps {
  speedLimit: number;
  distanceMeters: number;
  confidenceThreshold: number;
  estimationMethod: "line_crossing" | "perspective_warp";
  showHeatmap: boolean;
  isPaused: boolean;
  setIsPaused: (val: boolean) => void;
  onVehicleCounted: (type: string, speed: number, lane: number) => void;
  onOverspeedInfraction: (infraction: {
    id: number;
    type: string;
    speed: number;
    lane: number;
    timestamp: string;
    color: string;
  }) => void;
}

export function TrafficSimulator({
  speedLimit,
  distanceMeters,
  confidenceThreshold,
  estimationMethod,
  showHeatmap,
  isPaused,
  setIsPaused,
  onVehicleCounted,
  onOverspeedInfraction,
}: TrafficSimulatorProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [frameCount, setFrameCount] = useState(0);
  const [showGrid, setShowGrid] = useState(true);

  // Constants for Canvas sizes (will draw on a 640x480 resolution canvas scale)
  const W = 640;
  const H = 480;

  // Track ID counter
  const nextIdRef = useRef(101);

  // Use refs for animation variables to prevent performance bottleneck and lag
  const vehiclesRef = useRef<VehicleSim[]>([]);
  const frameCountRef = useRef(0);

  // Props ref to keep values fresh in requestAnimationFrame loop without restarting it
  const propsRef = useRef({
    speedLimit,
    distanceMeters,
    confidenceThreshold,
    estimationMethod,
    showHeatmap,
    isPaused,
    onVehicleCounted,
    onOverspeedInfraction,
  });

  useEffect(() => {
    propsRef.current = {
      speedLimit,
      distanceMeters,
      confidenceThreshold,
      estimationMethod,
      showHeatmap,
      isPaused,
      onVehicleCounted,
      onOverspeedInfraction,
    };
  }, [speedLimit, distanceMeters, confidenceThreshold, estimationMethod, showHeatmap, isPaused, onVehicleCounted, onOverspeedInfraction]);

  const createVehicle = (initialY = 0, specificLane?: number): VehicleSim => {
    const types: ("car" | "motorcycle" | "bus" | "truck")[] = ["car", "car", "motorcycle", "bus", "truck"];
    const type = types[Math.floor(Math.random() * types.length)];
    const lane = specificLane || Math.floor(Math.random() * 4) + 1; // Support 4 lanes
    
    // Speed: cars go 60-115 km/h, trucks 50-75 km/h, bikes 70-120 km/h, buses 55-70 km/h
    let speed = 65 + Math.random() * 25;
    if (type === "truck") speed = 50 + Math.random() * 20;
    if (type === "bus") speed = 55 + Math.random() * 15;
    if (type === "motorcycle") speed = 75 + Math.random() * 45; // higher overspeed chance

    // Color palettes
    const colors = {
      car: ["#3498db", "#f1c40f", "#ecf0f1", "#95a5a6", "#2c3e50"],
      motorcycle: ["#e74c3c", "#1abc9c", "#f39c12"],
      bus: ["#f39c12", "#e67e22"],
      truck: ["#7f8c8d", "#34495e", "#bdc3c7"],
    };
    const color = colors[type][Math.floor(Math.random() * colors[type].length)];

    // Sizes
    const sizes = {
      car: { w: 32, h: 48 },
      motorcycle: { w: 16, h: 32 },
      bus: { w: 42, h: 75 },
      truck: { w: 44, h: 80 },
    };
    const { w, h } = sizes[type];

    // Artificial confidence rate for YOLO detection simulation
    const confidence = 0.55 + Math.random() * 0.43;

    // Correctly flag if initialized past Line A (y=220)
    const crossedLine1 = initialY >= 220;
    const crossedLine1Frame = crossedLine1 ? -1 : 0;

    return {
      id: nextIdRef.current++,
      type,
      color,
      speed: Math.round(speed),
      lane,
      y: initialY,
      x: 0,
      width: w,
      height: h,
      confidence: parseFloat(confidence.toFixed(2)),
      crossedLine1,
      crossedLine1Frame,
      crossedLine2: false,
      crossedLine2Frame: 0,
      finalSpeed: null,
      history: [],
      captured: false,
    };
  };

  // Initialize some vehicles
  useEffect(() => {
    if (vehiclesRef.current.length === 0) {
      vehiclesRef.current = [
        createVehicle(150, 1),
        createVehicle(50, 2),
        createVehicle(300, 3),
        createVehicle(200, 4), // 4th Lane vehicle
      ];
    }
  }, []);

  // Main simulation tick and render
  useEffect(() => {
    let animationId: number;

    const tick = () => {
      const { isPaused, speedLimit, distanceMeters, estimationMethod, onVehicleCounted, onOverspeedInfraction } = propsRef.current;
      if (isPaused) return;

      frameCountRef.current++;
      const currentFrame = frameCountRef.current;

      // Throttle setFrameCount to reduce React rendering overhead and prevent 60fps locking lag
      if (currentFrame % 15 === 0) {
        setFrameCount(currentFrame);
      }

      vehiclesRef.current = vehiclesRef.current.map((v) => {
        // Move vehicle downward: speed affects displacement
        // 1 km/h is roughly 0.04 pixels per frame
        const step = v.speed * 0.04;
        const nextY = v.y + step;

        // Virtual Line positions
        const line1Y = 220;
        const line2Y = 360;

        let crossed1 = v.crossedLine1;
        let crossed2 = v.crossedLine2;
        let c1Frame = v.crossedLine1Frame;
        let c2Frame = v.crossedLine2Frame;
        let finalSpeed = v.finalSpeed;
        let captured = v.captured;

        // Crossing LINE A (LINE1)
        if (!crossed1 && nextY >= line1Y) {
          crossed1 = true;
          c1Frame = currentFrame;
        }

        // Crossing LINE B (LINE2)
        if (crossed1 && !crossed2 && nextY >= line2Y) {
          crossed2 = true;
          c2Frame = currentFrame;

          // Compute speed
          if (estimationMethod === "line_crossing") {
            if (c1Frame > 0) {
              const framesTaken = c2Frame - c1Frame;
              if (framesTaken > 0) {
                // speed = distance / time
                // FPS is simulated at 60fps
                const timeSec = framesTaken / 60;
                const speedMps = distanceMeters / timeSec;
                finalSpeed = Math.round(speedMps * 3.6);
              } else {
                finalSpeed = v.speed;
              }
            } else {
              // Started below line 1, use direct actual speed to prevent frame division inaccuracy
              finalSpeed = v.speed;
            }
          } else {
            // Perspective warp is instant/real-time, so we give a slightly varying actual speed
            finalSpeed = Math.round(v.speed + (Math.random() * 3 - 1.5));
          }

          // Callback to count vehicle
          onVehicleCounted(v.type, finalSpeed, v.lane);

          // Handle Overspeed screenshot event
          if (finalSpeed > speedLimit && !captured) {
            captured = true;
            onOverspeedInfraction({
              id: v.id,
              type: v.type,
              speed: finalSpeed,
              lane: v.lane,
              timestamp: new Date().toLocaleTimeString(),
              color: v.color,
            });
          }
        }

        // Generate trajectory points
        const center = getPerspectiveCoord(v.lane, nextY);
        const history = [...v.history, center];
        if (history.length > 20) history.shift();

        return {
          ...v,
          y: nextY,
          x: center.x,
          crossedLine1: crossed1,
          crossedLine1Frame: c1Frame,
          crossedLine2: crossed2,
          crossedLine2Frame: c2Frame,
          finalSpeed,
          history,
          captured,
        };
      });

      // Filter out vehicles that went off screen
      vehiclesRef.current = vehiclesRef.current.filter((v) => v.y < H + 100);

      // Spawn new vehicles if count is low
      if (vehiclesRef.current.length < 5 && Math.random() < 0.02) {
        vehiclesRef.current.push(createVehicle(0));
      }
    };

    const render = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const { estimationMethod, showHeatmap, confidenceThreshold, speedLimit, distanceMeters } = propsRef.current;

      // Clear canvas
      ctx.fillStyle = "#1e293b";
      ctx.fillRect(0, 0, W, H);

      // Draw the road & sky separator line
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, W, 80);

      // Draw Road bounds (Perspective trapezoid)
      ctx.beginPath();
      ctx.moveTo(250, 80);
      ctx.lineTo(390, 80);
      ctx.lineTo(W + 100, H);
      ctx.lineTo(-100, H);
      ctx.closePath();
      ctx.fillStyle = "#334155";
      ctx.fill();

      // Draw grass landscape sides
      ctx.fillStyle = "#0f172a"; // dark grass for night traffic look
      ctx.fillRect(0, 80, 250, H);
      ctx.fillRect(390, 80, W, H);

      ctx.beginPath();
      ctx.moveTo(0, 80);
      ctx.lineTo(250, 80);
      ctx.lineTo(-100, H);
      ctx.closePath();
      ctx.fillStyle = "#0f172a";
      ctx.fill();

      ctx.beginPath();
      ctx.moveTo(390, 80);
      ctx.lineTo(W, 80);
      ctx.lineTo(W, H);
      ctx.lineTo(W + 100, H);
      ctx.closePath();
      ctx.fillStyle = "#0f172a";
      ctx.fill();

      // Draw shoulder markings (Solid white lines in perspective)
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(250, 80);
      ctx.lineTo(-100, H);
      ctx.moveTo(390, 80);
      ctx.lineTo(W + 100, H);
      ctx.stroke();

      // Draw perspective lane boundaries (Dashed line markings for 4 lanes, meaning 3 dividers)
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 2;
      ctx.setLineDash([15, 15]);
      
      // Divider 1: (285, 80) to (110, H)
      ctx.beginPath();
      ctx.moveTo(285, 80);
      ctx.lineTo(110, H);
      ctx.stroke();

      // Divider 2: (320, 80) to (320, H)
      ctx.beginPath();
      ctx.moveTo(320, 80);
      ctx.lineTo(320, H);
      ctx.stroke();

      // Divider 3: (355, 80) to (530, H)
      ctx.beginPath();
      ctx.moveTo(355, 80);
      ctx.lineTo(530, H);
      ctx.stroke();

      ctx.setLineDash([]); // Reset line dash

      // Optional: Draw Perspective Grid / Calibration Area (Method 2 Zone)
      if (estimationMethod === "perspective_warp" && showGrid) {
        ctx.strokeStyle = "rgba(52, 152, 219, 0.25)";
        ctx.fillStyle = "rgba(52, 152, 219, 0.03)";
        ctx.lineWidth = 1.5;

        ctx.beginPath();
        ctx.moveTo(270, 160);
        ctx.lineTo(370, 160);
        ctx.lineTo(580, 420);
        ctx.lineTo(60, 420);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();

        // Draw horizontal calibration steps
        for (let y = 160; y <= 420; y += 40) {
          const ratio = (y - 80) / (H - 80);
          const x1 = 250 - ratio * 350;
          const x2 = 390 + ratio * 450;
          
          ctx.beginPath();
          ctx.moveTo(x1 + (y - 160) * 0.1, y);
          ctx.lineTo(x2 - (y - 160) * 0.1, y);
          ctx.stroke();
        }
        
        ctx.fillStyle = "rgba(52, 152, 219, 0.8)";
        ctx.font = "bold 9px monospace";
        ctx.fillText("BEV CALIBRATION ZONE (30m)", 70, 415);
      }

      // Draw Virtual Lines (Method 1 Lines - Extended to perfectly span all 4 lanes!)
      if (estimationMethod === "line_crossing") {
        // Line A: Blue
        ctx.strokeStyle = "rgba(52, 152, 219, 0.85)";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(20, 220);
        ctx.lineTo(620, 220);
        ctx.stroke();
        ctx.fillStyle = "rgba(52, 152, 219, 0.9)";
        ctx.font = "bold 10px sans-serif";
        ctx.fillText(`LINE A (START) - ${distanceMeters}m INTERVAL`, 30, 212);

        // Line B: Purple
        ctx.strokeStyle = "rgba(155, 89, 182, 0.85)";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(10, 360);
        ctx.lineTo(630, 360);
        ctx.stroke();
        ctx.fillStyle = "rgba(155, 89, 182, 0.9)";
        ctx.fillText("LINE B (END)", 20, 352);
      }

      // Draw Heatmap Overlay
      if (showHeatmap) {
        ctx.fillStyle = "rgba(230, 126, 34, 0.15)";
        vehiclesRef.current.forEach((v) => {
          v.history.forEach((pt, i) => {
            const size = (i + 1) * 2;
            const grad = ctx.createRadialGradient(pt.x, pt.y, 1, pt.x, pt.y, size);
            grad.addColorStop(0, "rgba(241, 196, 15, 0.35)");
            grad.addColorStop(0.5, "rgba(230, 126, 34, 0.15)");
            grad.addColorStop(1, "rgba(230, 126, 34, 0)");
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, size, 0, Math.PI * 2);
            ctx.fill();
          });
        });
      }

      // Draw Vehicle Trajectories
      vehiclesRef.current.forEach((v) => {
        if (v.confidence < confidenceThreshold) return;

        if (v.history.length > 1) {
          ctx.strokeStyle = "rgba(241, 196, 15, 0.6)";
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(v.history[0].x, v.history[0].y);
          for (let i = 1; i < v.history.length; i++) {
            ctx.lineTo(v.history[i].x, v.history[i].y);
          }
          ctx.stroke();
        }
      });

      // Draw Vehicles
      vehiclesRef.current.forEach((v) => {
        if (v.confidence < confidenceThreshold) return;

        // Perspective scale: vehicles get bigger as y approaches H
        const perspectiveScale = 0.2 + (v.y / H) * 0.95;
        const currentW = v.width * perspectiveScale;
        const currentH = v.height * perspectiveScale;

        const center = getPerspectiveCoord(v.lane, v.y);
        const drawX = center.x - currentW / 2;
        const drawY = center.y - currentH / 2;

        // Is overspeeding color selection
        const speedVal = v.finalSpeed || v.speed;
        const isSpeeding = speedVal > speedLimit && v.crossedLine2;
        const borderCol = isSpeeding ? "#e74c3c" : "#2ecc71";

        // Draw dynamic bounding box (OpenCV-like)
        ctx.strokeStyle = borderCol;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.roundRect(drawX, drawY, currentW, currentH, 3);
        ctx.stroke();

        // Draw Center Point tracker dot
        ctx.fillStyle = borderCol;
        ctx.beginPath();
        ctx.arc(center.x, center.y, 4, 0, Math.PI * 2);
        ctx.fill();

        // Draw OCR details tag (OpenCV visual replication)
        const tagH = 28;
        const tagY = drawY - tagH;

        ctx.fillStyle = borderCol;
        ctx.fillRect(drawX, tagY, currentW, tagH);

        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 9px monospace";
        ctx.fillText(`ID:${v.id} ${v.type.toUpperCase()}`, drawX + 4, tagY + 11);

        const displayedSpeed = v.crossedLine1 
          ? (v.crossedLine2 ? `${speedVal} km/h` : "Estimating...") 
          : "YOLO Tracker";
        ctx.fillText(displayedSpeed, drawX + 4, tagY + 23);

        // Warning Badge above tag
        if (isSpeeding) {
          ctx.fillStyle = "#e74c3c";
          ctx.font = "bold 9px sans-serif";
          ctx.fillText("⚠️ OVERSPEED", drawX, drawY - tagH - 5);
        }
      });

      // HUD overlay (HUD layout generated dynamically)
      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.fillRect(15, 15, 185, 115);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.15)";
      ctx.strokeRect(15, 15, 185, 115);

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "bold 10px sans-serif";
      ctx.fillText("YOLO VIDEO PIPELINE", 25, 32);

      ctx.fillStyle = "rgba(255, 255, 255, 0.5)";
      ctx.fillText("Source:", 25, 52);
      ctx.fillStyle = "#3498db";
      ctx.fillText("videos/input.mp4", 80, 52);

      ctx.fillStyle = "rgba(255, 255, 255, 0.5)";
      ctx.fillText("Decoder:", 25, 70);
      ctx.fillStyle = "#2ecc71";
      ctx.fillText("OpenCV (Headless)", 80, 70);

      ctx.fillStyle = "rgba(255, 255, 255, 0.5)";
      ctx.fillText("Tracker:", 25, 88);
      ctx.fillStyle = "#2ecc71";
      ctx.fillText("ByteTrack (YOLO)", 80, 88);

      ctx.fillStyle = "rgba(255, 255, 255, 0.5)";
      ctx.fillText("Core FPS:", 25, 106);
      ctx.fillStyle = "#f1c40f";
      ctx.fillText(isPaused ? "0.0" : "59.2", 80, 106);
    };

    // Helper: calculate perspective coordinate
    const getPerspectiveCoord = (lane: number, y: number): { x: number; y: number } => {
      // ratio goes from 0 at y=80 to 1 at y=480
      const ratio = (y - 80) / (H - 80);
      
      // Horizon bounds at y=80 (from 250 to 390)
      const horizonLeft = 250;
      const horizonRight = 390;
      
      // Bottom bounds at y=480 (from -100 to 740)
      const bottomLeft = -100;
      const bottomRight = W + 100;

      // Project edge bounds
      const currentLeft = horizonLeft + ratio * (bottomLeft - horizonLeft);
      const currentRight = horizonRight + ratio * (bottomRight - horizonRight);
      const roadWidth = currentRight - currentLeft;

      // Split road width into 4 lanes
      const laneWidth = roadWidth / 4;
      
      // Center of selected lane
      const x = currentLeft + (lane - 1) * laneWidth + laneWidth / 2;
      return { x, y };
    };

    const loop = () => {
      tick();
      render();
      animationId = requestAnimationFrame(loop);
    };

    animationId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(animationId);
  }, []);

  return (
    <div className="flex flex-col gap-3">
      {/* Simulation Box */}
      <div className="relative rounded border border-[#333] shadow-2xl overflow-hidden bg-[#0A0A0A] max-w-full">
        {/* Canvas Element */}
        <canvas
          ref={canvasRef}
          width={W}
          height={H}
          className="w-full h-auto aspect-[4/3] block object-cover"
        />

        {/* Live overlay banner */}
        <div className="absolute top-4 right-4 flex items-center gap-1.5 px-2.5 py-1 bg-red-600 text-white rounded text-[9px] font-bold tracking-wider uppercase font-mono animate-pulse">
          <div className="w-1.5 h-1.5 bg-white rounded-full" />
          Processing
        </div>
      </div>

      {/* Manual controllers */}
      <div className="flex items-center justify-between bg-[#141414] border border-[#333] px-4 py-2.5 rounded">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setIsPaused(!isPaused)}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded font-mono font-bold text-[10px] tracking-wider uppercase transition-all cursor-pointer ${
              isPaused
                ? "bg-emerald-600 hover:bg-emerald-500 text-white active:scale-95"
                : "bg-amber-600 hover:bg-amber-500 text-white active:scale-95"
            }`}
          >
            {isPaused ? <Play className="w-3 h-3 fill-white" /> : <Pause className="w-3 h-3 fill-white" />}
            {isPaused ? "Resume" : "Pause"}
          </button>

          <button
            onClick={() => {
              vehiclesRef.current = [];
              frameCountRef.current = 0;
              setFrameCount(0);
            }}
            className="flex items-center gap-1.5 px-3 py-1.5 bg-[#222] hover:bg-[#333] text-[#888] hover:text-white rounded font-mono font-bold text-[10px] tracking-wider uppercase border border-[#444] cursor-pointer active:scale-95"
          >
            <RefreshCw className="w-3 h-3" />
            Reset Stream
          </button>
        </div>

        <div className="flex items-center gap-3">
          {estimationMethod === "perspective_warp" && (
            <button
              onClick={() => setShowGrid(!showGrid)}
              className={`flex items-center gap-1 px-2 py-1 rounded border text-[9px] font-mono font-bold uppercase transition-all cursor-pointer ${
                showGrid
                  ? "bg-cyan-950/40 text-cyan-400 border-cyan-500/30"
                  : "bg-[#222] text-[#666] border-[#333]"
              }`}
            >
              <Grid className="w-3 h-3" />
              Grid
            </button>
          )}

          <div className="text-[#666] text-[10px] font-mono">
            FRAME: <span className="text-[#888] font-bold">{frameCount}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
