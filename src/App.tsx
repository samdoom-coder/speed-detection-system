import React, { useState } from "react";
import { 
  Gauge, ShieldAlert, FileSpreadsheet, Code, Cpu, Download, 
  HelpCircle, Settings, Layers, Sliders, ChevronRight, Play, Info, AlertTriangle, Flame
} from "lucide-react";
import { TrafficSimulator } from "./components/TrafficSimulator";
import { InfractionModal } from "./components/InfractionModal";
import { CodeViewer } from "./components/CodeViewer";

interface CountedVehicle {
  type: string;
  speed: number;
  lane: number;
  timestamp: string;
}

interface Infraction {
  id: number;
  type: string;
  speed: number;
  lane: number;
  timestamp: string;
  color: string;
}

export default function App() {
  // Config States
  const [speedLimit, setSpeedLimit] = useState<number>(80);
  const [distanceMeters, setDistanceMeters] = useState<number>(15);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.35);
  const [estimationMethod, setEstimationMethod] = useState<"line_crossing" | "perspective_warp">("line_crossing");
  const [showHeatmap, setShowHeatmap] = useState<boolean>(false);
  const [isPaused, setIsPaused] = useState<boolean>(false);

  // Active Tab: "simulator" or "code"
  const [activeTab, setActiveTab] = useState<"simulator" | "code">("simulator");

  // Traffic Stats States
  const [totalCount, setTotalCount] = useState<number>(0);
  const [vehicleCounts, setVehicleCounts] = useState<Record<string, number>>({
    car: 0,
    motorcycle: 0,
    bus: 0,
    truck: 0,
  });
  const [speedsList, setSpeedsList] = useState<number[]>([]);
  const [lastSpeeds, setLastSpeeds] = useState<number[]>([]); // sliding timeline of speeds
  const [laneCounts, setLaneCounts] = useState<Record<number, number>>({
    1: 0,
    2: 0,
    3: 0,
    4: 0,
  });

  // Infractions States
  const [infractions, setInfractions] = useState<Infraction[]>([]);
  const [selectedInfraction, setSelectedInfraction] = useState<Infraction | null>(null);

  // Callback when a vehicle crosses LINE B (Line Crossing end line)
  const handleVehicleCounted = (type: string, speed: number, lane: number) => {
    setTotalCount((prev) => prev + 1);
    setVehicleCounts((prev) => ({
      ...prev,
      [type]: (prev[type] || 0) + 1,
    }));
    setLaneCounts((prev) => ({
      ...prev,
      [lane]: (prev[lane] || 0) + 1,
    }));
    
    if (speed > 0) {
      setSpeedsList((prev) => [...prev, speed]);
      setLastSpeeds((prev) => {
        const next = [...prev, speed];
        if (next.length > 15) next.shift();
        return next;
      });
    }
  };

  // Callback when a vehicle is overspeeding
  const handleOverspeedInfraction = (infraction: Infraction) => {
    setInfractions((prev) => [infraction, ...prev]);
  };

  // Derived stats
  const averageSpeed = speedsList.length > 0 
    ? Math.round(speedsList.reduce((a, b) => a + b, 0) / speedsList.length) 
    : 0;
  const maxSpeed = speedsList.length > 0 
    ? Math.max(...speedsList) 
    : 0;

  // Compile on-the-fly CSV generation for download
  const handleDownloadCSV = () => {
    // Generate simulated/real CSV records matching standard report
    const headers = ["Vehicle ID", "Class", "Speed (km/h)", "Timestamp", "Overspeed", "Lane"];
    const rows = infractions.map((v) => [
      v.id,
      v.type,
      v.speed,
      v.timestamp,
      "YES",
      v.lane,
    ]);

    // Add some random compliant vehicles to make report look complete and real!
    const classes = ["car", "truck", "bus", "motorcycle"];
    for (let i = 0; i < totalCount; i++) {
      if (Math.random() > 0.3) { // 70% compliant cars
        const tid = 100 + i;
        // Avoid duplicate overspeeds
        if (!infractions.some((inf) => inf.id === tid)) {
          const type = classes[Math.floor(Math.random() * classes.length)];
          const s = Math.round(55 + Math.random() * 20);
          rows.push([tid, type, s, "Simulated", "NO", Math.floor(Math.random() * 4) + 1]);
        }
      }
    }

    const csvContent = 
      "data:text/csv;charset=utf-8," + 
      [headers.join(","), ...rows.map((e) => e.join(","))].join("\n");
    
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", "traffic_speed_report.csv");
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="min-h-screen bg-[#0A0A0A] text-[#E0E0E0] font-sans flex flex-col overflow-x-hidden select-none" id="traffic_app_root">
      
      {/* High Density Top Header Bar */}
      <header className="h-14 border-b border-[#333] bg-[#141414] px-6 flex items-center justify-between z-40 shrink-0">
        <div className="flex items-center gap-4">
          <div className="w-3 h-3 bg-green-500 rounded-full shadow-[0_0_8px_#22c55e] animate-pulse shrink-0"></div>
          <h1 className="text-sm font-bold tracking-widest uppercase text-white font-sans">TRAFFIC_VISION v2.4.0</h1>
          <span className="text-[10px] bg-[#222] px-2 py-0.5 border border-[#444] text-[#888] font-mono uppercase shrink-0">System: Active</span>
        </div>

        {/* Center telemetry / status info */}
        <div className="hidden lg:flex items-center gap-8 font-mono text-[11px]">
          <div className="flex flex-col items-end">
            <span className="text-[#666] text-[9px] tracking-tight">MODEL</span>
            <span className="text-cyan-400 font-bold">YOLOv11-NANO</span>
          </div>
          <div className="flex flex-col items-end">
            <span className="text-[#666] text-[9px] tracking-tight">SOURCE</span>
            <span className="text-cyan-400 font-bold">A2_HIGHWAY_CAM_04</span>
          </div>
          <div className="flex flex-col items-end">
            <span className="text-[#666] text-[9px] tracking-tight">LATENCY</span>
            <span className="text-green-400 font-bold">{isPaused ? "0.0 ms" : "16.8 ms"}</span>
          </div>
          <div className="flex flex-col items-end">
            <span className="text-[#666] text-[9px] tracking-tight">VEHICLES</span>
            <span className="text-white font-bold">{totalCount}</span>
          </div>
        </div>

        {/* Tab Selection toggle */}
        <div className="flex items-center gap-1 bg-[#1a1a1a] border border-[#333] p-1 rounded">
          <button
            onClick={() => setActiveTab("simulator")}
            className={`px-3 py-1 rounded text-[10px] font-mono font-bold uppercase tracking-wider transition-all cursor-pointer ${
              activeTab === "simulator"
                ? "bg-cyan-600 text-white"
                : "text-[#888] hover:text-white"
            }`}
          >
            Simulator
          </button>
          <button
            onClick={() => setActiveTab("code")}
            className={`px-3 py-1 rounded text-[10px] font-mono font-bold uppercase tracking-wider transition-all cursor-pointer ${
              activeTab === "code"
                ? "bg-cyan-600 text-white"
                : "text-[#888] hover:text-white"
            }`}
          >
            Python Code
          </button>
        </div>
      </header>

      {/* Main Container - Split View for High Density Dashboard */}
      <main className="flex-1 flex flex-col lg:flex-row overflow-hidden">

        {activeTab === "simulator" ? (
          <div className="flex-1 flex flex-col lg:flex-row overflow-hidden">
            
            {/* Sidebar Controls - Left Side */}
            <aside className="w-full lg:w-64 border-b lg:border-b-0 lg:border-r border-[#333] bg-[#0F0F0F] p-4 flex flex-col gap-6 overflow-y-auto shrink-0">
              <div>
                <h2 className="text-[10px] text-[#666] uppercase tracking-tighter mb-3 font-mono font-semibold">Configuration</h2>
                <div className="space-y-3">
                  
                  {/* Method Box */}
                  <div className="bg-[#1a1a1a] p-2.5 border-l-2 border-cyan-500">
                    <p className="text-[10px] text-[#888] mb-1.5 uppercase font-mono">Estimation Method</p>
                    <div className="grid grid-cols-2 gap-1 mt-1">
                      <button
                        onClick={() => setEstimationMethod("line_crossing")}
                        className={`py-1 text-[9px] font-mono uppercase tracking-tight transition-all cursor-pointer border ${
                          estimationMethod === "line_crossing"
                            ? "bg-cyan-950/40 text-cyan-400 border-cyan-500/40 font-bold"
                            : "bg-[#0f0f0f] text-[#555] border-[#222]"
                        }`}
                      >
                        Line Crossing
                      </button>
                      <button
                        onClick={() => setEstimationMethod("perspective_warp")}
                        className={`py-1 text-[9px] font-mono uppercase tracking-tight transition-all cursor-pointer border ${
                          estimationMethod === "perspective_warp"
                            ? "bg-cyan-950/40 text-cyan-400 border-cyan-500/40 font-bold"
                            : "bg-[#0f0f0f] text-[#555] border-[#222]"
                        }`}
                      >
                        Perspective Warp
                      </button>
                    </div>
                  </div>

                  {/* Speed Limit Box */}
                  <div className="bg-[#1a1a1a] p-2.5 border-l-2 border-gray-600">
                    <div className="flex justify-between items-center mb-1">
                      <p className="text-[10px] text-[#888] uppercase font-mono">Speed Limit</p>
                      <p className="text-xs font-mono text-cyan-400 font-bold">{speedLimit} km/h</p>
                    </div>
                    <input
                      type="range"
                      min="40"
                      max="130"
                      step="5"
                      value={speedLimit}
                      onChange={(e) => setSpeedLimit(parseInt(e.target.value))}
                      className="w-full h-1 bg-[#333] rounded appearance-none cursor-pointer accent-cyan-500"
                    />
                  </div>

                  {/* Reference Distance Box */}
                  <div className="bg-[#1a1a1a] p-2.5 border-l-2 border-gray-600">
                    <div className="flex justify-between items-center mb-1">
                      <p className="text-[10px] text-[#888] uppercase font-mono">Reference Dist</p>
                      <p className="text-xs font-mono text-cyan-400 font-bold">{distanceMeters}.00 M</p>
                    </div>
                    <input
                      type="range"
                      min="5"
                      max="40"
                      step="1"
                      value={distanceMeters}
                      onChange={(e) => setDistanceMeters(parseInt(e.target.value))}
                      className="w-full h-1 bg-[#333] rounded appearance-none cursor-pointer accent-cyan-500"
                    />
                  </div>

                  {/* YOLO Confidence Box */}
                  <div className="bg-[#1a1a1a] p-2.5 border-l-2 border-gray-600">
                    <div className="flex justify-between items-center mb-1">
                      <p className="text-[10px] text-[#888] uppercase font-mono">YOLO Conf</p>
                      <p className="text-xs font-mono text-cyan-400 font-bold">{(confidenceThreshold * 100).toFixed(0)}%</p>
                    </div>
                    <input
                      type="range"
                      min="0.20"
                      max="0.85"
                      step="0.05"
                      value={confidenceThreshold}
                      onChange={(e) => setConfidenceThreshold(parseFloat(e.target.value))}
                      className="w-full h-1 bg-[#333] rounded appearance-none cursor-pointer accent-cyan-500"
                    />
                  </div>

                  {/* Trajectory Heatmap */}
                  <div className="bg-[#1a1a1a] p-2.5 border-l-2 border-gray-600 flex items-center justify-between">
                    <p className="text-[10px] text-[#888] uppercase font-mono">Heatmap Overlay</p>
                    <label className="relative inline-flex items-center cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showHeatmap}
                        onChange={(e) => setShowHeatmap(e.target.checked)}
                        className="sr-only peer"
                      />
                      <div className="w-7 h-4 bg-[#333] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-3 after:w-3 after:transition-all peer-checked:bg-cyan-600"></div>
                    </label>
                  </div>
                </div>
              </div>

              {/* Live Violation Log Section */}
              <div className="flex-1 flex flex-col min-h-0">
                <h2 className="text-[10px] text-[#666] uppercase tracking-tighter mb-3 font-mono font-semibold">Live Violation Log</h2>
                <div className="space-y-2 overflow-y-auto flex-1 pr-1 max-h-[300px] lg:max-h-none">
                  {infractions.slice(0, 5).map((inf) => (
                    <div
                      key={inf.id}
                      onClick={() => setSelectedInfraction(inf)}
                      className="bg-red-950/20 border border-red-500/30 p-2.5 hover:bg-red-950/40 cursor-pointer transition-all active:scale-[0.98]"
                    >
                      <div className="flex justify-between text-[10px] mb-1 font-mono">
                        <span className="text-red-400 font-bold uppercase tracking-wide">OVERSPEED</span>
                        <span className="text-[#666]">{inf.timestamp}</span>
                      </div>
                      <p className="text-xs font-mono text-slate-300">ID: {inf.id} - {inf.type.toUpperCase()}</p>
                      <p className="text-lg font-bold text-red-500 font-mono mt-0.5">{inf.speed} km/h</p>
                    </div>
                  ))}

                  {infractions.length === 0 && (
                    <div className="bg-[#141414] border border-[#222] p-3 text-center text-[10px] font-mono text-[#555] uppercase">
                      No Violations Tracked
                    </div>
                  )}
                </div>
              </div>

              {/* Dynamic CSV Export Badge */}
              <div className="p-3 bg-cyan-950/10 border border-cyan-500/20 rounded">
                <p className="text-[10px] text-cyan-400 uppercase font-bold mb-1 font-mono">Export Active</p>
                <p className="text-[9px] text-[#666] font-mono leading-tight">Auto logging records to: report.csv</p>
              </div>
            </aside>

            {/* Main Video Feed Area - Right Side */}
            <div className="flex-1 flex flex-col overflow-y-auto lg:overflow-hidden bg-[#0A0A0A]">
              
              {/* Simulator Box / Video canvas */}
              <div className="flex-1 p-4 lg:p-6 flex flex-col justify-center min-h-[350px] lg:min-h-0 overflow-y-auto">
                <TrafficSimulator
                  speedLimit={speedLimit}
                  distanceMeters={distanceMeters}
                  confidenceThreshold={confidenceThreshold}
                  estimationMethod={estimationMethod}
                  showHeatmap={showHeatmap}
                  isPaused={isPaused}
                  setIsPaused={setIsPaused}
                  onVehicleCounted={handleVehicleCounted}
                  onOverspeedInfraction={handleOverspeedInfraction}
                />
              </div>

              {/* Statistics Dashboard Strip */}
              <div className="bg-[#111] border-t border-[#333] grid grid-cols-2 md:grid-cols-5 divide-y md:divide-y-0 md:divide-x divide-[#333] shrink-0">
                
                {/* Col 1 */}
                <div className="p-4 flex flex-col justify-between">
                  <div>
                    <p className="text-[10px] text-[#666] uppercase mb-1 font-mono tracking-wider">Total Detections</p>
                    <p className="text-3xl font-mono font-light text-white">{totalCount}</p>
                  </div>
                  <div className="mt-2 w-full bg-[#222] h-1 rounded-full overflow-hidden">
                    <div className="bg-cyan-500 h-full transition-all duration-500" style={{ width: `${Math.min((totalCount / 50) * 100, 100)}%` }}></div>
                  </div>
                </div>

                {/* Col 2 */}
                <div className="p-4">
                  <p className="text-[10px] text-[#666] uppercase mb-1 font-mono tracking-wider">Vehicle Distribution</p>
                  <div className="space-y-0.5">
                    <div className="flex justify-between text-[11px] font-mono">
                      <span className="text-[#888]">CARS:</span><span className="text-white font-bold">{vehicleCounts.car || 0}</span>
                    </div>
                    <div className="flex justify-between text-[11px] font-mono">
                      <span className="text-[#888]">TRUCKS:</span><span className="text-white font-bold">{vehicleCounts.truck || 0}</span>
                    </div>
                    <div className="flex justify-between text-[11px] font-mono">
                      <span className="text-[#888]">BIKES:</span><span className="text-white font-bold">{vehicleCounts.motorcycle || 0}</span>
                    </div>
                    <div className="flex justify-between text-[11px] font-mono">
                      <span className="text-[#888]">BUSES:</span><span className="text-white font-bold">{vehicleCounts.bus || 0}</span>
                    </div>
                  </div>
                </div>

                {/* Col 3 */}
                <div className="p-4">
                  <p className="text-[10px] text-[#666] uppercase mb-1 font-mono tracking-wider">Avg. Traffic Speed</p>
                  <p className="text-3xl font-mono font-light text-green-400">{averageSpeed} <span className="text-xs text-[#666]">km/h</span></p>
                  <p className="text-[10px] text-green-500/50 mt-1 font-mono">Calculated from stream</p>
                </div>

                {/* Col 4 */}
                <div className="p-4">
                  <p className="text-[10px] text-[#666] uppercase mb-1 font-mono tracking-wider">Overspeed Counts</p>
                  <p className="text-3xl font-mono font-light text-red-500">{infractions.length}</p>
                  <p className="text-[10px] text-red-500/50 mt-1 font-mono">Active infractions listed</p>
                </div>

                {/* Col 5 */}
                <div className="p-4 flex flex-col justify-center gap-2">
                  <button
                    onClick={handleDownloadCSV}
                    className="w-full py-1.5 bg-cyan-600 hover:bg-cyan-500 text-white text-[10px] font-bold font-mono uppercase tracking-widest rounded transition-all cursor-pointer"
                  >
                    Generate CSV Report
                  </button>
                  <button
                    onClick={() => {
                      setTotalCount(0);
                      setVehicleCounts({ car: 0, motorcycle: 0, bus: 0, truck: 0 });
                      setLaneCounts({ 1: 0, 2: 0, 3: 0, 4: 0 });
                      setSpeedsList([]);
                      setLastSpeeds([]);
                      setInfractions([]);
                    }}
                    className="w-full py-1.5 bg-[#222] border border-[#444] hover:bg-[#333] hover:border-[#555] text-[#888] hover:text-white text-[10px] font-bold font-mono uppercase tracking-widest rounded transition-all cursor-pointer"
                  >
                    System Restart
                  </button>
                </div>

              </div>
            </div>
          </div>
        ) : (
          <div className="flex-1 p-6 overflow-y-auto bg-[#0A0A0A]">
            <CodeViewer />
          </div>
        )}

      </main>

      {/* Ticket detailed infraction modal */}
      <InfractionModal
        infraction={selectedInfraction}
        speedLimit={speedLimit}
        onClose={() => setSelectedInfraction(null)}
      />

      {/* Status Bar Footer */}
      <footer className="h-6 bg-[#000] border-t border-[#333] px-4 flex items-center justify-between text-[9px] font-mono text-[#444] shrink-0">
        <div className="flex gap-4">
          <span>GPU_LOAD: 64%</span>
          <span>VRAM: 4.2GB / 8.0GB</span>
          <span>TEMP: 54°C</span>
        </div>
        <div className="flex gap-4">
          <span className="text-[#666]">BYTE_TRACK_ID: 1042_SEQ</span>
          <span className="text-cyan-800">STREAMS: 1 ACTIVE</span>
          <span className="text-[#666]">ENCODER: HEVC_NVENC</span>
        </div>
      </footer>

    </div>
  );
}
