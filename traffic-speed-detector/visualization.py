import cv2
import numpy as np
from typing import Dict, List, Tuple, Any, Set, Optional
import config

class Visualizer:
    """
    Handles all drawing and overlays on frames, creating a highly polished,
    production-ready Heads Up Display (HUD) for traffic speed monitoring.
    """
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        
        # State storage for trajectory lines: track_id -> List of Tuple[int, int]
        self.trajectories: Dict[int, List[Tuple[int, int]]] = {}

    def update_trajectory(self, track_id: int, center: Tuple[int, int], max_length: int = 30) -> None:
        """Adds a new point to the vehicle trajectory, keeping only the last N points."""
        if track_id not in self.trajectories:
            self.trajectories[track_id] = []
        self.trajectories[track_id].append(center)
        if len(self.trajectories[track_id]) > max_length:
            self.trajectories[track_id].pop(0)

    def draw_hud(self, frame: np.ndarray, stats: Dict[str, Any], fps: float) -> np.ndarray:
        """
        Draws a modern, semi-transparent Heads Up Display (HUD) panel in the top-left corner
        to display real-time traffic statistics.
        """
        overlay = frame.copy()
        
        # Define HUD Panel size and location
        hud_w, hud_h = 320, 240
        padding = 15
        
        # Semi-transparent dark background for HUD
        cv2.rectangle(overlay, (padding, padding), (padding + hud_w, padding + hud_h), 
                      config.COLORS["OVERLAY"], -1)
        
        # Apply overlay with transparency (alpha blending)
        alpha = 0.75
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # Draw HUD border line
        cv2.rectangle(frame, (padding, padding), (padding + hud_w, padding + hud_h), 
                      config.COLORS["TEXT"], 1, cv2.LINE_AA)
        
        # Display Text inside HUD
        y_offset = padding + 25
        
        # Title
        cv2.putText(frame, "TRAFFIC CONTROL HUD", (padding + 15, y_offset), 
                    config.FONT_FACE, 0.6, config.COLORS["TRAJECTORY"], 2, cv2.LINE_AA)
        y_offset += 25
        
        # Statistics list
        hud_metrics = [
            ("Live FPS", f"{fps:.1f}"),
            ("Total Vehicles", f"{stats['total_count']}"),
            ("Avg Traffic Speed", f"{stats['avg_speed']} km/h"),
            ("Max Traffic Speed", f"{stats['max_speed']} km/h"),
        ]
        
        for name, val in hud_metrics:
            cv2.putText(frame, f"{name}:", (padding + 15, y_offset), 
                        config.FONT_FACE, 0.45, config.COLORS["TEXT"], 1, cv2.LINE_AA)
            cv2.putText(frame, val, (padding + 180, y_offset), 
                        config.FONT_FACE, 0.45, config.COLORS["TRAJECTORY"], 2, cv2.LINE_AA)
            y_offset += 20
            
        # Draw a small divider line
        cv2.line(frame, (padding + 15, y_offset), (padding + hud_w - 15, y_offset), 
                 (100, 100, 100), 1)
        y_offset += 20
        
        # Class-wise Counts
        counts = stats["counts"]
        class_text = f"Car: {counts['car']} | Bike: {counts['motorcycle']} | Bus: {counts['bus']} | Truck: {counts['truck']}"
        cv2.putText(frame, "Vehicle Classification:", (padding + 15, y_offset), 
                    config.FONT_FACE, 0.4, config.COLORS["TEXT"], 1, cv2.LINE_AA)
        y_offset += 15
        cv2.putText(frame, class_text, (padding + 15, y_offset), 
                    config.FONT_FACE, 0.4, config.COLORS["LINE1"], 1, cv2.LINE_AA)
                    
        return frame

    def draw_virtual_lines(self, frame: np.ndarray, method: str) -> None:
        """Draws measurement overlays based on the configured speed estimation method."""
        if method == "perspective_warp":
            # Draw perspective warping polygon area
            pts = np.array(config.SRC_POINTS, np.int32)
            pts = pts.reshape((-1, 1, 2))
            # Draw translucent zone
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], config.COLORS["LINE1"])
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            # Draw boundary line
            cv2.polylines(frame, [pts], True, config.COLORS["LINE1"], 2, cv2.LINE_AA)
            
            # Label
            cv2.putText(frame, "PERSPECTIVE ZONE (BEV)", (config.SRC_POINTS[3][0] + 10, config.SRC_POINTS[3][1] - 10),
                        config.FONT_FACE, 0.5, config.COLORS["LINE1"], 1, cv2.LINE_AA)
        else:
            # Draw LINE1
            cv2.line(frame, config.LINE1[0], config.LINE1[1], config.COLORS["LINE1"], 3, cv2.LINE_AA)
            cv2.putText(frame, f"LINE A (START) - {config.DISTANCE_METERS}m INTERVAL", 
                        (config.LINE1[0][0] + 10, config.LINE1[0][1] - 10),
                        config.FONT_FACE, 0.5, config.COLORS["LINE1"], 2, cv2.LINE_AA)
            
            # Draw LINE2
            cv2.line(frame, config.LINE2[0], config.LINE2[1], config.COLORS["COLORS"]["LINE2"] if "COLORS" in config.COLORS else config.COLORS["LINE2"], 3, cv2.LINE_AA)
            cv2.putText(frame, "LINE B (END)", (config.LINE2[0][0] + 10, config.LINE2[0][1] - 10),
                        config.FONT_FACE, 0.5, config.COLORS["LINE2"], 2, cv2.LINE_AA)

    def draw_vehicle(self, frame: np.ndarray, vehicle: Dict[str, Any], 
                     speed: Optional[float], is_overspeed: bool) -> None:
        """
        Draws bounding boxes, trajectory trails, and a speed indicator tag for a vehicle.
        """
        tid = vehicle["track_id"]
        x1, y1, x2, y2 = vehicle["bbox"]
        conf = vehicle["confidence"]
        cname = vehicle["class_name"]
        center = vehicle["center"]
        
        # Color selection based on speeding status
        box_color = config.COLORS["OVERSPEED"] if is_overspeed else config.COLORS["NORMAL"]
        
        # 1. Draw vehicle bounding box with rounded corner accents
        thickness = 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness, cv2.LINE_AA)
        
        # 2. Draw vehicle center point
        cv2.circle(frame, center, 4, box_color, -1, cv2.LINE_AA)
        
        # 3. Draw Trajectory Line
        self.update_trajectory(tid, center)
        trajectory = self.trajectories[tid]
        if len(trajectory) > 1:
            for i in range(len(trajectory) - 1):
                cv2.line(frame, trajectory[i], trajectory[i+1], config.COLORS["TRAJECTORY"], 2, cv2.LINE_AA)

        # 4. Formulate label text
        speed_text = f"{speed:.1f} km/h" if speed is not None and speed > 0 else "Calculating..."
        label = f"ID:{tid} {cname.upper()} {conf*100:.0f}%"
        
        # 5. Draw background bar for labels above the vehicle
        tag_height = 42
        tag_ymin = max(y1 - tag_height, 0)
        
        # Create a filled rectangle for the tag
        cv2.rectangle(frame, (x1, tag_ymin), (x2, y1), box_color, -1)
        
        # Add labels to tag
        cv2.putText(frame, label, (x1 + 6, tag_ymin + 16), 
                    config.FONT_FACE, 0.4, config.COLORS["TEXT"], 1, cv2.LINE_AA)
        cv2.putText(frame, speed_text, (x1 + 6, tag_ymin + 34), 
                    config.FONT_FACE, 0.45, config.COLORS["TEXT"], 2, cv2.LINE_AA)

        # 6. Overspeed Warning on top of speeding vehicles
        if is_overspeed:
            cv2.putText(frame, "⚠️ OVERSPEED", (x1, max(tag_ymin - 8, 20)),
                        config.FONT_FACE, 0.45, config.COLORS["OVERSPEED"], 2, cv2.LINE_AA)

    def clean_stale_trajectories(self, active_ids: Set[int]) -> None:
        """Removes tracking trails of vehicles that are no longer in frame."""
        stale_ids = set(self.trajectories.keys()) - active_ids
        for sid in stale_ids:
            self.trajectories.pop(sid, None)
            
    def generate_heatmap(self, frame: np.ndarray) -> np.ndarray:
        """
        Bonus: Generates a translucent traffic density heatmap based on trajectory history.
        """
        heatmap = np.zeros((self.height, self.width), dtype=np.float32)
        
        # Aggregate all points in all historical trajectories
        for traj in self.trajectories.values():
            for pt in traj:
                x, y = pt
                if 0 <= x < self.width and 0 <= y < self.height:
                    cv2.circle(heatmap, (x, y), 20, 1.0, -1)
                    
        # Apply Gaussian Blur to make it look like a smooth heatmap
        if np.max(heatmap) > 0:
            heatmap = heatmap / np.max(heatmap)
            heatmap = (heatmap * 255).astype(np.uint8)
            heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            
            # Blend with original frame
            frame_with_heatmap = cv2.addWeighted(frame, 0.7, heatmap_colored, 0.3, 0)
            return frame_with_heatmap
            
        return frame
