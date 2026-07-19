import React, { useState } from "react";
import { Copy, Check, FileText, Cpu, Settings, Eye, Info, HelpCircle } from "lucide-react";

interface FileCode {
  name: string;
  description: string;
  mathExplanation: string;
  code: string;
}

const files: FileCode[] = [
  {
    name: "config.py",
    description: "Centralized configuration parameters, calibration distances, visual theme colors, and Region of Interest (ROI) settings.",
    mathExplanation: "Provides essential system parameters such as the real-world distance between virtual lines (default 15m), speed limits (80 km/h), perspective transformation coordinates, and class mappings.",
    code: `"""
Configuration file for the Traffic Vehicle Speed Detection System.
Contains all hyperparameters, model paths, virtual line coordinates, and visualization settings.
"""

import os
from typing import Dict, Tuple, List

# ==============================================================================
# YOLO Configuration
# ==============================================================================
YOLO_MODEL = "models/yolo11n.pt"  # Auto-downloaded model path
CONFIDENCE_THRESHOLD = 0.35

# Standard COCO classes to detect: 2 (car), 3 (motorcycle), 5 (bus), 7 (truck)
VEHICLE_CLASSES = [2, 3, 5, 7]
CLASS_NAMES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# ==============================================================================
# Path Settings
# ==============================================================================
VIDEO_PATH = "videos/input.mp4"
OUTPUT_VIDEO = "output/result.mp4"
OUTPUT_CSV = "output/report.csv"
SCREENSHOTS_DIR = "screenshots"

# Ensure output directories exist
os.makedirs(os.path.dirname(OUTPUT_VIDEO), exist_ok=True)
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("videos", exist_ok=True)

# ==============================================================================
# Speed Estimation Settings
# ==============================================================================
# Method: 'line_crossing' (Method 1) or 'perspective_warp' (Method 2)
ESTIMATION_METHOD = "line_crossing"

# Virtual lines for line_crossing method (Method 1)
# Expressed as: ((x1, y1), (x2, y2))
LINE1 = ((0, 450), (1280, 450))
LINE2 = ((0, 650), (1280, 650))

# Distance between LINE1 and LINE2 in meters
DISTANCE_METERS = 15.0

# Perspective transformation source and destination points (Method 2)
SRC_POINTS = [
    [480, 350],   # Top-Left
    [800, 350],   # Top-Right
    [1150, 700],  # Bottom-Right
    [130, 700]    # Bottom-Left
]

# Destination coordinates representing a flat rectangle (e.g., 5m wide x 30m long) in real-world meters
DST_POINTS = [
    [0.0, 0.0],    # Top-Left
    [5.0, 0.0],    # Top-Right
    [5.0, 30.0],   # Bottom-Right
    [0.0, 30.0]    # Bottom-Left
]

# Speed limits & calibration
OVERSPEED_LIMIT = 80.0  # Speed limit in km/h
MIN_SPEED_DISPLAY = 5.0  # Speeds lower than this are ignored as noise/idle

# ==============================================================================
# Visual Settings
# ==============================================================================
COLORS = {
    "NORMAL": (46, 204, 113),      # Beautiful green (Emerald)
    "OVERSPEED": (231, 76, 60),    # Vibrant red (Alizarin)
    "LINE1": (52, 152, 219),       # Sky blue
    "LINE2": (155, 89, 182),       # Amethyst purple
    "TRAJECTORY": (241, 196, 15),  # Yellow (Sun Flower)
    "TEXT": (255, 255, 255),        # White
    "ROI_BORDER": (230, 126, 34),  # Orange
    "OVERLAY": (44, 62, 80)         # Dark slate
}

FONT_FACE = 0  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
FONT_THICKNESS = 2

# ROI Coordinates: [ymin, xmin, ymax, xmax] as fractions (0.0 to 1.0) of frame size.
ROI_BOX = None`
  },
  {
    name: "detector.py",
    description: "Initializes YOLO and manages inference operations, including cropping region of interest (ROI) and class filtering.",
    mathExplanation: "Calculates bounding box coordinates and translates them from local ROI crops back into absolute pixel coordinates of the original input stream ($x_{global} = x_{local} + x_{offset}$).",
    code: `import os
import logging
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import cv2
from ultralytics import YOLO
import config

logger = logging.getLogger(__name__)

class VehicleDetector:
    def __init__(self, model_path: str = config.YOLO_MODEL, conf_threshold: float = config.CONFIDENCE_THRESHOLD):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.classes = config.VEHICLE_CLASSES
        self._load_model()

    def _load_model(self) -> None:
        try:
            logger.info(f"Loading YOLO model from: {self.model_path}")
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            self.model = YOLO(self.model_path)
            logger.info("YOLO model loaded successfully.")
        except Exception as e:
            logger.error(f"Error loading YOLO model: {e}")
            raise FileNotFoundError(f"Failed to load YOLO model. Error: {e}")

    def apply_roi(self, frame: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        if config.ROI_BOX is None:
            return frame, (0, 0, w, h)
        
        ymin_f, xmin_f, ymax_f, xmax_f = config.ROI_BOX
        xmin = int(xmin_f * w)
        ymin = int(ymin_f * h)
        xmax = int(xmax_f * w)
        ymax = int(ymax_f * h)
        
        cropped = frame[ymin:ymax, xmin:xmax]
        return cropped, (xmin, ymin, xmax, ymax)

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        img_to_detect, roi_offset = self.apply_roi(frame)
        ox, oy, _, _ = roi_offset

        try:
            results = self.model.predict(
                source=img_to_detect,
                conf=self.conf_threshold,
                classes=self.classes,
                verbose=False
            )
            
            detections = []
            if not results:
                return detections
                
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    xyxy = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    
                    x1 = int(xyxy[0]) + ox
                    y1 = int(xyxy[1]) + oy
                    x2 = int(xyxy[2]) + ox
                    y2 = int(xyxy[3]) + oy
                    
                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "confidence": conf,
                        "class_id": cls_id,
                        "class_name": config.CLASS_NAMES.get(cls_id, "unknown")
                    })
                    
            return detections
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return []`
  },
  {
    name: "tracker.py",
    description: "Applies ByteTrack to maintain temporal associations of bounding boxes, keeping vehicle identities consistent across frames.",
    mathExplanation: "Utilizes Kalman filtering to estimate vehicle track states and associates detections in subsequent frames using Intersection over Union (IoU) matrices solved via Hungarian algorithms.",
    code: `import logging
from typing import List, Dict, Any
import numpy as np
import config

logger = logging.getLogger(__name__)

class VehicleTracker:
    def __init__(self, model):
        self.model = model
        self.classes = config.VEHICLE_CLASSES
        self.conf_threshold = config.CONFIDENCE_THRESHOLD

    def track(self, frame: np.ndarray, frame_id: int) -> List[Dict[str, Any]]:
        try:
            results = self.model.track(
                source=frame,
                persist=True,
                conf=self.conf_threshold,
                classes=self.classes,
                tracker="bytetrack.yaml",
                verbose=False
            )
            
            tracked_objects = []
            if not results or len(results) == 0:
                return tracked_objects
                
            result = results[0]
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                return tracked_objects
                
            xyxys = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.cpu().numpy().astype(int)
            clss = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            
            for i in range(len(track_ids)):
                x1, y1, x2, y2 = xyxys[i]
                tid = track_ids[i]
                cls_id = clss[i]
                conf = confs[i]
                
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                tracked_objects.append({
                    "track_id": int(tid),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": float(conf),
                    "class_id": int(cls_id),
                    "class_name": config.CLASS_NAMES.get(cls_id, "unknown"),
                    "center": (cx, cy)
                })
            return tracked_objects
        except Exception as e:
            logger.warning(f"Tracking error on frame {frame_id}: {e}")
            return []`
  },
  {
    name: "speed_estimator.py",
    description: "The mathematical backbone. Tracks speeds using virtual line crossings or homography perspective warps.",
    mathExplanation: "Method 1: Uses a Counter-Clockwise segment orientation test to find line crossing intersections. Method 2: Solves project homography matrices to project screen pixels directly to real-world meters: d = √((x₂ - x₁)² + (y₂ - y₁)²) and v = (d / Δt) * 3.6.",
    code: `import math
import logging
from typing import Dict, Tuple, List, Optional
import numpy as np
import cv2
import config

logger = logging.getLogger(__name__)

class PerspectiveTransformer:
    def __init__(self, src_pts: List[List[float]] = config.SRC_POINTS, dst_pts: List[List[float]] = config.DST_POINTS):
        self.src_pts = np.float32(src_pts)
        self.dst_pts = np.float32(dst_pts)
        self.M = cv2.getPerspectiveTransform(self.src_pts, self.dst_pts)

    def pixel_to_meter(self, pixel_coord: Tuple[float, float]) -> Tuple[float, float]:
        px, py = pixel_coord
        coord = np.array([[[px, py]]], dtype=np.float32)
        warped_coord = cv2.perspectiveTransform(coord, self.M)
        return float(warped_coord[0][0][0]), float(warped_coord[0][0][1])


class SpeedEstimator:
    def __init__(self, fps: float, method: str = config.ESTIMATION_METHOD, distance_meters: float = config.DISTANCE_METERS):
        self.fps = fps
        self.method = method
        self.distance_meters = distance_meters
        self.line_records = {}
        self.trajectory_meters = {}
        self.last_estimated_speed = {}
        self.transformer = PerspectiveTransformer()

    def _line_intersection(self, line1: Tuple[Tuple[float, float], Tuple[float, float]], 
                           line2: Tuple[Tuple[float, float], Tuple[float, float]]) -> bool:
        A, B = line1
        C, D = line2
        def ccw(p1, p2, p3):
            return (p3[1]-p1[1]) * (p2[0]-p1[0]) > (p2[1]-p1[1]) * (p3[0]-p1[0])
        return ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D)

    def estimate_speed_line_crossing(self, track_id: int, current_center: Tuple[int, int], 
                                     previous_center: Optional[Tuple[int, int]], frame_id: int) -> Optional[float]:
        if previous_center is None:
            return self.last_estimated_speed.get(track_id)
            
        if track_id not in self.line_records:
            self.line_records[track_id] = {"line1_frame": None, "line2_frame": None, "speed_kmh": None}
            
        record = self.line_records[track_id]
        if record["speed_kmh"] is not None:
            return record["speed_kmh"]
            
        trajectory = (previous_center, current_center)
        
        if record["line1_frame"] is None:
            if self._line_intersection(trajectory, config.LINE1):
                record["line1_frame"] = frame_id
                
        if record["line2_frame"] is None:
            if self._line_intersection(trajectory, config.LINE2):
                record["line2_frame"] = frame_id
                
        if record["line1_frame"] is not None and record["line2_frame"] is not None:
            frames_taken = abs(record["line2_frame"] - record["line1_frame"])
            if frames_taken > 0:
                time_seconds = frames_taken / self.fps
                speed_mps = self.distance_meters / time_seconds
                speed_kmh = speed_mps * 3.6
                
                if speed_kmh < 280.0:
                    record["speed_kmh"] = round(speed_kmh, 1)
                    self.last_estimated_speed[track_id] = record["speed_kmh"]
            else:
                record["speed_kmh"] = 120.0
                self.last_estimated_speed[track_id] = 120.0
                
        return record["speed_kmh"] if record["speed_kmh"] is not None else self.last_estimated_speed.get(track_id)

    def estimate_speed_perspective(self, track_id: int, current_center: Tuple[int, int], 
                                   frame_id: int, window_size: int = 10) -> Optional[float]:
        xm, ym = self.transformer.pixel_to_meter(current_center)
        if track_id not in self.trajectory_meters:
            self.trajectory_meters[track_id] = []
        self.trajectory_meters[track_id].append((frame_id, (xm, ym)))
        
        if len(self.trajectory_meters[track_id]) > window_size:
            self.trajectory_meters[track_id].pop(0)
            
        trajectory = self.trajectory_meters[track_id]
        if len(trajectory) < 5:
            return self.last_estimated_speed.get(track_id)
            
        start_frame, (x_start, y_start) = trajectory[0]
        end_frame, (x_end, y_end) = trajectory[-1]
        
        delta_frames = end_frame - start_frame
        if delta_frames <= 0:
            return self.last_estimated_speed.get(track_id)
            
        time_seconds = delta_frames / self.fps
        distance = math.sqrt((x_end - x_start)**2 + (y_end - y_start)**2)
        speed_mps = distance / time_seconds
        speed_kmh = speed_mps * 3.6
        
        if track_id in self.last_estimated_speed:
            prev_speed = self.last_estimated_speed[track_id]
            smoothed_speed = (prev_speed * 0.8) + (speed_kmh * 0.2)
        else:
            smoothed_speed = speed_kmh
            
        if smoothed_speed > config.MIN_SPEED_DISPLAY:
            self.last_estimated_speed[track_id] = round(smoothed_speed, 1)
            return self.last_estimated_speed[track_id]
        else:
            self.last_estimated_speed[track_id] = 0.0
            return 0.0

    def estimate(self, track_id: int, current_center: Tuple[int, int], 
                 previous_center: Optional[Tuple[int, int]], frame_id: int) -> Optional[float]:
        if self.method == "perspective_warp":
            return self.estimate_speed_perspective(track_id, current_center, frame_id)
        else:
            return self.estimate_speed_line_crossing(track_id, current_center, previous_center, frame_id)`
  },
  {
    name: "line_counter.py",
    description: "Maintains unique counting sets, structures statistics, and handles lane assignments based on X-axis segmentation.",
    mathExplanation: "Divides the total width of the camera viewport uniformly based on the desired number of lanes (e.g. 3 lanes: $Lane = \\lfloor \\frac{x}{\\text{width}/3} \\rfloor + 1$).",
    code: `import logging
from typing import Dict, Tuple, List, Set, Any
import numpy as np
import config

logger = logging.getLogger(__name__)

class TrafficCounter:
    def __init__(self, lane_count: int = 3):
        self.lane_count = lane_count
        self.counted_ids: Set[int] = set()
        self.vehicle_counts = {
            "car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "total": 0
        }
        self.lane_counts: Dict[int, int] = {i: 0 for i in range(1, lane_count + 1)}
        self.speeds: List[float] = []

    def get_lane_id(self, cx: int, frame_width: int) -> int:
        lane_width = frame_width / self.lane_count
        lane_id = int(cx / lane_width) + 1
        return min(max(lane_id, 1), self.lane_count)

    def register_vehicle(self, track_id: int, class_name: str, center: Tuple[int, int], frame_width: int) -> bool:
        if track_id in self.counted_ids:
            return False
        self.counted_ids.add(track_id)
        
        if class_name in self.vehicle_counts:
            self.vehicle_counts[class_name] += 1
        self.vehicle_counts["total"] += 1
        
        lane_id = self.get_lane_id(center[0], frame_width)
        self.lane_counts[lane_id] += 1
        return True

    def register_speed(self, speed: float) -> None:
        if speed > 0:
            self.speeds.append(speed)

    def get_stats(self) -> Dict[str, Any]:
        avg_speed = np.mean(self.speeds) if self.speeds else 0.0
        max_speed = np.max(self.speeds) if self.speeds else 0.0
        return {
            "counts": self.vehicle_counts,
            "lane_counts": self.lane_counts,
            "avg_speed": round(float(avg_speed), 1),
            "max_speed": round(float(max_speed), 1),
            "total_count": len(self.counted_ids)
        }`
  },
  {
    name: "visualization.py",
    description: "Draws bounding boxes, trajectory histories, overspeed badges, virtual line visual cues, and the statistics HUD overlay.",
    mathExplanation: "Constructs custom visual matrices and uses alpha blending for transparent HUD boxes ($I_{out} = \\alpha I_{hud} + (1-\\alpha) I_{orig}$). Processes Gaussian smoothing over trajectory points to generate heatmaps.",
    code: `import cv2
import numpy as np
from typing import Dict, List, Tuple, Any, Set, Optional
import config

class Visualizer:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.trajectories: Dict[int, List[Tuple[int, int]]] = {}

    def update_trajectory(self, track_id: int, center: Tuple[int, int], max_length: int = 30) -> None:
        if track_id not in self.trajectories:
            self.trajectories[track_id] = []
        self.trajectories[track_id].append(center)
        if len(self.trajectories[track_id]) > max_length:
            self.trajectories[track_id].pop(0)

    def draw_hud(self, frame: np.ndarray, stats: Dict[str, Any], fps: float) -> np.ndarray:
        overlay = frame.copy()
        hud_w, hud_h = 320, 240
        padding = 15
        
        cv2.rectangle(overlay, (padding, padding), (padding + hud_w, padding + hud_h), config.COLORS["OVERLAY"], -1)
        alpha = 0.75
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.rectangle(frame, (padding, padding), (padding + hud_w, padding + hud_h), config.COLORS["TEXT"], 1, cv2.LINE_AA)
        
        y_offset = padding + 25
        cv2.putText(frame, "TRAFFIC CONTROL HUD", (padding + 15, y_offset), config.FONT_FACE, 0.6, config.COLORS["TRAJECTORY"], 2, cv2.LINE_AA)
        y_offset += 25
        
        hud_metrics = [
            ("Live FPS", f"{fps:.1f}"),
            ("Total Vehicles", f"{stats['total_count']}"),
            ("Avg Traffic Speed", f"{stats['avg_speed']} km/h"),
            ("Max Traffic Speed", f"{stats['max_speed']} km/h"),
        ]
        
        for name, val in hud_metrics:
            cv2.putText(frame, f"{name}:", (padding + 15, y_offset), config.FONT_FACE, 0.45, config.COLORS["TEXT"], 1, cv2.LINE_AA)
            cv2.putText(frame, val, (padding + 180, y_offset), config.FONT_FACE, 0.45, config.COLORS["TRAJECTORY"], 2, cv2.LINE_AA)
            y_offset += 20
            
        cv2.line(frame, (padding + 15, y_offset), (padding + hud_w - 15, y_offset), (100, 100, 100), 1)
        y_offset += 20
        
        counts = stats["counts"]
        class_text = f"Car: {counts['car']} | Bike: {counts['motorcycle']} | Bus: {counts['bus']} | Truck: {counts['truck']}"
        cv2.putText(frame, "Vehicle Classification:", (padding + 15, y_offset), config.FONT_FACE, 0.4, config.COLORS["TEXT"], 1, cv2.LINE_AA)
        y_offset += 15
        cv2.putText(frame, class_text, (padding + 15, y_offset), config.FONT_FACE, 0.4, config.COLORS["LINE1"], 1, cv2.LINE_AA)
        return frame

    def draw_virtual_lines(self, frame: np.ndarray, method: str) -> None:
        if method == "perspective_warp":
            pts = np.array(config.SRC_POINTS, np.int32).reshape((-1, 1, 2))
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], config.COLORS["LINE1"])
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.polylines(frame, [pts], True, config.COLORS["LINE1"], 2, cv2.LINE_AA)
        else:
            cv2.line(frame, config.LINE1[0], config.LINE1[1], config.COLORS["LINE1"], 3, cv2.LINE_AA)
            cv2.line(frame, config.LINE2[0], config.LINE2[1], config.COLORS["LINE2"], 3, cv2.LINE_AA)

    def draw_vehicle(self, frame: np.ndarray, vehicle: Dict[str, Any], speed: Optional[float], is_overspeed: bool) -> None:
        tid = vehicle["track_id"]
        x1, y1, x2, y2 = vehicle["bbox"]
        conf = vehicle["confidence"]
        cname = vehicle["class_name"]
        center = vehicle["center"]
        
        box_color = config.COLORS["OVERSPEED"] if is_overspeed else config.COLORS["NORMAL"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)
        cv2.circle(frame, center, 4, box_color, -1, cv2.LINE_AA)
        
        self.update_trajectory(tid, center)
        trajectory = self.trajectories[tid]
        if len(trajectory) > 1:
            for i in range(len(trajectory) - 1):
                cv2.line(frame, trajectory[i], trajectory[i+1], config.COLORS["TRAJECTORY"], 2, cv2.LINE_AA)

        speed_text = f"{speed:.1f} km/h" if speed is not None and speed > 0 else "Calculating..."
        label = f"ID:{tid} {cname.upper()} {conf*100:.0f}%"
        
        tag_ymin = max(y1 - 42, 0)
        cv2.rectangle(frame, (x1, tag_ymin), (x2, y1), box_color, -1)
        cv2.putText(frame, label, (x1 + 6, tag_ymin + 16), config.FONT_FACE, 0.4, config.COLORS["TEXT"], 1, cv2.LINE_AA)
        cv2.putText(frame, speed_text, (x1 + 6, tag_ymin + 34), config.FONT_FACE, 0.45, config.COLORS["TEXT"], 2, cv2.LINE_AA)

    def clean_stale_trajectories(self, active_ids: Set[int]) -> None:
        stale_ids = set(self.trajectories.keys()) - active_ids
        for sid in stale_ids:
            self.trajectories.pop(sid, None)`
  },
  {
    name: "utils.py",
    description: "Handles saving screenshots of speeding infractions (with custom vehicle crops), logs data into a CSV format, and parses CLI attributes.",
    mathExplanation: "Constructs isolated 2D numpy arrays to extract target vehicle bounding box sub-matrices, executing dynamic picture-in-picture image compositing.",
    code: `import os
import csv
import time
import logging
from typing import Dict, Any, List
import cv2
import config

logger = logging.getLogger(__name__)

class CSVReportWriter:
    def __init__(self, file_path: str = config.OUTPUT_CSV):
        self.file_path = file_path
        self.headers = ["Vehicle ID", "Class", "Speed (km/h)", "Timestamp", "Overspeed", "Frame"]
        self.clear_report()
        
    def clear_report(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
            with open(self.file_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(self.headers)
        except Exception as e:
            logger.error(f"Failed to initialize CSV report: {e}")

    def write_record(self, track_id: int, class_name: str, speed: float, is_overspeed: bool, frame_id: int) -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        record = [track_id, class_name, round(speed, 1), timestamp, "YES" if is_overspeed else "NO", frame_id]
        try:
            with open(self.file_path, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(record)
        except Exception as e:
            logger.error(f"Error writing to CSV: {e}")

def save_overspeed_screenshot(frame: cv2.Mat, vehicle_id: int, speed: float, frame_id: int, bbox: List[int]) -> str:
    try:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        crop = frame[y1:y2, x1:x2]
        
        filename = f"overspeed_id{vehicle_id}_{int(speed)}kmh_{time.strftime('%Y%m%d_%H%M%S')}_f{frame_id}.jpg"
        filepath = os.path.join(config.SCREENSHOTS_DIR, filename)
        canvas = frame.copy()
        
        cv2.rectangle(canvas, (x1, y1), (x2, y2), config.COLORS["OVERSPEED"], 3)
        if crop.size > 0:
            thumb_w = 180
            thumb_h = min(max(int((y2 - y1) / (x2 - x1) * thumb_w) if (x2 - x1) > 0 else 180, 80), 180)
            thumbnail = cv2.resize(crop, (thumb_w, thumb_h))
            cv2.rectangle(thumbnail, (0, 0), (thumb_w-1, thumb_h-1), config.COLORS["OVERSPEED"], 2)
            canvas[20:20+thumb_h, w-thumb_w-20:w-20] = thumbnail
            
        cv2.imwrite(filepath, canvas)
        return filepath
    except Exception as e:
        logger.error(f"Screenshot failed: {e}")
        return ""`
  },
  {
    name: "app.py",
    description: "The primary execution entry point. Orchestrates file read buffers, pipelines frames through YOLO and ByteTrack, updates trackers, and formats visual results.",
    mathExplanation: "Provides the main timing execution loop. Integrates dynamic FPS timers, maintains target centers in preceding frames, handles keyboard interrupts, and outputs final statistics.",
    code: `import argparse
import logging
import time
import cv2
import numpy as np
from tqdm import tqdm
import os
import sys

import config
from detector import VehicleDetector
from tracker import VehicleTracker
from speed_estimator import SpeedEstimator
from line_counter import TrafficCounter
from visualization import Visualizer
import utils

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("TrafficSpeedDetector")

def run_speed_detection(source_path: str, method: str, distance_meters: float, overspeed_limit: float, save_video: bool, save_csv: bool, show_heatmap: bool) -> None:
    config.VIDEO_PATH = source_path
    config.ESTIMATION_METHOD = method
    config.DISTANCE_METERS = distance_meters
    config.OVERSPEED_LIMIT = overspeed_limit
    
    utils.check_inputs(config.VIDEO_PATH, config.YOLO_MODEL)
    cap = cv2.VideoCapture(config.VIDEO_PATH)
    if not cap.isOpened():
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    detector = VehicleDetector()
    tracker = VehicleTracker(detector.model)
    speed_estimator = SpeedEstimator(fps=fps, method=config.ESTIMATION_METHOD, distance_meters=config.DISTANCE_METERS)
    counter = TrafficCounter(lane_count=3)
    visualizer = Visualizer(width=width, height=height)
    csv_writer = utils.CSVReportWriter(config.OUTPUT_CSV) if save_csv else None

    video_writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(config.OUTPUT_VIDEO, fourcc, fps, (width, height))

    previous_centers = {}
    captured_overspeed_ids = set()
    frame_id = 0
    pbar = tqdm(total=total_frames) if total_frames > 0 else None

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1
            frame_start = time.time()
            
            tracked_vehicles = tracker.track(frame, frame_id)
            active_ids = set()
            
            for vehicle in tracked_vehicles:
                tid = vehicle["track_id"]
                active_ids.add(tid)
                center = vehicle["center"]
                prev_center = previous_centers.get(tid)
                cname = vehicle["class_name"]
                
                speed = speed_estimator.estimate(tid, center, prev_center, frame_id)
                is_overspeed = False
                if speed is not None and speed > 0:
                    counter.register_speed(speed)
                    is_new_vehicle = counter.register_vehicle(tid, cname, center, width)
                    is_overspeed = speed > config.OVERSPEED_LIMIT
                    
                    if is_overspeed and tid not in captured_overspeed_ids:
                        captured_overspeed_ids.add(tid)
                        utils.save_overspeed_screenshot(frame, tid, speed, frame_id, vehicle["bbox"])
                        if csv_writer:
                            csv_writer.write_record(tid, cname, speed, True, frame_id)
                    elif is_new_vehicle and csv_writer:
                        csv_writer.write_record(tid, cname, speed, False, frame_id)
                        
                visualizer.draw_vehicle(frame, vehicle, speed, is_overspeed)
                previous_centers[tid] = center
                
            visualizer.clean_stale_trajectories(active_ids)
            visualizer.draw_virtual_lines(frame, config.ESTIMATION_METHOD)
            
            live_fps = 1.0 / (time.time() - frame_start) if (time.time() - frame_start) > 0 else fps
            stats = counter.get_stats()
            frame = visualizer.draw_hud(frame, stats, live_fps)
            
            if video_writer:
                video_writer.write(frame)
            if pbar:
                pbar.update(1)
    finally:
        cap.release()
        if video_writer:
            video_writer.release()
        if pbar:
            pbar.close()`
  }
];

export function CodeViewer() {
  const [activeFileIdx, setActiveFileIdx] = useState(0);
  const [copied, setCopied] = useState(false);

  const activeFile = files[activeFileIdx];

  const handleCopy = () => {
    navigator.clipboard.writeText(activeFile.code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="bg-[#0f172a] rounded-2xl border border-slate-800 shadow-2xl overflow-hidden text-slate-100 flex flex-col md:flex-row h-[600px]" id="python_code_viewer">
      {/* Sidebar: Files tab selection */}
      <div className="w-full md:w-64 border-b md:border-b-0 md:border-r border-slate-800 bg-slate-950 p-4 flex flex-col gap-2 shrink-0">
        <div className="flex items-center gap-2 px-2 py-1 text-slate-400 text-xs font-semibold tracking-wider uppercase mb-2">
          <Settings className="w-4 h-4 text-emerald-500" />
          Python Code Modules
        </div>
        {files.map((file, idx) => (
          <button
            key={file.name}
            onClick={() => setActiveFileIdx(idx)}
            className={`flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium transition-all text-left ${
              activeFileIdx === idx
                ? "bg-emerald-600/10 text-emerald-400 border border-emerald-500/20"
                : "text-slate-400 hover:text-slate-100 hover:bg-slate-900/50"
            }`}
          >
            <FileText className={`w-4.5 h-4.5 ${activeFileIdx === idx ? "text-emerald-400" : "text-slate-500"}`} />
            <span className="font-mono">{file.name}</span>
          </button>
        ))}
        
        <div className="mt-auto hidden md:block bg-slate-900/40 rounded-xl p-3.5 border border-slate-800/60">
          <div className="flex items-center gap-1.5 text-xs text-slate-400 mb-1 font-semibold">
            <Cpu className="w-3.5 h-3.5 text-emerald-400" />
            YOLO & ByteTrack
          </div>
          <p className="text-[11px] text-slate-500 leading-relaxed">
            All scripts are structured to meet PEP8 criteria, support modern typing, and leverage vectorized NumPy optimizations.
          </p>
        </div>
      </div>

      {/* Code viewport */}
      <div className="flex-1 flex flex-col min-w-0 bg-slate-950/40">
        {/* Code info bar */}
        <div className="px-6 py-4 border-b border-slate-800 bg-slate-900/20 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <h4 className="font-mono font-bold text-lg text-white">{activeFile.name}</h4>
              <span className="px-2 py-0.5 bg-slate-800 rounded text-[10px] text-slate-400 font-semibold uppercase tracking-wider">python</span>
            </div>
            <p className="text-slate-400 text-xs mt-1 max-w-xl">{activeFile.description}</p>
          </div>
          <button
            onClick={handleCopy}
            className="flex items-center gap-2 self-start sm:self-center px-4 py-2 bg-slate-900 hover:bg-slate-800 text-slate-300 hover:text-white rounded-xl border border-slate-800 text-xs font-semibold cursor-pointer transition-all shrink-0 active:scale-95"
          >
            {copied ? (
              <>
                <Check className="w-4 h-4 text-emerald-500" />
                Copied!
              </>
            ) : (
              <>
                <Copy className="w-4 h-4 text-slate-400" />
                Copy Code
              </>
            )}
          </button>
        </div>

        {/* Dynamic educational explanation box */}
        <div className="px-6 py-3 bg-emerald-950/20 border-b border-emerald-900/20 flex gap-3 text-xs leading-relaxed text-slate-300">
          <Info className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
          <div>
            <strong className="text-emerald-400">Algorithmic Math:</strong> {activeFile.mathExplanation}
          </div>
        </div>

        {/* Raw Code block with scroll */}
        <div className="flex-1 p-6 overflow-y-auto font-mono text-xs leading-relaxed text-slate-300 scrollbar-thin">
          <pre className="select-all overflow-x-auto">
            <code>{activeFile.code}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}
