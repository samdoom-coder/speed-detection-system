import os
import csv
import time
import logging
from typing import Dict, Any, List
import cv2
import config

logger = logging.getLogger(__name__)

def check_inputs(video_path: str, model_path: str) -> None:
    """
    Checks that input parameters are valid. If folders or files are missing,
    either creates them or logs useful error messages.
    """
    # Model check
    model_dir = os.path.dirname(model_path)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
        
    # Screenshot and output paths check
    os.makedirs(config.SCREENSHOTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(config.OUTPUT_VIDEO), exist_ok=True)
    
    # Check if video source is an integer (webcam) or a string path
    try:
        # If integer, it's a webcam source, no file check needed
        int(video_path)
    except ValueError:
        # RTSP stream or web link, bypass check
        if video_path.startswith("rtsp://") or video_path.startswith("http://") or video_path.startswith("https://"):
            return
        # If it's a file, make sure it exists
        if not os.path.exists(video_path):
            logger.warning(f"Video file not found at: {video_path}. Make sure to supply a video file.")

class CSVReportWriter:
    """
    Handles logging of speed estimation records and writing them to a CSV report file.
    """
    def __init__(self, file_path: str = config.OUTPUT_CSV):
        self.file_path = file_path
        self.headers = ["Vehicle ID", "Class", "Speed (km/h)", "Timestamp", "Overspeed", "Frame"]
        
        # Ensure output folder exists
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        
        # Initialize or clear the CSV report file
        self.clear_report()
        
    def clear_report(self) -> None:
        """Creates the file and writes headers."""
        try:
            with open(self.file_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(self.headers)
            logger.info(f"Initialized CSV report file at: {self.file_path}")
        except Exception as e:
            logger.error(f"Failed to initialize CSV report: {e}")

    def write_record(self, track_id: int, class_name: str, speed: float, 
                     is_overspeed: bool, frame_id: int) -> None:
        """Appends a new record to the CSV report."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        record = [
            track_id,
            class_name,
            round(speed, 1),
            timestamp,
            "YES" if is_overspeed else "NO",
            frame_id
        ]
        try:
            with open(self.file_path, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(record)
        except Exception as e:
            logger.error(f"Error writing to CSV report: {e}")

def save_overspeed_screenshot(frame: cv2.Mat, vehicle_id: int, speed: float, 
                             frame_id: int, bbox: List[int]) -> str:
    """
    Saves an annotated screenshot of the overspeeding vehicle.
    Includes a cropped sub-image of the speeding vehicle as an inset.
    """
    try:
        # Create a copy to draw crop border
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        
        # Clamp coordinates to frame boundaries
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        
        # Crop the vehicle
        crop = frame[y1:y2, x1:x2]
        
        # Create annotated output filename
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        filename = f"overspeed_id{vehicle_id}_{int(speed)}kmh_{timestamp_str}_f{frame_id}.jpg"
        filepath = os.path.join(config.SCREENSHOTS_DIR, filename)
        
        canvas = frame.copy()
        
        # Draw a beautiful capture overlay box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), config.COLORS["OVERSPEED"], 3)
        cv2.putText(canvas, f"SPEED CAPTURED: {speed:.1f} km/h", (x1, max(y1 - 10, 30)),
                    config.FONT_FACE, 0.6, config.COLORS["OVERSPEED"], 2, cv2.LINE_AA)
        
        # If crop is valid, place a smaller cropped thumbnail in top right corner as an inset
        if crop.size > 0:
            thumb_w = 180
            thumb_h = int((y2 - y1) / (x2 - x1) * thumb_w) if (x2 - x1) > 0 else 180
            # Limit height to reasonable boundaries
            thumb_h = min(max(thumb_h, 80), 180)
            
            thumbnail = cv2.resize(crop, (thumb_w, thumb_h))
            # Insert frame around thumbnail
            cv2.rectangle(thumbnail, (0, 0), (thumb_w-1, thumb_h-1), config.COLORS["OVERSPEED"], 2)
            
            # Position thumbnail at (top-right inset)
            inset_x = w - thumb_w - 20
            inset_y = 20
            
            canvas[inset_y:inset_y+thumb_h, inset_x:inset_x+thumb_w] = thumbnail
            cv2.putText(canvas, "VEHICLE CROP", (inset_x, inset_y + thumb_h + 15),
                        config.FONT_FACE, 0.4, config.COLORS["OVERSPEED"], 1, cv2.LINE_AA)
            
        cv2.imwrite(filepath, canvas)
        logger.info(f"Overspeed screenshot saved: {filepath}")
        return filepath
    except Exception as e:
        logger.error(f"Failed to save overspeed screenshot: {e}")
        return ""
