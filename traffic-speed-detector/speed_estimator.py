import math
import logging
from typing import Dict, Tuple, List, Optional
import numpy as np
import cv2
import config

logger = logging.getLogger(__name__)

class PerspectiveTransformer:
    """
    Transforms 2D camera coordinates into 3D/world coordinates in meters using a homography matrix
    computed from 4 reference points on the road.
    """
    def __init__(self, src_pts: List[List[float]] = config.SRC_POINTS, dst_pts: List[List[float]] = config.DST_POINTS):
        self.src_pts = np.float32(src_pts)
        self.dst_pts = np.float32(dst_pts)
        
        # Compute Homography Matrix
        self.M = cv2.getPerspectiveTransform(self.src_pts, self.dst_pts)
        logger.info("Homography matrix computed successfully for perspective warping.")

    def pixel_to_meter(self, pixel_coord: Tuple[float, float]) -> Tuple[float, float]:
        """
        Transforms a pixel coordinate (x, y) on the road plane into world coordinates (x_m, y_m) in meters.
        """
        px, py = pixel_coord
        # Construct homogeneous coordinate array [x, y, 1]
        coord = np.array([[[px, py]]], dtype=np.float32)
        
        # Apply perspective transform
        warped_coord = cv2.perspectiveTransform(coord, self.M)
        
        # Extract world (x, y) in meters
        x_m = float(warped_coord[0][0][0])
        y_m = float(warped_coord[0][0][1])
        return x_m, y_m


class SpeedEstimator:
    """
    Calculates vehicle speeds in km/h using either Line Crossing (Method 1)
    or Perspective Warping (Method 2).
    """
    def __init__(self, fps: float, method: str = config.ESTIMATION_METHOD, 
                 distance_meters: float = config.DISTANCE_METERS):
        self.fps = fps
        self.method = method
        self.distance_meters = distance_meters
        
        # State storage for Method 1: Line Crossing
        # track_id -> { "line1_frame": int, "line2_frame": int, "speed_kmh": float }
        self.line_records = {}
        
        # State storage for Method 2: Perspective Warping
        # track_id -> List of Tuple[frame_id, Tuple[float, float]] (meters)
        self.trajectory_meters = {}
        # track_id -> last estimated speed (to display continuously once computed)
        self.last_estimated_speed = {}
        
        # Initialize perspective transformer if needed
        self.transformer = PerspectiveTransformer()

    def _line_intersection(self, line1: Tuple[Tuple[float, float], Tuple[float, float]], 
                           line2: Tuple[Tuple[float, float], Tuple[float, float]]) -> bool:
        """
        Helper to check if line segment 1 (e.g., vehicle trajectory) intersects line segment 2 (e.g., virtual line).
        Uses CCW (Counter-Clockwise) orientation tests.
        """
        A, B = line1
        C, D = line2
        
        def ccw(p1, p2, p3):
            return (p3[1]-p1[1]) * (p2[0]-p1[0]) > (p2[1]-p1[1]) * (p3[0]-p1[0])
            
        return ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D)

    def estimate_speed_line_crossing(self, track_id: int, current_center: Tuple[int, int], 
                                     previous_center: Optional[Tuple[int, int]], frame_id: int) -> Optional[float]:
        """
        Method 1: Estimates speed by timing how long a vehicle takes to travel between LINE1 and LINE2.
        """
        if previous_center is None:
            return self.last_estimated_speed.get(track_id)
            
        if track_id not in self.line_records:
            self.line_records[track_id] = {"line1_frame": None, "line2_frame": None, "speed_kmh": None}
            
        record = self.line_records[track_id]
        
        # If speed is already computed, return it
        if record["speed_kmh"] is not None:
            return record["speed_kmh"]
            
        trajectory = (previous_center, current_center)
        
        # Check intersection with LINE1
        if record["line1_frame"] is None:
            if self._line_intersection(trajectory, config.LINE1):
                record["line1_frame"] = frame_id
                logger.info(f"Vehicle {track_id} crossed LINE 1 at frame {frame_id}")
                
        # Check intersection with LINE2
        if record["line2_frame"] is None:
            if self._line_intersection(trajectory, config.LINE2):
                record["line2_frame"] = frame_id
                logger.info(f"Vehicle {track_id} crossed LINE 2 at frame {frame_id}")
                
        # Calculate speed once both lines have been crossed (supports upstream or downstream)
        if record["line1_frame"] is not None and record["line2_frame"] is not None:
            frames_taken = abs(record["line2_frame"] - record["line1_frame"])
            if frames_taken > 0:
                time_seconds = frames_taken / self.fps
                # speed = distance / time (m/s)
                speed_mps = self.distance_meters / time_seconds
                # Convert to km/h (1 m/s = 3.6 km/h)
                speed_kmh = speed_mps * 3.6
                
                # Filter out obvious outliers
                if speed_kmh < 280.0:
                    record["speed_kmh"] = round(speed_kmh, 1)
                    self.last_estimated_speed[track_id] = record["speed_kmh"]
                else:
                    record["speed_kmh"] = None  # Reset as noise
            else:
                # Handled zero frame duration boundary case
                record["speed_kmh"] = 120.0  # Safe high speed boundary
                self.last_estimated_speed[track_id] = 120.0
                
        # Return the computed speed or the last known speed
        return record["speed_kmh"] if record["speed_kmh"] is not None else self.last_estimated_speed.get(track_id)

    def estimate_speed_perspective(self, track_id: int, current_center: Tuple[int, int], 
                                   frame_id: int, window_size: int = 10) -> Optional[float]:
        """
        Method 2: Estimates speed in real-time by mapping screen pixels to road coordinates (meters)
        and tracking distance changes over a sliding frame window.
        """
        # Convert current center pixel coordinate to meters
        xm, ym = self.transformer.pixel_to_meter(current_center)
        
        if track_id not in self.trajectory_meters:
            self.trajectory_meters[track_id] = []
            
        self.trajectory_meters[track_id].append((frame_id, (xm, ym)))
        
        # Maintain window size
        if len(self.trajectory_meters[track_id]) > window_size:
            self.trajectory_meters[track_id].pop(0)
            
        trajectory = self.trajectory_meters[track_id]
        
        # We need at least 5 frames to calculate a stable speed (smooths out jitter)
        if len(trajectory) < 5:
            return self.last_estimated_speed.get(track_id)
            
        # Compute speed between start and end of the sliding window
        start_frame, (x_start, y_start) = trajectory[0]
        end_frame, (x_end, y_end) = trajectory[-1]
        
        delta_frames = end_frame - start_frame
        if delta_frames <= 0:
            return self.last_estimated_speed.get(track_id)
            
        time_seconds = delta_frames / self.fps
        
        # Calculate real world Euclidean distance in meters
        distance = math.sqrt((x_end - x_start)**2 + (y_end - y_start)**2)
        
        # Speed in meters/second
        speed_mps = distance / time_seconds
        # Speed in km/h
        speed_kmh = speed_mps * 3.6
        
        # Low pass filter (smoothing out camera noise)
        if track_id in self.last_estimated_speed:
            prev_speed = self.last_estimated_speed[track_id]
            # 80% weight to history, 20% to new measurement
            smoothed_speed = (prev_speed * 0.8) + (speed_kmh * 0.2)
        else:
            smoothed_speed = speed_kmh
            
        # Store and return
        if smoothed_speed > config.MIN_SPEED_DISPLAY:
            self.last_estimated_speed[track_id] = round(smoothed_speed, 1)
            return self.last_estimated_speed[track_id]
        else:
            self.last_estimated_speed[track_id] = 0.0
            return 0.0

    def estimate(self, track_id: int, current_center: Tuple[int, int], 
                 previous_center: Optional[Tuple[int, int]], frame_id: int) -> Optional[float]:
        """
        High-level speed estimation proxy that routes to either Method 1 or Method 2.
        """
        if self.method == "perspective_warp":
            return self.estimate_speed_perspective(track_id, current_center, frame_id)
        else:
            return self.estimate_speed_line_crossing(track_id, current_center, previous_center, frame_id)
