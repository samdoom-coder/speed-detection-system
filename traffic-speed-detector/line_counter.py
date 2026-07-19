import logging
from typing import Dict, Tuple, List, Set, Any
import numpy as np
import config

logger = logging.getLogger(__name__)

class TrafficCounter:
    """
    Handles vehicle counting, lane division, and traffic statistics tracking.
    Divides the road width into configurable lanes to report lane-wise vehicle density.
    """
    def __init__(self, lane_count: int = 3):
        self.lane_count = lane_count
        self.counted_ids: Set[int] = set()
        
        # Statistics storage
        self.vehicle_counts = {
            "car": 0,
            "motorcycle": 0,
            "bus": 0,
            "truck": 0,
            "total": 0
        }
        
        # Lane counters: lane_id (1-indexed) -> count
        self.lane_counts: Dict[int, int] = {i: 0 for i in range(1, lane_count + 1)}
        
        # Speed stats
        self.speeds: List[float] = []

    def get_lane_id(self, cx: int, frame_width: int) -> int:
        """
        Calculates which lane a vehicle is in based on its X coordinate.
        Assumes a uniform horizontal division of the frame.
        """
        # Divide frame width into uniform lanes
        lane_width = frame_width / self.lane_count
        lane_id = int(cx / lane_width) + 1
        return min(max(lane_id, 1), self.lane_count)

    def register_vehicle(self, track_id: int, class_name: str, center: Tuple[int, int], frame_width: int) -> bool:
        """
        Registers and counts a vehicle if it hasn't been counted yet.
        Returns True if newly registered, False if already registered.
        """
        if track_id in self.counted_ids:
            return False
            
        self.counted_ids.add(track_id)
        
        # Update vehicle class counting
        if class_name in self.vehicle_counts:
            self.vehicle_counts[class_name] += 1
        self.vehicle_counts["total"] += 1
        
        # Detect Lane
        lane_id = self.get_lane_id(center[0], frame_width)
        self.lane_counts[lane_id] += 1
        
        logger.info(f"Counted new vehicle ID {track_id} ({class_name}) in Lane {lane_id}")
        return True

    def register_speed(self, speed: float) -> None:
        """Records a valid speed reading to compute running statistics."""
        if speed > 0:
            self.speeds.append(speed)

    def get_stats(self) -> Dict[str, Any]:
        """Returns aggregated traffic data for display and reports."""
        avg_speed = np.mean(self.speeds) if self.speeds else 0.0
        max_speed = np.max(self.speeds) if self.speeds else 0.0
        
        return {
            "counts": self.vehicle_counts,
            "lane_counts": self.lane_counts,
            "avg_speed": round(float(avg_speed), 1),
            "max_speed": round(float(max_speed), 1),
            "total_count": len(self.counted_ids)
        }
