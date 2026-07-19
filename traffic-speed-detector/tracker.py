import logging
from typing import List, Dict, Any
import numpy as np
import config

logger = logging.getLogger(__name__)

class VehicleTracker:
    """
    Maintains vehicle identities across video frames using ByteTrack.
    Utilizes the optimized, native Ultralytics tracking API with persistent state management.
    """
    def __init__(self, model):
        """
        Initializes the tracker using the loaded YOLO model instance.
        """
        self.model = model
        self.classes = config.VEHICLE_CLASSES
        self.conf_threshold = config.CONFIDENCE_THRESHOLD

    def track(self, frame: np.ndarray, frame_id: int) -> List[Dict[str, Any]]:
        """
        Runs ByteTrack over the current frame and extracts active tracking records.
        
        Returns:
            List of dicts: [
                {
                    "track_id": int,
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float,
                    "class_id": int,
                    "class_name": str,
                    "center": (x, y)
                },
                ...
            ]
        """
        try:
            # We use persist=True to tell YOLO to maintain the same tracker state.
            # We supply tracker="bytetrack.yaml" to use ByteTrack.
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
            
            # If no boxes are tracked, return empty list
            if boxes is None or boxes.id is None:
                return tracked_objects
                
            # Extract boxes, ids, classes, confidences
            xyxys = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.cpu().numpy().astype(int)
            clss = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            
            for i in range(len(track_ids)):
                x1, y1, x2, y2 = xyxys[i]
                tid = track_ids[i]
                cls_id = clss[i]
                conf = confs[i]
                
                # Calculate bounding box center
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
            return []
