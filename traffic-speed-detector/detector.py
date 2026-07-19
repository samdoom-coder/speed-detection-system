import os
import logging
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import cv2
from ultralytics import YOLO
import config

logger = logging.getLogger(__name__)

class VehicleDetector:
    """
    Handles initialization of YOLO model, running inference on frames,
    applying region of interest (ROI) masks, and filtering detections for vehicle classes.
    """
    def __init__(self, model_path: str = config.YOLO_MODEL, conf_threshold: float = config.CONFIDENCE_THRESHOLD):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.classes = config.VEHICLE_CLASSES
        
        # Download / load model safely
        self._load_model()

    def _load_model(self) -> None:
        """Loads the YOLO model, downloading it automatically if not found."""
        try:
            logger.info(f"Loading YOLO model from: {self.model_path}")
            # Ensure model folder exists
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            self.model = YOLO(self.model_path)
            logger.info("YOLO model loaded successfully.")
        except Exception as e:
            logger.error(f"Error loading YOLO model: {e}")
            raise FileNotFoundError(f"Failed to load YOLO model at {self.model_path}. Error: {e}")

    def apply_roi(self, frame: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Applies a Region of Interest (ROI) bounding box crop to the frame.
        Returns the cropped frame and the bounding coordinates (xmin, ymin, xmax, ymax) in absolute pixels
        to offset detected coordinates back to original frame coordinates.
        """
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
        """
        Runs YOLO detection on the provided frame, crops by ROI if configured,
        and filters predictions to vehicle classes (car, motorcycle, bus, truck) above the confidence threshold.
        
        Returns:
            List of dicts: [
                {
                    "bbox": [x1, y1, x2, y2],  # Absolute original frame coordinates
                    "confidence": float,
                    "class_id": int,
                    "class_name": str
                },
                ...
            ]
        """
        # Apply ROI if defined
        img_to_detect, roi_offset = self.apply_roi(frame)
        ox, oy, _, _ = roi_offset

        try:
            # Run inference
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
                    # Extract bounding box in xyxy format
                    xyxy = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    
                    # Convert coordinates back to original frame coordinate system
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
            return []
