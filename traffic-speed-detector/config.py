"""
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
# Line 1 (entry line - upstream)
LINE1 = ((0, 450), (1280, 450))
# Line 2 (exit line - downstream)
LINE2 = ((0, 650), (1280, 650))

# Distance between LINE1 and LINE2 in meters
DISTANCE_METERS = 15.0

# Perspective transformation source and destination points (Method 2)
# Source points: 4 coordinates (top-left, top-right, bottom-right, bottom-left) in pixel space.
# These represent a rectangle on the road plane, stretched into a trapezoid in the camera perspective.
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
# Colors in BGR format (OpenCV standard)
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
# Set to None to use full frame. Useful to filter out noise from trees, sky, or off-road regions.
ROI_BOX = None
