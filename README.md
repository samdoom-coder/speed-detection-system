# Traffic Vehicle Speed Detection System 🚀

A production-quality, modular, real-time **Traffic Vehicle Speed Detection and Tracking System** built in Python using **OpenCV** and **Ultralytics YOLO** with **ByteTrack**.

This system detects and tracks multiple vehicle classes, estimates their speeds in km/h using line crossing or perspective warp models, monitors speed limits, logs infractions with picture-in-picture captured snapshots, and exports traffic analysis reports to CSV.

---

## 🌟 Key Features

*   **Multi-Class Detection**: Powered by YOLO, tracking only target vehicle classes: `car`, `motorcycle`, `bus`, and `truck`.
*   **Unique Identity Tracking**: Integrated with **ByteTrack** for high-precision, multi-object temporal identity tracking (ID remains stable across frame occlusions).
*   **Dual-Method Speed Estimation**:
    *   **Method 1: Line Crossing (Preferred)**: Times the interval of a vehicle crossing between two virtual sensor lines.
    *   **Method 2: Perspective Warping (BEV)**: Computes a Homography Warp matrix to project the camera viewport into a flat Bird's Eye View (BEV), measuring physical distances in real world meters.
*   **Dynamic Visual Heads-Up Display (HUD)**: Displays real-time statistical summaries (FPS, total count, class breakdown, average traffic speed, peak traffic speed).
*   **Automatic Infraction Catching**: Auto-saves a captured snapshot of overspeeding vehicles with a crop picture-in-picture inset of the target vehicle.
*   **CSV Traffic Logging**: Outputs detailed record logs (Vehicle ID, Class, Speed, Precise Time, Compliance, Frame).
*   **Lane & Density Counting**: Automatically detects lane assignments (1, 2, or 3) based on vehicle coordinates.
*   **Density Heatmap (Bonus)**: Blends a smoothed density heatmap of traffic trajectories onto the video stream.

---

## 📁 Project Structure

```text
traffic-speed-detector/
├── app.py                  # Main orchestration & processing loop
├── config.py               # Centralized hyperparameters & line settings
├── detector.py             # YOLO vehicle detector and ROI handler
├── tracker.py              # ByteTrack interface for persistent vehicle identities
├── speed_estimator.py      # Speed calculation engines (Line Crossing & BEV)
├── line_counter.py         # Lane classifier & vehicle counter stats
├── visualization.py        # Video canvas, HUD overlays, bounding box & trajectory drawers
├── utils.py                # CSV recorders, model downloaders, screenshot managers
├── requirements.txt        # PIP dependencies
└── README.md               # Extensive guide and methodology documentation
```

---

## 🚀 Speed Estimation Methodology

### Method 1: Virtual Line Crossing (Preferred)
In this method, two virtual line segments are configured: **Line A (Entry)** and **Line B (Exit)**.
1. The system tracks a vehicle's center point coordinate, $C = (cx, cy)$.
2. When the center point segment from frame $T$ to frame $T+1$ intersects with **Line A**, the frame number is stored ($f_{start}$).
3. When it intersects with **Line B**, the exit frame number is stored ($f_{end}$).
4. The frame duration is calculated: $\Delta F = |f_{end} - f_{start}|$.
5. Given the camera's frame rate ($FPS$) and the known physical distance between lines ($d_{meters}$):
   $$\text{Time } (t) = \frac{\Delta F}{FPS} \text{ seconds}$$
   $$\text{Speed } (v) = \frac{d_{meters}}{t} \text{ meters/second}$$
6. Convert to km/h:
   $$\text{Speed } (km/h) = v \times 3.6$$

### Method 2: Perspective Warping (Bird's Eye View)
Standard pixel distances are non-linear due to perspective foreshortening (objects further away look smaller and move slower in pixel space). 
To solve this, Method 2 uses **Planar Homography**:
1. The user defines 4 points on the road plane in pixels (`SRC_POINTS`) and their corresponding real-world dimensions in meters (`DST_POINTS`).
2. OpenCV computes a transformation matrix $H$ via:
   $$H = \text{cv2.getPerspectiveTransform}(SRC\_POINTS, DST\_POINTS)$$
3. Every tracked vehicle's center point $(x, y)$ is projected into world coordinate meters $(X_w, Y_w)$ via:
   $$\begin{bmatrix} X' \\ Y' \\ W' \end{bmatrix} = H \times \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}, \quad X_w = \frac{X'}{W'}, \quad Y_w = \frac{Y'}{W'}$$
4. Speed is computed dynamically frame-by-frame on a sliding temporal window of 10 frames:
   $$Distance = \sqrt{(X_{w\_end} - X_{w\_start})^2 + (Y_{w\_end} - Y_{w\_start})^2}$$
   $$Speed = \frac{Distance}{Time} \times 3.6$$
5. A low-pass moving-average filter is applied to smooth out boundary box coordinate jitter.

---

## ⚙️ Configuration File (`config.py`)

All core constants and lines can be calibrated directly inside `config.py`:
*   `YOLO_MODEL`: Path to model (`models/yolo11n.pt`).
*   `ESTIMATION_METHOD`: Toggle between `"line_crossing"` or `"perspective_warp"`.
*   `LINE1` & `LINE2`: Virtual coordinates representing line segments for Method 1.
*   `DISTANCE_METERS`: True physical road distance between virtual lines.
*   `SRC_POINTS` & `DST_POINTS`: Homography trapezoid coordinate mappings.
*   `OVERSPEED_LIMIT`: Allowed speed limit (km/h) for infraction screenshots.

---

## 📦 Installation & Setup

### Prerequisites
*   Python 3.11+
*   Pip
*   FFmpeg (optional, required for some video formatting)

### 1. Install Dependencies
Navigate to the directory and run:
```bash
pip install -r requirements.txt
```

### 2. Prepare Inputs
Place your input video in a `videos` directory as `videos/input.mp4`.
If the YOLO model weights are missing from the `models` folder, the detector automatically downloads the latest official Ultralytics weights on startup.

### 3. Run the Detection System

To run with default settings:
```bash
python app.py --source videos/input.mp4
```

To run using the **Perspective Warping (BEV)** method:
```bash
python app.py --source videos/input.mp4 --method perspective_warp
```

To run with a custom speed limit and enable density **heatmap overlays**:
```bash
python app.py --source videos/input.mp4 --overspeed 70 --heatmap
```

To stream from a local **Webcam**:
```bash
python app.py --source 0
```

---

## 📊 Outputs & Reports

The system automatically generates multiple files in the workspace:
1.  **Annotated Video**: Saved at `output/result.mp4` showing full vehicle paths, IDs, speeds, lines, and the HUD statistics panel.
2.  **CSV Traffic Report**: Saved at `output/report.csv` containing columns for auditing traffic safety:
    *   `Vehicle ID`, `Class`, `Speed (km/h)`, `Timestamp`, `Overspeed` (YES/NO), `Frame`
3.  **Speed Snapshots**: Saved inside `screenshots/` directory. Each image features a dual layout:
    *   The full scene capture highlighting the target vehicle.
    *   A cropped high-resolution thumbnail inset of the vehicle in the top right corner.

---

## 🛡️ Error Handling
*   **Model Fallback**: If the custom path model is corrupt, the script attempts to download a clean build.
*   **Frame Drift**: Gracefully completes execution when the video stream ends.
*   **ROI Shielding**: Prevents false positive noise (trees, clouds, passing people) by supporting a crop ROI boundary mask (`ROI_BOX` in `config.py`).
*   **Tracking Drift**: Automatically purges stale trajectories and trails of cars that have exited the scene boundaries.
