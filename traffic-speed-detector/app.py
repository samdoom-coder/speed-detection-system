import argparse
import logging
import time
import cv2
import numpy as np
from tqdm import tqdm
import os
import sys

# Ensure current directory is on pythonpath for easy relative imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from detector import VehicleDetector
from tracker import VehicleTracker
from speed_estimator import SpeedEstimator
from line_counter import TrafficCounter
from visualization import Visualizer
import utils

# Set up logging formatting
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("TrafficSpeedDetector")

def run_speed_detection(
    source_path: str,
    method: str,
    distance_meters: float,
    overspeed_limit: float,
    save_video: bool,
    save_csv: bool,
    show_heatmap: bool
) -> None:
    """
    Main orchestration loop for vehicle speed detection, tracking, and overspeed capture.
    """
    # Overwrite configuration defaults with parameters if supplied
    config.VIDEO_PATH = source_path
    config.ESTIMATION_METHOD = method
    config.DISTANCE_METERS = distance_meters
    config.OVERSPEED_LIMIT = overspeed_limit
    
    # Verify file paths and setup
    utils.check_inputs(config.VIDEO_PATH, config.YOLO_MODEL)
    
    # Initialize Video Capture
    # If source is numeric, treat it as webcam
    try:
        source_id = int(config.VIDEO_PATH)
        cap = cv2.VideoCapture(source_id)
        logger.info(f"Initialized webcam stream source: {source_id}")
    except ValueError:
        cap = cv2.VideoCapture(config.VIDEO_PATH)
        logger.info(f"Initialized video file source: {config.VIDEO_PATH}")
        
    if not cap.isOpened():
        logger.error(f"Failed to open video source: {config.VIDEO_PATH}")
        return

    # Extract Video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if fps <= 0:
        fps = 30.0  # Safe default if reading stream or file fails to report FPS
        
    logger.info(f"Video Properties: Resolution={width}x{height}, FPS={fps:.1f}, Frames={total_frames}")

    # Initialize Modules
    detector = VehicleDetector()
    tracker = VehicleTracker(detector.model)
    speed_estimator = SpeedEstimator(fps=fps, method=config.ESTIMATION_METHOD, distance_meters=config.DISTANCE_METERS)
    counter = TrafficCounter(lane_count=4)
    visualizer = Visualizer(width=width, height=height)
    
    csv_writer = utils.CSVReportWriter(config.OUTPUT_CSV) if save_csv else None

    # Set up Video Writer if saving output
    video_writer = None
    if save_video:
        os.makedirs(os.path.dirname(config.OUTPUT_VIDEO), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(config.OUTPUT_VIDEO, fourcc, fps, (width, height))
        logger.info(f"Writing annotated video output to: {config.OUTPUT_VIDEO}")

    # Tracking storage
    previous_centers = {}  # track_id -> (cx, cy)
    captured_overspeed_ids = set()  # track_id (prevents multiple captures of same vehicle)
    
    frame_id = 0
    start_time = time.time()
    
    # Progress Bar setup (only for video files)
    pbar = tqdm(total=total_frames, desc="Processing Video Frames") if total_frames > 0 else None

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                logger.info("End of video stream or failed to read frame.")
                break
                
            frame_id += 1
            frame_time_start = time.time()
            
            # 1. Run Tracker
            tracked_vehicles = tracker.track(frame, frame_id)
            active_ids = set()
            
            # 2. Estimate Speed & Count Vehicles
            for vehicle in tracked_vehicles:
                tid = vehicle["track_id"]
                active_ids.add(tid)
                
                center = vehicle["center"]
                prev_center = previous_centers.get(tid)
                cname = vehicle["class_name"]
                
                # Estimate speed
                speed = speed_estimator.estimate(tid, center, prev_center, frame_id)
                
                # If speed estimation is completed successfully
                is_overspeed = False
                if speed is not None and speed > 0:
                    # Update running stats
                    counter.register_speed(speed)
                    
                    # Log to counter (adds to totals and divides by lane)
                    is_new_vehicle = counter.register_vehicle(tid, cname, center, width)
                    
                    # Log speeding status
                    is_overspeed = speed > config.OVERSPEED_LIMIT
                    
                    if is_overspeed and tid not in captured_overspeed_ids:
                        captured_overspeed_ids.add(tid)
                        # Save Screenshot of overspeeding vehicle
                        utils.save_overspeed_screenshot(frame, tid, speed, frame_id, vehicle["bbox"])
                        
                        # Log immediately to CSV
                        if csv_writer:
                            csv_writer.write_record(tid, cname, speed, True, frame_id)
                    elif is_new_vehicle and csv_writer:
                        # Log normal vehicle to CSV
                        csv_writer.write_record(tid, cname, speed, False, frame_id)
                        
                # Update visual drawing state
                visualizer.draw_vehicle(frame, vehicle, speed, is_overspeed)
                
                # Update tracking positions for next frame
                previous_centers[tid] = center
                
            # 3. Visual overlays
            visualizer.clean_stale_trajectories(active_ids)
            visualizer.draw_virtual_lines(frame, config.ESTIMATION_METHOD)
            
            # Calculate dynamic FPS
            frame_duration = time.time() - frame_time_start
            live_fps = 1.0 / frame_duration if frame_duration > 0 else fps
            
            # Heatmap generation bonus
            if show_heatmap:
                frame = visualizer.generate_heatmap(frame)
                
            # Draw overlay HUD
            stats = counter.get_stats()
            frame = visualizer.draw_hud(frame, stats, live_fps)
            
            # Write out processed frame
            if video_writer:
                video_writer.write(frame)
                
            # Update CLI progress
            if pbar:
                pbar.update(1)

    except KeyboardInterrupt:
        logger.info("Process interrupted by user.")
    except Exception as e:
        logger.error(f"Error in main processing loop: {e}", exc_info=True)
    finally:
        # Cleanup
        cap.release()
        if video_writer:
            video_writer.release()
        if pbar:
            pbar.close()
            
        elapsed_time = time.time() - start_time
        logger.info(f"Processing finished in {elapsed_time:.2f} seconds.")
        
        # Display Final Summary Stats
        final_stats = counter.get_stats()
        logger.info("=" * 40)
        logger.info("           TRAFFIC CONTROL SUMMARY")
        logger.info("=" * 40)
        logger.info(f"Total Vehicles Tracked: {final_stats['total_count']}")
        logger.info(f"Vehicle Breakdown: {final_stats['counts']}")
        logger.info(f"Lane Breakdown: {final_stats['lane_counts']}")
        logger.info(f"Average Traffic Speed: {final_stats['avg_speed']} km/h")
        logger.info(f"Maximum Speed Captured: {final_stats['max_speed']} km/h")
        logger.info(f"Total Overspeed Infractions: {len(captured_overspeed_ids)}")
        logger.info("=" * 40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traffic Vehicle Speed Detection System using YOLO and OpenCV")
    parser.add_argument("--source", type=str, default=config.VIDEO_PATH, help="Path to input video file or webcam index")
    parser.add_argument("--method", type=str, default=config.ESTIMATION_METHOD, choices=["line_crossing", "perspective_warp"], help="Speed estimation methodology")
    parser.add_argument("--distance", type=float, default=config.DISTANCE_METERS, help="Distance in meters between measurement lines")
    parser.add_argument("--overspeed", type=float, default=config.OVERSPEED_LIMIT, help="Speed limit in km/h to capture overspeed screenshots")
    parser.add_argument("--save-video", type=str, default="true", help="Save annotated video output ('true' or 'false')")
    parser.add_argument("--save-csv", type=str, default="true", help="Write stats reports to CSV ('true' or 'false')")
    parser.add_argument("--heatmap", action="store_true", help="Generate live traffic density heatmaps overlay")
    
    args = parser.parse_args()
    
    # Helper parses boolean strings
    def parse_bool(val: str) -> bool:
        return val.lower() in ("true", "1", "yes", "y")
        
    run_speed_detection(
        source_path=args.source,
        method=args.method,
        distance_meters=args.distance,
        overspeed_limit=args.overspeed,
        save_video=parse_bool(args.save_video),
        save_csv=parse_bool(args.save_csv),
        show_heatmap=args.heatmap
    )
