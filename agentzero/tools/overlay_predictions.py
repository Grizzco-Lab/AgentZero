"""Tool to overlay predicted controller inputs on video"""

import argparse
from pathlib import Path
import cv2
import pandas as pd
from tqdm import tqdm

from agentzero.common import time_sync, viz


def overlay_predictions_on_video(
    video_path: Path,
    predictions_csv: Path,
    output_path: Path,
    position: str = "bottom-left",
    fps: float = 30.0
):
    """Overlay predicted controller inputs on video.
    
    Args:
        video_path: Path to video file
        predictions_csv: Path to predictions CSV
        output_path: Path to output video
        position: Overlay position
        fps: Video FPS
    """
    # Load predictions
    predictions_df = pd.read_csv(predictions_csv)
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, video_fps, (width, height))
    
    # Process frames
    for frame_idx in tqdm(range(total_frames), desc="Overlaying predictions"):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get timestamp
        timestamp_ms = time_sync.frame_to_video_time(frame_idx, video_fps)
        
        # Find matching prediction
        matched_pred = time_sync.align_timestamp(
            timestamp_ms, predictions_df, tolerance_ms=50.0, interpolate=False
        )
        
        if matched_pred is not None:
            # Convert to dictionary
            pred_dict = matched_pred.to_dict()
            
            # Overlay predictions
            frame = viz.overlay_inputs(frame, pred_dict, position)
        
        # Add timestamp and "PREDICTION" label
        time_text = f"{timestamp_ms/1000.0:.2f}s"
        viz.put_text_with_background(frame, time_text, (10, height - 10))
        viz.put_text_with_background(
            frame, "PREDICTION", (10, 30),
            color=(0, 255, 255), bg_color=(0, 0, 128)
        )
        
        # Write frame
        out.write(frame)
    
    # Cleanup
    cap.release()
    out.release()
    
    print(f"\n✓ Video with overlaid predictions saved to: {output_path}")


def main():
    """CLI for overlaying predictions."""
    parser = argparse.ArgumentParser(
        description="Overlay predicted controller inputs on video"
    )
    parser.add_argument('video_path', type=Path, help="Path to video file")
    parser.add_argument('predictions_csv', type=Path,
                        help="Path to predictions CSV")
    parser.add_argument('-o', '--output', type=Path, required=True,
                        help="Output video file")
    parser.add_argument('--position', type=str, default="bottom-left",
                        choices=["bottom-left", "bottom-right", "top-left", "top-right"],
                        help="Overlay position")
    parser.add_argument('--fps', type=float, default=30.0,
                        help="Video FPS (default: 30.0)")
    
    args = parser.parse_args()
    
    overlay_predictions_on_video(
        args.video_path, args.predictions_csv, args.output,
        args.position, args.fps
    )


if __name__ == '__main__':
    main()
