"""Tool to overlay true controller inputs on video"""

import argparse
from pathlib import Path
import cv2
from tqdm import tqdm

from agentzero.common import io, time_sync, viz


def overlay_inputs_on_video(
    run_dir: Path,
    output_path: Path,
    position: str = "bottom-left",
    fps: float = 30.0
):
    """Overlay controller inputs on video.
    
    Args:
        run_dir: Path to run directory
        output_path: Path to output video
        position: Overlay position
        fps: Video FPS
    """
    # Load metadata and inputs
    metadata = io.load_run_metadata(run_dir)
    inputs_df = io.load_run_inputs(run_dir)
    video_path = io.get_run_video_path(run_dir)
    
    if video_path is None:
        raise FileNotFoundError(f"No video found in {run_dir}")
    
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
    for frame_idx in tqdm(range(total_frames), desc="Overlaying inputs"):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get timestamp
        timestamp_ms = time_sync.frame_to_video_time(frame_idx, video_fps)
        
        # Find matching inputs
        matched_inputs = time_sync.align_timestamp(
            timestamp_ms, inputs_df, tolerance_ms=50.0, interpolate=True
        )
        
        if matched_inputs is not None:
            # Convert to dictionary
            inputs_dict = matched_inputs.to_dict()
            
            # Overlay inputs
            frame = viz.overlay_inputs(frame, inputs_dict, position)
        
        # Add timestamp
        time_text = f"{timestamp_ms/1000.0:.2f}s"
        viz.put_text_with_background(frame, time_text, (10, height - 10))
        
        # Write frame
        out.write(frame)
    
    # Cleanup
    cap.release()
    out.release()
    
    print(f"\n✓ Video with overlaid inputs saved to: {output_path}")


def main():
    """CLI for overlaying inputs."""
    parser = argparse.ArgumentParser(
        description="Overlay controller inputs on video"
    )
    parser.add_argument('run_dir', type=Path, help="Path to run directory")
    parser.add_argument('-o', '--output', type=Path, required=True,
                        help="Output video file")
    parser.add_argument('--position', type=str, default="bottom-left",
                        choices=["bottom-left", "bottom-right", "top-left", "top-right"],
                        help="Overlay position")
    parser.add_argument('--fps', type=float, default=30.0,
                        help="Video FPS (default: 30.0)")
    
    args = parser.parse_args()
    
    overlay_inputs_on_video(args.run_dir, args.output, args.position, args.fps)


if __name__ == '__main__':
    main()
