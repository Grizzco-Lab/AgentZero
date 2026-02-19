"""Build dataset from video and input recordings"""

import argparse
import json
from pathlib import Path
from typing import List, Optional, Dict, Any

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from agentzero.common import paths, io, time_sync
from agentzero.dataset.transforms import VideoTransform


def build_dataset_from_run(
    run_dir: Path,
    output_dir: Path,
    config: Dict[str, Any],
    video_transform: Optional[VideoTransform] = None
) -> Dict[str, Any]:
    """Build dataset from a single run.
    
    Args:
        run_dir: Path to run directory
        output_dir: Path to output directory
        config: Configuration dictionary
        video_transform: Optional video transformation pipeline
        
    Returns:
        Dictionary with dataset statistics
    """
    # Load metadata and inputs
    metadata = io.load_run_metadata(run_dir)
    inputs_df = io.load_run_inputs(run_dir)
    video_path = io.get_run_video_path(run_dir)
    
    if video_path is None:
        raise FileNotFoundError(f"No video file found in {run_dir}")
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or metadata.get('fps', 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create output directory
    run_output_dir = output_dir / run_dir.name
    paths.ensure_dir(run_output_dir)
    frames_dir = run_output_dir / "frames"
    paths.ensure_dir(frames_dir)
    
    # Process frames
    frame_data = []
    frames_processed = 0
    frames_matched = 0
    
    tolerance_ms = config.get('sync', {}).get('tolerance_ms', 50.0)
    interpolate = config.get('sync', {}).get('interpolate', True)
    
    for frame_idx in tqdm(range(total_frames), desc=f"Processing {run_dir.name}"):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get timestamp for this frame
        timestamp_ms = time_sync.frame_to_video_time(frame_idx, fps)
        
        # Find matching inputs
        matched_inputs = time_sync.align_timestamp(
            timestamp_ms, inputs_df, tolerance_ms, interpolate
        )
        
        if matched_inputs is None:
            continue
        
        # Apply transforms if provided
        if video_transform:
            frame = video_transform(frame)
        
        # Save frame
        frame_filename = f"frame_{frame_idx:06d}.jpg"
        frame_path = frames_dir / frame_filename
        cv2.imwrite(str(frame_path), frame)
        
        # Store frame data
        frame_data.append({
            'frame_idx': frame_idx,
            'timestamp_ms': timestamp_ms,
            'frame_path': str(frame_path.relative_to(output_dir)),
            **{k: v for k, v in matched_inputs.items() if k != 'timestamp_ms'}
        })
        
        frames_processed += 1
        frames_matched += 1
    
    cap.release()
    
    # Save frame data as CSV
    frame_df = pd.DataFrame(frame_data)
    frame_csv_path = run_output_dir / "frames.csv"
    frame_df.to_csv(frame_csv_path, index=False)
    
    # Save metadata
    output_metadata = {
        **metadata,
        'frames_total': total_frames,
        'frames_processed': frames_processed,
        'frames_matched': frames_matched,
        'fps': fps,
    }
    io.save_json(output_metadata, run_output_dir / "meta.json")
    
    return output_metadata


def build_dataset(
    input_dirs: List[Path],
    output_dir: Path,
    config_path: Optional[Path] = None
) -> None:
    """Build dataset from multiple runs.
    
    Args:
        input_dirs: List of run directories
        output_dir: Output directory for processed dataset
        config_path: Path to configuration file
    """
    # Load configuration
    if config_path:
        import yaml
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}
    
    # Create video transform
    video_config = config.get('video', {})
    transform = VideoTransform(
        resize=(video_config.get('resize', {}).get('width', 640),
                video_config.get('resize', {}).get('height', 360)),
        normalize=video_config.get('normalize', True),
        color_format=video_config.get('format', 'RGB')
    )
    
    # Ensure output directory exists
    paths.ensure_dir(output_dir)
    
    # Process each run
    stats = []
    for run_dir in input_dirs:
        try:
            run_stats = build_dataset_from_run(run_dir, output_dir, config, transform)
            stats.append(run_stats)
            print(f"✓ Processed {run_dir.name}: {run_stats['frames_matched']} frames")
        except Exception as e:
            print(f"✗ Failed to process {run_dir.name}: {e}")
    
    # Save overall statistics
    overall_stats = {
        'num_runs': len(stats),
        'total_frames': sum(s['frames_matched'] for s in stats),
        'runs': stats
    }
    io.save_json(overall_stats, output_dir / "dataset_stats.json")
    
    print(f"\n✓ Dataset built successfully!")
    print(f"  Total runs: {overall_stats['num_runs']}")
    print(f"  Total frames: {overall_stats['total_frames']}")
    print(f"  Output: {output_dir}")


def main():
    """Command-line interface for building datasets."""
    parser = argparse.ArgumentParser(
        description="Build AgentZero dataset from video and input recordings"
    )
    parser.add_argument(
        'input_dirs',
        nargs='+',
        type=Path,
        help='Input run directories'
    )
    parser.add_argument(
        '-o', '--output',
        type=Path,
        required=True,
        help='Output directory for processed dataset'
    )
    parser.add_argument(
        '-c', '--config',
        type=Path,
        default=None,
        help='Configuration file (default: configs/default.yaml)'
    )
    
    args = parser.parse_args()
    
    # Use default config if not specified
    if args.config is None:
        args.config = paths.get_config_dir() / "default.yaml"
    
    build_dataset(args.input_dirs, args.output, args.config)


if __name__ == '__main__':
    main()
