"""Offline inference - run model over video and output predicted actions"""

import argparse
from pathlib import Path
from typing import Dict, Any
import yaml

import torch
import cv2
import pandas as pd
from tqdm import tqdm

from agentzero.common import paths, io, time_sync
from agentzero.dataset.transforms import VideoTransform
from agentzero.models.cnn_policy import create_cnn_policy
from agentzero.models.temporal_policy import create_temporal_policy


def infer_on_video(
    model,
    video_path: Path,
    fps: float,
    video_transform: VideoTransform,
    device: torch.device,
    button_threshold: float = 0.5
) -> pd.DataFrame:
    """Run inference on a video file.
    
    Args:
        model: Trained model
        video_path: Path to video file
        fps: Video FPS
        video_transform: Video transformation pipeline
        device: Device to run on
        button_threshold: Threshold for button predictions
        
    Returns:
        DataFrame with predictions
    """
    model.eval()
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Process frames
    predictions = []
    
    with torch.no_grad():
        for frame_idx in tqdm(range(total_frames), desc="Processing video"):
            ret, frame = cap.read()
            if not ret:
                break
            
            # Get timestamp
            timestamp_ms = time_sync.frame_to_video_time(frame_idx, fps)
            
            # Transform frame
            frame_transformed = video_transform(frame)
            
            # Convert to tensor
            frame_tensor = torch.from_numpy(frame_transformed).permute(2, 0, 1).unsqueeze(0)
            frame_tensor = frame_tensor.to(device).float()
            
            # Predict
            outputs = model.predict(frame_tensor, button_threshold)
            
            # Extract predictions
            sticks = outputs['sticks'][0].cpu().numpy()
            buttons = outputs['buttons'][0].cpu().numpy()
            
            # Store prediction
            pred = {
                'frame_idx': frame_idx,
                'timestamp_ms': timestamp_ms,
                'lstick_x': float(sticks[0]),
                'lstick_y': float(sticks[1]),
                'rstick_x': float(sticks[2]),
                'rstick_y': float(sticks[3]),
            }
            
            # Add button predictions
            button_names = [
                'a', 'b', 'x', 'y', 'l', 'r', 'zl', 'zr',
                'plus', 'minus', 'dpad_up', 'dpad_down', 'dpad_left', 'dpad_right'
            ]
            for i, name in enumerate(button_names):
                pred[name] = int(buttons[i])
            
            predictions.append(pred)
    
    cap.release()
    
    return pd.DataFrame(predictions)


def infer(
    config: Dict[str, Any],
    model_path: Path,
    video_path: Path,
    output_file: Path,
    fps: float
):
    """Run inference and save predictions."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create transforms
    video_config = config.get('video', {})
    video_transform = VideoTransform(
        resize=(video_config.get('resize', {}).get('width', 640),
                video_config.get('resize', {}).get('height', 360)),
        normalize=video_config.get('normalize', True),
        color_format=video_config.get('format', 'RGB')
    )
    
    # Load model
    model_type = config.get('model', {}).get('type', 'cnn_policy')
    if model_type == 'cnn_policy':
        model = create_cnn_policy(config)
    elif model_type == 'temporal_policy':
        model = create_temporal_policy(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    
    print(f"Loaded model from: {model_path}")
    print(f"Processing video: {video_path}")
    
    # Run inference
    predictions_df = infer_on_video(
        model, video_path, fps, video_transform, device
    )
    
    # Save predictions
    predictions_df.to_csv(output_file, index=False)
    
    print(f"\n✓ Predictions saved to: {output_file}")
    print(f"  Total frames: {len(predictions_df)}")


def main():
    """CLI for inference."""
    parser = argparse.ArgumentParser(description="Run AgentZero inference on video")
    parser.add_argument('model_path', type=Path, help="Path to trained model")
    parser.add_argument('video_path', type=Path, help="Path to video file")
    parser.add_argument('-o', '--output', type=Path, default=Path('predictions.csv'),
                        help="Output CSV file for predictions")
    parser.add_argument('--fps', type=float, default=30.0,
                        help="Video FPS (default: 30.0)")
    parser.add_argument('-c', '--config', type=Path, default=None,
                        help="Configuration file")
    
    args = parser.parse_args()
    
    # Load config
    if args.config is None:
        args.config = paths.get_config_dir() / "default.yaml"
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    infer(config, args.model_path, args.video_path, args.output, args.fps)


if __name__ == '__main__':
    main()
