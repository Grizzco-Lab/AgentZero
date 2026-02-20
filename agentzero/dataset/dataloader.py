"""PyTorch Dataset and DataLoader for AgentZero"""

from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import cv2

from agentzero.dataset.transforms import VideoTransform, InputTransform


class AgentZeroDataset(Dataset):
    """PyTorch Dataset for AgentZero training data."""
    
    def __init__(
        self,
        dataset_dir: Path,
        runs: Optional[List[str]] = None,
        video_transform: Optional[VideoTransform] = None,
        input_transform: Optional[InputTransform] = None,
        frame_stack: int = 1
    ):
        """Initialize dataset.
        
        Args:
            dataset_dir: Path to processed dataset directory
            runs: List of run IDs to include, or None for all runs
            video_transform: Optional video transformation
            input_transform: Optional input transformation
            frame_stack: Number of consecutive frames to stack
        """
        self.dataset_dir = Path(dataset_dir)
        self.video_transform = video_transform
        self.input_transform = input_transform
        self.frame_stack = frame_stack
        
        # Load data
        self.samples = []
        self._load_runs(runs)
        
        # Define button and stick columns
        self.button_columns = [
            'a', 'b', 'x', 'y', 'l', 'r', 'zl', 'zr',
            'plus', 'minus', 'dpad_up', 'dpad_down', 'dpad_left', 'dpad_right'
        ]
        self.stick_columns = ['lstick_x', 'lstick_y', 'rstick_x', 'rstick_y']
    
    def _load_runs(self, runs: Optional[List[str]] = None):
        """Load samples from run directories.
        
        Args:
            runs: List of run IDs to include, or None for all
        """
        # Find all run directories
        run_dirs = []
        for item in self.dataset_dir.iterdir():
            if item.is_dir() and item.name.startswith('run_'):
                if runs is None or item.name in runs:
                    run_dirs.append(item)
        
        # Load samples from each run
        for run_dir in sorted(run_dirs):
            frames_csv = run_dir / "frames.csv"
            if not frames_csv.exists():
                continue
            
            df = pd.read_csv(frames_csv)
            
            # Add samples (with frame stacking support)
            for idx in range(len(df) - self.frame_stack + 1):
                sample = {
                    'run_dir': run_dir,
                    'frame_indices': list(range(idx, idx + self.frame_stack)),
                    'data': df.iloc[idx + self.frame_stack - 1]  # Use last frame's inputs
                }
                self.samples.append(sample)
    
    def __len__(self) -> int:
        """Get dataset size."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (frame, inputs) where:
            - frame: Tensor with shape (C, H, W) or (C*frame_stack, H, W)
            - inputs: Dictionary with 'sticks' and 'buttons' tensors
        """
        sample = self.samples[idx]
        run_dir = sample['run_dir']
        frame_indices = sample['frame_indices']
        data = sample['data']
        
        # Load frame(s)
        frames = []
        for frame_idx in frame_indices:
            # Reconstruct frame path
            frame_filename = f"frame_{frame_idx:06d}.jpg"
            frame_path = run_dir / "frames" / frame_filename
            
            # Load frame
            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise ValueError(f"Failed to load frame: {frame_path}")
            
            # Apply transform
            if self.video_transform:
                frame = self.video_transform(frame)
            
            frames.append(frame)
        
        # Stack frames if needed
        if self.frame_stack > 1:
            frame = np.concatenate(frames, axis=-1)
        else:
            frame = frames[0]
        
        # Convert to tensor (H, W, C) -> (C, H, W)
        frame_tensor = torch.from_numpy(frame).permute(2, 0, 1).float()
        
        # Extract inputs
        inputs_dict = data.to_dict()
        
        # Apply input transform if provided
        if self.input_transform:
            inputs_dict = self.input_transform(inputs_dict)
        
        # Separate sticks and buttons
        sticks = torch.tensor([
            inputs_dict.get(col, 0.0) for col in self.stick_columns
        ], dtype=torch.float32)
        
        buttons = torch.tensor([
            int(inputs_dict.get(col, 0)) for col in self.button_columns
        ], dtype=torch.float32)
        
        inputs = {
            'sticks': sticks,
            'buttons': buttons
        }
        
        return frame_tensor, inputs


def create_dataloader(
    dataset_dir: Path,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    runs: Optional[List[str]] = None,
    video_transform: Optional[VideoTransform] = None,
    input_transform: Optional[InputTransform] = None,
    frame_stack: int = 1
) -> DataLoader:
    """Create a DataLoader for AgentZero dataset.
    
    Args:
        dataset_dir: Path to processed dataset directory
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        runs: List of run IDs to include, or None for all
        video_transform: Optional video transformation
        input_transform: Optional input transformation
        frame_stack: Number of consecutive frames to stack
        
    Returns:
        PyTorch DataLoader
    """
    dataset = AgentZeroDataset(
        dataset_dir=dataset_dir,
        runs=runs,
        video_transform=video_transform,
        input_transform=input_transform,
        frame_stack=frame_stack
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )


def split_dataset(
    dataset_dir: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:
    """Split runs into train/val/test sets.
    
    Args:
        dataset_dir: Path to processed dataset directory
        train_ratio: Fraction of data for training
        val_ratio: Fraction for validation
        test_ratio: Fraction for testing
        seed: Random seed
        
    Returns:
        Tuple of (train_runs, val_runs, test_runs)
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")
    
    # Find all runs
    runs = []
    for item in Path(dataset_dir).iterdir():
        if item.is_dir() and item.name.startswith('run_'):
            runs.append(item.name)
    
    runs = sorted(runs)
    
    # Shuffle runs
    np.random.seed(seed)
    np.random.shuffle(runs)
    
    # Split
    n = len(runs)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_runs = runs[:train_end]
    val_runs = runs[train_end:val_end]
    test_runs = runs[val_end:]
    
    return train_runs, val_runs, test_runs
