"""Time synchronization utilities for aligning video frames with controller inputs"""

from typing import Optional, Tuple
import numpy as np
import pandas as pd


def align_timestamp(
    video_time_ms: float,
    input_df: pd.DataFrame,
    tolerance_ms: float = 50.0,
    interpolate: bool = True
) -> Optional[pd.Series]:
    """Align a video timestamp with the closest input timestamp.
    
    Args:
        video_time_ms: Timestamp from video in milliseconds
        input_df: DataFrame with 'timestamp_ms' column and input data
        tolerance_ms: Maximum time difference to consider a match
        interpolate: If True, interpolate between timestamps
        
    Returns:
        Series with input data for the given time, or None if no match
    """
    if input_df.empty or 'timestamp_ms' not in input_df.columns:
        return None
    
    timestamps = input_df['timestamp_ms'].values
    
    # Find closest timestamp
    idx = np.searchsorted(timestamps, video_time_ms)
    
    if idx == 0:
        # Before first timestamp
        if abs(timestamps[0] - video_time_ms) <= tolerance_ms:
            return input_df.iloc[0]
        return None
    
    if idx >= len(timestamps):
        # After last timestamp
        if abs(timestamps[-1] - video_time_ms) <= tolerance_ms:
            return input_df.iloc[-1]
        return None
    
    # Between two timestamps
    prev_time = timestamps[idx - 1]
    next_time = timestamps[idx]
    
    # Check if within tolerance of either timestamp
    if abs(prev_time - video_time_ms) <= tolerance_ms:
        if interpolate and abs(next_time - video_time_ms) <= tolerance_ms:
            # Interpolate between prev and next
            return interpolate_inputs(
                input_df.iloc[idx - 1],
                input_df.iloc[idx],
                prev_time,
                next_time,
                video_time_ms
            )
        return input_df.iloc[idx - 1]
    
    if abs(next_time - video_time_ms) <= tolerance_ms:
        return input_df.iloc[idx]
    
    # No match within tolerance
    if interpolate and (next_time - prev_time) <= 2 * tolerance_ms:
        # Still interpolate if gap is reasonable
        return interpolate_inputs(
            input_df.iloc[idx - 1],
            input_df.iloc[idx],
            prev_time,
            next_time,
            video_time_ms
        )
    
    return None


def interpolate_inputs(
    prev_inputs: pd.Series,
    next_inputs: pd.Series,
    prev_time: float,
    next_time: float,
    target_time: float
) -> pd.Series:
    """Interpolate input values between two timestamps.
    
    Args:
        prev_inputs: Input data at previous timestamp
        next_inputs: Input data at next timestamp
        prev_time: Previous timestamp in milliseconds
        next_time: Next timestamp in milliseconds
        target_time: Target timestamp to interpolate to
        
    Returns:
        Interpolated input data
    """
    # Calculate interpolation factor
    alpha = (target_time - prev_time) / (next_time - prev_time)
    alpha = np.clip(alpha, 0.0, 1.0)
    
    # Copy previous inputs as base
    result = prev_inputs.copy()
    result['timestamp_ms'] = target_time
    
    # Interpolate continuous values (sticks)
    stick_columns = ['lstick_x', 'lstick_y', 'rstick_x', 'rstick_y']
    for col in stick_columns:
        if col in prev_inputs.index:
            result[col] = prev_inputs[col] * (1 - alpha) + next_inputs[col] * alpha
    
    # For buttons, use threshold (0.5) to decide
    button_columns = [
        'a', 'b', 'x', 'y', 'l', 'r', 'zl', 'zr',
        'plus', 'minus', 'dpad_up', 'dpad_down', 'dpad_left', 'dpad_right'
    ]
    for col in button_columns:
        if col in prev_inputs.index:
            # If either input has button pressed and we're close enough, keep it pressed
            if alpha < 0.5:
                result[col] = prev_inputs[col]
            else:
                result[col] = next_inputs[col]
    
    return result


def video_time_to_frame(time_ms: float, fps: float) -> int:
    """Convert video timestamp to frame number.
    
    Args:
        time_ms: Time in milliseconds
        fps: Video frames per second
        
    Returns:
        Frame number (0-indexed)
    """
    return int((time_ms / 1000.0) * fps)


def frame_to_video_time(frame: int, fps: float) -> float:
    """Convert frame number to video timestamp.
    
    Args:
        frame: Frame number (0-indexed)
        fps: Video frames per second
        
    Returns:
        Time in milliseconds
    """
    return (frame / fps) * 1000.0


def get_frame_times(num_frames: int, fps: float) -> np.ndarray:
    """Get timestamps for all frames in a video.
    
    Args:
        num_frames: Total number of frames
        fps: Video frames per second
        
    Returns:
        Array of timestamps in milliseconds
    """
    frame_numbers = np.arange(num_frames)
    return frame_to_video_time(frame_numbers, fps)


def get_duration_ms(num_frames: int, fps: float) -> float:
    """Calculate video duration from frame count and FPS.
    
    Args:
        num_frames: Total number of frames
        fps: Video frames per second
        
    Returns:
        Duration in milliseconds
    """
    return (num_frames / fps) * 1000.0
