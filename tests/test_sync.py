"""Tests for time synchronization utilities"""

import pytest
import pandas as pd
import numpy as np

from agentzero.common import time_sync


def test_frame_to_video_time():
    """Test frame number to timestamp conversion."""
    # 30 FPS
    assert time_sync.frame_to_video_time(0, 30.0) == 0.0
    assert abs(time_sync.frame_to_video_time(30, 30.0) - 1000.0) < 0.01
    assert abs(time_sync.frame_to_video_time(60, 30.0) - 2000.0) < 0.01
    
    # 60 FPS
    assert abs(time_sync.frame_to_video_time(60, 60.0) - 1000.0) < 0.01


def test_video_time_to_frame():
    """Test timestamp to frame number conversion."""
    # 30 FPS
    assert time_sync.video_time_to_frame(0.0, 30.0) == 0
    assert time_sync.video_time_to_frame(1000.0, 30.0) == 30
    assert time_sync.video_time_to_frame(2000.0, 30.0) == 60
    
    # 60 FPS
    assert time_sync.video_time_to_frame(1000.0, 60.0) == 60


def test_get_duration_ms():
    """Test duration calculation."""
    # 30 FPS, 30 frames = 1 second
    assert abs(time_sync.get_duration_ms(30, 30.0) - 1000.0) < 0.01
    
    # 60 FPS, 120 frames = 2 seconds
    assert abs(time_sync.get_duration_ms(120, 60.0) - 2000.0) < 0.01


def test_align_timestamp_exact_match():
    """Test timestamp alignment with exact match."""
    inputs_df = pd.DataFrame({
        'timestamp_ms': [0, 100, 200, 300],
        'lstick_x': [0.0, 0.5, 1.0, 0.5],
        'a': [0, 1, 0, 1]
    })
    
    # Exact match
    result = time_sync.align_timestamp(100, inputs_df)
    assert result is not None
    assert result['timestamp_ms'] == 100
    assert result['lstick_x'] == 0.5


def test_align_timestamp_within_tolerance():
    """Test timestamp alignment within tolerance."""
    inputs_df = pd.DataFrame({
        'timestamp_ms': [0, 100, 200],
        'lstick_x': [0.0, 0.5, 1.0]
    })
    
    # Within tolerance (default 50ms)
    result = time_sync.align_timestamp(110, inputs_df, tolerance_ms=50)
    assert result is not None
    assert result['timestamp_ms'] == 100


def test_align_timestamp_outside_tolerance():
    """Test timestamp alignment outside tolerance."""
    inputs_df = pd.DataFrame({
        'timestamp_ms': [0, 100, 200],
        'lstick_x': [0.0, 0.5, 1.0]
    })
    
    # Just outside tolerance (60ms from 100, 40ms from 200)
    # Should return the closer one (200) since it's within tolerance
    result = time_sync.align_timestamp(160, inputs_df, tolerance_ms=50, interpolate=False)
    assert result is not None
    assert result['timestamp_ms'] == 200


def test_interpolate_inputs():
    """Test input interpolation."""
    prev = pd.Series({
        'timestamp_ms': 0,
        'lstick_x': 0.0,
        'lstick_y': 0.0,
        'a': 0
    })
    
    next_input = pd.Series({
        'timestamp_ms': 100,
        'lstick_x': 1.0,
        'lstick_y': 1.0,
        'a': 1
    })
    
    # Interpolate at midpoint (alpha=0.5)
    result = time_sync.interpolate_inputs(prev, next_input, 0, 100, 50)
    
    assert result['timestamp_ms'] == 50
    assert abs(result['lstick_x'] - 0.5) < 0.01  # Should be halfway
    assert abs(result['lstick_y'] - 0.5) < 0.01
    # Button should be from next input when alpha >= 0.5
    assert result['a'] == 1


def test_get_frame_times():
    """Test getting timestamps for all frames."""
    times = time_sync.get_frame_times(3, 30.0)
    
    assert len(times) == 3
    assert abs(times[0] - 0.0) < 0.01
    assert abs(times[1] - 33.33) < 0.01
    assert abs(times[2] - 66.67) < 0.01
