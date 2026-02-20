"""Tests for I/O utilities"""

import pytest
import tempfile
from pathlib import Path
import pandas as pd
import json

from agentzero.common import io


def test_load_save_json():
    """Test JSON loading and saving."""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_data = {"key": "value", "number": 42, "list": [1, 2, 3]}
        file_path = Path(tmpdir) / "test.json"
        
        # Save
        io.save_json(test_data, file_path)
        assert file_path.exists()
        
        # Load
        loaded_data = io.load_json(file_path)
        assert loaded_data == test_data


def test_load_save_inputs_csv():
    """Test CSV loading and saving for inputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test data
        test_df = pd.DataFrame({
            'timestamp_ms': [0, 100, 200],
            'lstick_x': [0.0, 0.5, 1.0],
            'lstick_y': [0.0, -0.5, 0.0],
            'a': [0, 1, 0]
        })
        
        file_path = Path(tmpdir) / "inputs.csv"
        
        # Save
        io.save_inputs_csv(test_df, file_path)
        assert file_path.exists()
        
        # Load
        loaded_df = io.load_inputs_csv(file_path)
        assert len(loaded_df) == 3
        assert 'timestamp_ms' in loaded_df.columns
        assert list(loaded_df['timestamp_ms']) == [0, 100, 200]


def test_validate_run_directory():
    """Test run directory validation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run_0001"
        run_dir.mkdir()
        
        # Empty directory - should be invalid
        result = io.validate_run_directory(run_dir)
        assert result['has_metadata'] is False
        assert result['has_inputs'] is False
        assert result['is_valid'] is False
        
        # Add metadata
        meta = {"run_id": "run_0001", "game": "Test"}
        io.save_json(meta, run_dir / "meta.json")
        result = io.validate_run_directory(run_dir)
        assert result['has_metadata'] is True
        assert result['is_valid'] is False  # Still need inputs
        
        # Add inputs
        inputs = pd.DataFrame({'timestamp_ms': [0, 100]})
        io.save_inputs_csv(inputs, run_dir / "inputs.csv")
        result = io.validate_run_directory(run_dir)
        assert result['has_metadata'] is True
        assert result['has_inputs'] is True
        assert result['is_valid'] is True


def test_load_run_metadata():
    """Test loading run metadata."""
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run_0001"
        run_dir.mkdir()
        
        meta = {
            "run_id": "run_0001",
            "game": "Splatoon 3",
            "fps": 30.0
        }
        io.save_json(meta, run_dir / "meta.json")
        
        loaded_meta = io.load_run_metadata(run_dir)
        assert loaded_meta == meta


def test_load_run_inputs():
    """Test loading run inputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run_0001"
        run_dir.mkdir()
        
        inputs = pd.DataFrame({
            'timestamp_ms': [0, 100, 200],
            'lstick_x': [0.0, 0.5, 1.0]
        })
        io.save_inputs_csv(inputs, run_dir / "inputs.csv")
        
        loaded_inputs = io.load_run_inputs(run_dir)
        assert len(loaded_inputs) == 3
        assert list(loaded_inputs['timestamp_ms']) == [0, 100, 200]
