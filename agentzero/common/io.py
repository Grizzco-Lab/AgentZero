"""I/O utilities for loading and saving CSV and JSON files"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd


def load_json(path: Union[str, Path]) -> Dict[str, Any]:
    """Load JSON file.
    
    Args:
        path: Path to JSON file
        
    Returns:
        Dictionary with JSON contents
        
    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If file is not valid JSON
    """
    path = Path(path)
    with open(path, 'r') as f:
        return json.load(f)


def save_json(data: Dict[str, Any], path: Union[str, Path], indent: int = 2) -> None:
    """Save dictionary to JSON file.
    
    Args:
        data: Dictionary to save
        path: Path to output JSON file
        indent: Indentation level for pretty printing
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w') as f:
        json.dump(data, f, indent=indent)


def load_inputs_csv(path: Union[str, Path]) -> pd.DataFrame:
    """Load controller inputs from CSV file.
    
    Expected columns:
    - timestamp_ms: Timestamp in milliseconds
    - lstick_x, lstick_y: Left stick position (-1.0 to 1.0)
    - rstick_x, rstick_y: Right stick position (-1.0 to 1.0)
    - Button columns (a, b, x, y, l, r, zl, zr, plus, minus, dpad_*)
    
    Args:
        path: Path to CSV file
        
    Returns:
        DataFrame with input data
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If required columns are missing
    """
    path = Path(path)
    df = pd.read_csv(path)
    
    # Validate required columns
    required_columns = ['timestamp_ms']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    # Sort by timestamp
    df = df.sort_values('timestamp_ms').reset_index(drop=True)
    
    return df


def save_inputs_csv(df: pd.DataFrame, path: Union[str, Path]) -> None:
    """Save controller inputs to CSV file.
    
    Args:
        df: DataFrame with input data
        path: Path to output CSV file
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Sort by timestamp before saving
    if 'timestamp_ms' in df.columns:
        df = df.sort_values('timestamp_ms')
    
    df.to_csv(path, index=False)


def load_run_metadata(run_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load metadata for a run.
    
    Args:
        run_dir: Path to run directory
        
    Returns:
        Dictionary with metadata
        
    Raises:
        FileNotFoundError: If meta.json doesn't exist
    """
    run_dir = Path(run_dir)
    meta_path = run_dir / "meta.json"
    return load_json(meta_path)


def load_run_inputs(run_dir: Union[str, Path]) -> pd.DataFrame:
    """Load input data for a run.
    
    Args:
        run_dir: Path to run directory
        
    Returns:
        DataFrame with input data
        
    Raises:
        FileNotFoundError: If inputs.csv doesn't exist
    """
    run_dir = Path(run_dir)
    inputs_path = run_dir / "inputs.csv"
    return load_inputs_csv(inputs_path)


def get_run_video_path(run_dir: Union[str, Path]) -> Optional[Path]:
    """Get path to video file for a run.
    
    Args:
        run_dir: Path to run directory
        
    Returns:
        Path to video file if it exists, None otherwise
    """
    run_dir = Path(run_dir)
    video_path = run_dir / "run.mp4"
    return video_path if video_path.exists() else None


def validate_run_directory(run_dir: Union[str, Path]) -> Dict[str, bool]:
    """Validate that a run directory has required files.
    
    Args:
        run_dir: Path to run directory
        
    Returns:
        Dictionary with validation results:
        - has_metadata: True if meta.json exists
        - has_inputs: True if inputs.csv exists
        - has_video: True if run.mp4 exists
        - is_valid: True if all required files exist
    """
    run_dir = Path(run_dir)
    
    has_metadata = (run_dir / "meta.json").exists()
    has_inputs = (run_dir / "inputs.csv").exists()
    has_video = (run_dir / "run.mp4").exists()
    
    return {
        "has_metadata": has_metadata,
        "has_inputs": has_inputs,
        "has_video": has_video,
        "is_valid": has_metadata and has_inputs  # Video is optional
    }
