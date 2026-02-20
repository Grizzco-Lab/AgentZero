"""Path resolution utilities for AgentZero data directories"""

import os
from pathlib import Path
from typing import Optional


def get_project_root() -> Path:
    """Get the project root directory.
    
    Returns:
        Path to the project root directory
    """
    # Assumes this file is in agentzero/common/
    return Path(__file__).parent.parent.parent


def get_data_root(base_path: Optional[str] = None) -> Path:
    """Get the data root directory.
    
    Args:
        base_path: Optional custom base path, defaults to project_root/data
        
    Returns:
        Path to the data root directory
    """
    if base_path:
        return Path(base_path)
    return get_project_root() / "data"


def get_raw_data_dir(base_path: Optional[str] = None) -> Path:
    """Get the raw data directory.
    
    Args:
        base_path: Optional custom base path
        
    Returns:
        Path to the raw data directory
    """
    return get_data_root(base_path) / "raw"


def get_processed_data_dir(base_path: Optional[str] = None) -> Path:
    """Get the processed data directory.
    
    Args:
        base_path: Optional custom base path
        
    Returns:
        Path to the processed data directory
    """
    return get_data_root(base_path) / "processed"


def get_samples_dir(base_path: Optional[str] = None) -> Path:
    """Get the samples directory.
    
    Args:
        base_path: Optional custom base path
        
    Returns:
        Path to the samples directory
    """
    return get_data_root(base_path) / "samples"


def get_run_dir(run_id: str, data_type: str = "raw", base_path: Optional[str] = None) -> Path:
    """Get the directory for a specific run.
    
    Args:
        run_id: Run identifier (e.g., 'run_0001')
        data_type: Type of data directory ('raw', 'processed', 'samples')
        base_path: Optional custom base path
        
    Returns:
        Path to the run directory
    """
    data_root = get_data_root(base_path)
    return data_root / data_type / run_id


def get_config_dir() -> Path:
    """Get the configs directory.
    
    Returns:
        Path to the configs directory
    """
    return get_project_root() / "configs"


def get_log_dir() -> Path:
    """Get the logs directory.
    
    Returns:
        Path to the logs directory
    """
    return get_project_root() / "logs"


def get_checkpoint_dir() -> Path:
    """Get the checkpoints directory.
    
    Returns:
        Path to the checkpoints directory
    """
    return get_project_root() / "checkpoints"


def ensure_dir(path: Path) -> Path:
    """Ensure a directory exists, creating it if necessary.
    
    Args:
        path: Path to the directory
        
    Returns:
        The path (for chaining)
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_runs(data_type: str = "raw", base_path: Optional[str] = None) -> list[str]:
    """List all available runs in a data directory.
    
    Args:
        data_type: Type of data directory ('raw', 'processed', 'samples')
        base_path: Optional custom base path
        
    Returns:
        List of run IDs
    """
    data_dir = get_data_root(base_path) / data_type
    if not data_dir.exists():
        return []
    
    runs = []
    for item in data_dir.iterdir():
        if item.is_dir() and item.name.startswith("run_"):
            runs.append(item.name)
    
    return sorted(runs)
