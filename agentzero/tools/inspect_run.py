"""Tool to inspect and display statistics for a run"""

import argparse
from pathlib import Path
import pandas as pd

from agentzero.common import io


def inspect_run(run_dir: Path):
    """Inspect a run directory and display statistics.
    
    Args:
        run_dir: Path to run directory
    """
    print(f"\n=== Inspecting Run: {run_dir.name} ===\n")
    
    # Validate directory
    validation = io.validate_run_directory(run_dir)
    
    print("Files present:")
    print(f"  ✓ meta.json" if validation['has_metadata'] else "  ✗ meta.json (missing)")
    print(f"  ✓ inputs.csv" if validation['has_inputs'] else "  ✗ inputs.csv (missing)")
    print(f"  ✓ run.mp4" if validation['has_video'] else "  - run.mp4 (optional, not found)")
    
    if not validation['is_valid']:
        print("\n⚠ Run directory is invalid (missing required files)")
        return
    
    # Load metadata
    metadata = io.load_run_metadata(run_dir)
    print("\nMetadata:")
    for key, value in metadata.items():
        print(f"  {key}: {value}")
    
    # Load inputs
    inputs_df = io.load_run_inputs(run_dir)
    
    print(f"\nInput Statistics:")
    print(f"  Total samples: {len(inputs_df)}")
    
    if 'timestamp_ms' in inputs_df.columns:
        duration_ms = inputs_df['timestamp_ms'].max() - inputs_df['timestamp_ms'].min()
        print(f"  Duration: {duration_ms/1000.0:.2f} seconds")
        
        # Calculate approximate sampling rate
        if len(inputs_df) > 1:
            time_diffs = inputs_df['timestamp_ms'].diff().dropna()
            avg_interval = time_diffs.mean()
            sampling_rate = 1000.0 / avg_interval if avg_interval > 0 else 0
            print(f"  Average sampling rate: {sampling_rate:.1f} Hz")
    
    # Stick statistics
    stick_columns = ['lstick_x', 'lstick_y', 'rstick_x', 'rstick_y']
    available_sticks = [col for col in stick_columns if col in inputs_df.columns]
    
    if available_sticks:
        print(f"\nStick Statistics:")
        for col in available_sticks:
            data = inputs_df[col]
            print(f"  {col}:")
            print(f"    Range: [{data.min():.3f}, {data.max():.3f}]")
            print(f"    Mean: {data.mean():.3f}")
            print(f"    Std: {data.std():.3f}")
    
    # Button statistics
    button_columns = [
        'a', 'b', 'x', 'y', 'l', 'r', 'zl', 'zr',
        'plus', 'minus', 'dpad_up', 'dpad_down', 'dpad_left', 'dpad_right'
    ]
    available_buttons = [col for col in button_columns if col in inputs_df.columns]
    
    if available_buttons:
        print(f"\nButton Press Statistics:")
        for col in available_buttons:
            press_count = inputs_df[col].sum()
            press_rate = press_count / len(inputs_df) * 100
            print(f"  {col}: {int(press_count)} presses ({press_rate:.1f}%)")
    
    # Show first few samples
    print(f"\nFirst 5 samples:")
    print(inputs_df.head().to_string())
    
    print(f"\n✓ Inspection complete")


def main():
    """CLI for inspecting runs."""
    parser = argparse.ArgumentParser(
        description="Inspect AgentZero run directory"
    )
    parser.add_argument('run_dir', type=Path, help="Path to run directory")
    
    args = parser.parse_args()
    
    inspect_run(args.run_dir)


if __name__ == '__main__':
    main()
