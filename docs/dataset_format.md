# Dataset Format Specification

This document specifies the data format contract for AgentZero training data.

## Overview

AgentZero training data consists of synchronized video recordings and controller input logs. Each "run" is a single gameplay session.

## Directory Structure

```
data/
├── raw/              # Raw, unprocessed recordings
│   └── run_XXXX/
│       ├── meta.json
│       ├── run.mp4
│       └── inputs.csv
├── processed/        # Processed datasets for training
│   └── dataset_YYYY/
│       └── run_XXXX/
│           ├── meta.json
│           ├── frames/
│           │   ├── frame_000000.jpg
│           │   ├── frame_000001.jpg
│           │   └── ...
│           └── frames.csv
└── samples/          # Small sample data for testing
    └── run_0001/
        ├── meta.json
        ├── run.mp4 (optional)
        └── inputs.csv
```

## File Formats

### meta.json

Metadata about the recording session.

**Required fields:**
- `run_id` (string): Unique identifier for this run (e.g., "run_0001")
- `game` (string): Name of the game (e.g., "Splatoon 3")
- `timestamp` (string): ISO 8601 timestamp of when recording started
- `fps` (number): Video frames per second
- `resolution` (array): Video resolution as [width, height]

**Optional fields:**
- `player` (string): Player name or identifier
- `duration_seconds` (number): Total duration in seconds
- `notes` (string): Free-form notes about the run
- Any additional metadata relevant to your use case

**Example:**
```json
{
  "run_id": "run_0001",
  "game": "Splatoon 3",
  "player": "agent_trainer",
  "timestamp": "2026-02-19T12:00:00Z",
  "duration_seconds": 180.0,
  "fps": 30.0,
  "resolution": [1920, 1080],
  "notes": "Turf War on Scorch Gorge - aggressive playstyle"
}
```

### inputs.csv

Controller input logs synchronized with video timestamps.

**Required columns:**
- `timestamp_ms` (number): Timestamp in milliseconds from start of recording

**Stick columns** (float, range -1.0 to 1.0):
- `lstick_x`: Left stick X position (-1.0 = left, 1.0 = right)
- `lstick_y`: Left stick Y position (-1.0 = down, 1.0 = up)
- `rstick_x`: Right stick X position
- `rstick_y`: Right stick Y position

**Button columns** (integer, 0 or 1):
- `a`: A button (0 = not pressed, 1 = pressed)
- `b`: B button
- `x`: X button
- `y`: Y button
- `l`: L button
- `r`: R button
- `zl`: ZL button (left trigger)
- `zr`: ZR button (right trigger)
- `plus`: Plus button
- `minus`: Minus button
- `dpad_up`: D-pad up
- `dpad_down`: D-pad down
- `dpad_left`: D-pad left
- `dpad_right`: D-pad right

**Format requirements:**
- CSV with header row
- Sorted by `timestamp_ms` in ascending order
- Consistent sampling rate (recommended: 30+ Hz)
- No missing values (use 0 for unpressed buttons, 0.0 for centered sticks)

**Example:**
```csv
timestamp_ms,lstick_x,lstick_y,rstick_x,rstick_y,a,b,x,y,l,r,zl,zr,plus,minus,dpad_up,dpad_down,dpad_left,dpad_right
0,0.0,0.0,0.0,0.0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
33,0.1,0.2,0.0,0.0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
66,0.2,0.3,0.0,0.0,1,0,0,0,0,0,0,0,0,0,0,0,0,0
100,0.3,0.4,0.0,0.1,1,0,0,0,0,0,0,0,0,0,0,0,0,0
```

### run.mp4

Video recording of gameplay.

**Requirements:**
- Format: MP4 (H.264 codec recommended)
- Resolution: Consistent across all runs (1920x1080 recommended)
- Frame rate: Consistent across all runs (30 or 60 FPS recommended)
- Duration: Must cover the entire timestamp range in inputs.csv

**Recommendations:**
- Use high quality settings (CRF 18-23)
- Avoid variable frame rate (use constant frame rate)
- Keep file size reasonable for storage/processing

## Processed Dataset Format

After running `build_dataset.py`, data is converted to a processed format optimized for training.

### frames.csv

Links frame images to their corresponding inputs.

**Columns:**
- `frame_idx` (int): Frame number in original video
- `timestamp_ms` (float): Timestamp of this frame
- `frame_path` (string): Relative path to frame image
- All stick and button columns from inputs.csv

### frames/

Directory containing extracted and preprocessed video frames.

**Format:**
- JPEG images named `frame_XXXXXX.jpg`
- Resized to training resolution (e.g., 640x360)
- Preprocessed according to config (normalized, color format)

## Synchronization

The key challenge is ensuring video frames and controller inputs are properly synchronized.

### Timestamp Alignment

- Both video frames and controller inputs are referenced to a common time base (milliseconds from recording start)
- Frame timestamps are calculated as: `timestamp_ms = (frame_number / fps) * 1000`
- Input timestamps must use the same zero point as video recording start

### Tolerance and Interpolation

AgentZero handles small synchronization errors:
- **Tolerance window**: Default ±50ms for matching inputs to frames
- **Interpolation**: Stick values are linearly interpolated between samples
- **Button handling**: Buttons use nearest sample (no interpolation)

### Best Practices

1. **Synchronized start**: Start input logging before video recording
2. **Synchronized stop**: Stop input logging after video recording ends
3. **Common clock**: Use system time for both video and input timestamps
4. **Validation**: Use `inspect_run.py` to verify synchronization
5. **Testing**: Record a test pattern (press buttons in sequence visible in video) to verify sync

## Validation

Use the provided tools to validate your data:

```bash
# Inspect a run
python -m agentzero.tools.inspect_run data/raw/run_0001

# Overlay inputs on video to check sync
python -m agentzero.tools.overlay_inputs data/raw/run_0001 -o check_sync.mp4
```

## Extending the Format

If you need additional data (e.g., game state, additional sensors):

1. Add extra columns to `inputs.csv`
2. Document them in your run's `meta.json` under a custom field
3. Modify the model input processing to use the additional data

The core format (timestamp, sticks, buttons) should remain consistent for compatibility with existing tools.
