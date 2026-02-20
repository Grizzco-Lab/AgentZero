# Data Directory

This directory contains gameplay recordings and controller input logs for training.

## Structure

```
data/
├── README.md          # This file
├── raw/              # Raw recordings (not tracked by git)
│   └── run_XXXX/
│       ├── meta.json
│       ├── run.mp4
│       └── inputs.csv
├── processed/        # Processed datasets (not tracked by git)
│   └── dataset_YYYY/
└── samples/          # Small sample data for testing
    └── run_0001/
        ├── meta.json
        ├── run.mp4 (optional)
        └── inputs.csv
```

## Adding Your Own Data

### 1. Record Gameplay

Use OBS or similar software to record gameplay at a consistent framerate (30 or 60 fps recommended).

- Save as MP4 format
- Use consistent resolution (1920x1080 recommended)
- Name file `run.mp4`

See `../agentzero/capture/README.md` for detailed recording instructions.

### 2. Log Controller Inputs

Record controller inputs synchronized with video recording. Each row should correspond to a timestamp.

Required format (`inputs.csv`):
```csv
timestamp_ms,lstick_x,lstick_y,rstick_x,rstick_y,a,b,x,y,l,r,zl,zr,plus,minus,dpad_up,dpad_down,dpad_left,dpad_right
```

- `timestamp_ms`: Milliseconds from start of recording
- `lstick_x`, `lstick_y`: Left stick position (-1.0 to 1.0)
- `rstick_x`, `rstick_y`: Right stick position (-1.0 to 1.0)
- Button columns: 0 or 1 (not pressed / pressed)

See `../docs/dataset_format.md` for complete specification.

### 3. Create Metadata

Create a `meta.json` file with recording information:

```json
{
  "run_id": "run_0001",
  "game": "Splatoon 3",
  "player": "your_username",
  "timestamp": "2026-02-19T00:00:00Z",
  "duration_seconds": 180.0,
  "fps": 30.0,
  "resolution": [1920, 1080],
  "notes": "Optional notes about this run"
}
```

### 4. Organize Files

Place all three files in a run directory:

```
data/raw/run_XXXX/
├── meta.json
├── run.mp4
└── inputs.csv
```

## Git Ignore

The `raw/` and `processed/` directories are ignored by git to avoid committing large video files.
Only the `samples/` directory with small test data is tracked.

For sharing large datasets, consider using:
- Git LFS (Large File Storage)
- External storage (Google Drive, S3, etc.)
- Dataset hosting platforms
