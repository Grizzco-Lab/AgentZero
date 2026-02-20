# AgentZero 🎮🤖

**Behavior cloning for game controller inputs** - Train AI agents to play video games by learning from your gameplay!

AgentZero is a framework for training neural networks to predict controller inputs from video frames. Record yourself playing, and teach an AI to imitate your playstyle!

## Overview

AgentZero learns to play video games through **behavior cloning** - a form of imitation learning where the model observes gameplay videos and corresponding controller inputs, then learns to predict what buttons to press in any given situation.

**Key Features:**
- 🎥 Synchronized video and controller input recording
- 📊 Robust dataset building pipeline with temporal alignment
- 🧠 CNN and temporal (LSTM/Transformer) policy networks
- 🎯 Comprehensive training and evaluation tools
- 🎨 Visualization utilities for debugging and analysis
- ⚡ PyTorch-based with GPU acceleration

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Grizzco-Lab/AgentZero.git
cd AgentZero

# Set up development environment
./scripts/setup_dev.sh

# Or manually:
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

### Try the Sample Data

```bash
# Create sample data
./scripts/download_sample.sh

# Inspect a sample run
python -m agentzero.tools.inspect_run data/samples/run_0001

# Build a dataset
python -m agentzero.dataset.build_dataset \
    data/samples/run_0001 \
    -o data/processed/sample_dataset

# Train a model (with sample data - won't be very good!)
python -m agentzero.train.train_bc \
    data/processed/sample_dataset \
    -o output/sample_training
```

## Workflow

### 1. Record Gameplay

Record gameplay video and controller inputs:

```bash
# See agentzero/capture/README.md for detailed instructions
# - Record video with OBS (30-60 FPS, 1080p recommended)
# - Log controller inputs with procon-rs or custom logger
# - Create metadata file
```

### 2. Build Dataset

Process recordings into training-ready format:

```bash
python -m agentzero.dataset.build_dataset \
    data/raw/run_0001 data/raw/run_0002 data/raw/run_0003 \
    -o data/processed/my_dataset \
    -c configs/default.yaml
```

### 3. Train Model

Train a behavior cloning model:

```bash
python -m agentzero.train.train_bc \
    data/processed/my_dataset \
    -o output/training_run_1 \
    -c configs/default.yaml
```

### 4. Evaluate

Test the trained model:

```bash
# Compute metrics
python -m agentzero.train.eval_offline \
    data/processed/my_dataset \
    output/training_run_1/checkpoints/best_model.pt \
    -o metrics.json

# Run inference on a video
python -m agentzero.train.infer_offline \
    output/training_run_1/checkpoints/best_model.pt \
    data/raw/run_test/run.mp4 \
    -o predictions.csv
```

### 5. Visualize

Create visualization videos:

```bash
# Overlay true inputs on video
python -m agentzero.tools.overlay_inputs \
    data/raw/run_0001 \
    -o debug_inputs.mp4

# Overlay predicted inputs
python -m agentzero.tools.overlay_predictions \
    data/raw/run_0001/run.mp4 \
    predictions.csv \
    -o debug_predictions.mp4
```

## Project Structure

```
agentzero/
├── README.md                    # This file
├── pyproject.toml               # Project configuration and dependencies
├── configs/
│   └── default.yaml             # Default configuration
├── data/
│   ├── raw/                     # Raw recordings (git-ignored)
│   ├── processed/               # Processed datasets (git-ignored)
│   └── samples/                 # Sample data for testing
├── scripts/
│   ├── setup_dev.sh             # Development setup
│   └── download_sample.sh       # Create sample data
├── agentzero/
│   ├── common/                  # Shared utilities
│   │   ├── paths.py             # Path resolution
│   │   ├── time_sync.py         # Video/input synchronization
│   │   ├── io.py                # File I/O
│   │   └── viz.py               # Visualization
│   ├── capture/                 # Data capture guides
│   ├── dataset/                 # Dataset building
│   │   ├── build_dataset.py     # Main dataset builder
│   │   ├── transforms.py        # Data transformations
│   │   └── dataloader.py        # PyTorch DataLoader
│   ├── models/                  # Neural network models
│   │   ├── cnn_policy.py        # CNN-based policy
│   │   ├── temporal_policy.py   # Temporal (LSTM/Transformer) policy
│   │   └── action_head.py       # Action prediction head
│   ├── train/                   # Training and evaluation
│   │   ├── train_bc.py          # Behavior cloning training
│   │   ├── eval_offline.py      # Offline evaluation
│   │   └── infer_offline.py     # Inference on videos
│   └── tools/                   # Utility tools
│       ├── overlay_inputs.py    # Overlay true inputs
│       ├── overlay_predictions.py # Overlay predictions
│       └── inspect_run.py       # Inspect run statistics
├── tests/                       # Unit tests
└── docs/                        # Documentation
    ├── dataset_format.md        # Data format specification
    └── roadmap.md               # Project roadmap
```

## Configuration

Edit `configs/default.yaml` to customize:
- Video processing (resolution, FPS, normalization)
- Model architecture (CNN layers, hidden dimensions)
- Training hyperparameters (batch size, learning rate, epochs)
- Dataset split ratios
- And more!

## Documentation

- **[Dataset Format](docs/dataset_format.md)** - Complete specification of data formats
- **[Roadmap](docs/roadmap.md)** - Project milestones and future plans
- **[Capture Guide](agentzero/capture/README.md)** - How to record data
- **[ProCon Setup](agentzero/capture/procon/HOWTO.md)** - Switch Pro Controller logging

## Development

### Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Run with coverage
pytest --cov=agentzero tests/
```

### Code Quality

```bash
# Format code
black agentzero/

# Check style
flake8 agentzero/

# Type checking
mypy agentzero/
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- OpenCV
- pandas, numpy, PyYAML, tqdm
- For training: CUDA-capable GPU recommended

## Contributing

Contributions are welcome! This project is in active development. See [roadmap.md](docs/roadmap.md) for ideas.

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Acknowledgments

Built for learning to play Splatoon 3 (and potentially other games)! 🦑

Special thanks to the communities working on game AI, behavior cloning, and controller interfaces.

## Citation

If you use AgentZero in your research or projects:

```bibtex
@software{agentzero2026,
  title = {AgentZero: Behavior Cloning for Game Controller Inputs},
  author = {Grizzco Lab},
  year = {2026},
  url = {https://github.com/Grizzco-Lab/AgentZero}
}
```
