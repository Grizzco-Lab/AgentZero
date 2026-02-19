#!/bin/bash
# Download a tiny sample run for testing

set -e

SAMPLE_DIR="data/samples/run_0001"

echo "Downloading sample data..."

# Create directory structure
mkdir -p "$SAMPLE_DIR"

echo "Creating sample files in $SAMPLE_DIR..."

# Create sample meta.json
cat > "$SAMPLE_DIR/meta.json" << 'EOF'
{
  "run_id": "run_0001",
  "game": "Splatoon 3",
  "player": "demo",
  "timestamp": "2026-02-19T00:00:00Z",
  "duration_seconds": 10.0,
  "fps": 30.0,
  "resolution": [1920, 1080],
  "notes": "Sample demonstration run"
}
EOF

# Create sample inputs.csv header
cat > "$SAMPLE_DIR/inputs.csv" << 'EOF'
timestamp_ms,lstick_x,lstick_y,rstick_x,rstick_y,a,b,x,y,l,r,zl,zr,plus,minus,dpad_up,dpad_down,dpad_left,dpad_right
0,0.0,0.0,0.0,0.0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
33,0.1,0.2,0.0,0.0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
66,0.2,0.3,0.0,0.0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
100,0.3,0.4,0.0,0.0,1,0,0,0,0,0,0,0,0,0,0,0,0,0
EOF

echo ""
echo "✓ Sample data created in $SAMPLE_DIR"
echo ""
echo "Note: For real data, you'll need to:"
echo "  1. Record gameplay video with OBS (see capture/README.md)"
echo "  2. Log controller inputs (see capture/procon/HOWTO.md)"
echo "  3. Place them in data/raw/ directory"
