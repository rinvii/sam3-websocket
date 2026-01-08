# SAM3 WebSocket

**SAM3** (Segment Anything Model 3) for real-time object detection and tracking via WebSockets.

## Installation

```bash
uv sync
```

## Usage

```bash
uv run main.py
```

### WebSocket Endpoints

1. **`/vision`**:

   - **Input**: Send raw binary JPEG frames.
   - **Output**: Returns JSON detections with `bbox`, `centerX`, `centerY`, and a persistent `id`.

2. **`/config`**:
   - **Input**: Send a JSON string to update prompts live:
     `{"prompts": [["label", "text prompt", 0.4]]}`

## Configuration

Default detection prompts are managed in `prompts.json`:

- **Label**: The name returned in the JSON result.
- **Prompt**: The natural language description for SAM3.
- **Threshold**: Confidence score (0.0 to 1.0).

## Requirements

- **Python**: 3.12+
- **Hardware**: NVIDIA GPU with CUDA support.
