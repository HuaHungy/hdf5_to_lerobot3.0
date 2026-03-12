# HDF5 to LeRobot Dataset Converter

This repository provides tools to convert standard robotic HDF5 datasets into the [LeRobot 3.0 Dataset Format](https://github.com/huggingface/lerobot). This allows you to leverage LeRobot's tools for training, visualization, and evaluation with your existing data.

## Features

- **Batch Conversion**: Converts a directory of HDF5 files (e.g., `episode_0.hdf5`, `episode_1.hdf5`) into LeRobot's standardized format.
- **Performance Optimized**: Uses multi-threading to decode compressed images in parallel, significantly speeding up the conversion process.
- **Progress Tracking**: Includes a progress bar and per-episode timing statistics.
- **Video Encoding**: Automatically encodes image observations into AV1 MP4 videos.
- **Standardized Output**: Generates `meta/` (metadata), `data/` (parquet files), and `videos/` directories compliant with LeRobot v3.0.

## Prerequisites

- Python 3.10+
- `h5py`
- `lerobot` (installed from source)
- `opencv-python`
- `tqdm`

## Installation

1.  **Clone the LeRobot repository and install it**:
    ```bash
    git clone https://github.com/huggingface/lerobot.git
    cd lerobot
    pip install -e .
    ```

2.  **Install dependencies**:
    ```bash
    pip install h5py opencv-python tqdm
    ```

## Usage

The primary script is `convert_directory_hdf5_to_lerobot.py`. It takes a directory of HDF5 files as input.

### Basic Command

```bash
python convert_directory_hdf5_to_lerobot.py \
  --input_dir /path/to/your/hdf5_folder \
  --root /path/to/output_dataset \
  --repo_id "your_username/dataset_name"
```

### Full Command with All Options

```bash
python convert_directory_hdf5_to_lerobot.py \
  --input_dir build_blocks_1 \
  --root lerobot_build_blocks_dataset \
  --repo_id "huahungy/build_blocks_test" \
  --robot_type "generic_robot" \
  --fps 30 \
  --task "Pick up the red block" \
  --push_to_hub
```

### Arguments Explanation

| Argument | Type | Required | Default | Description |
|----------|------|----------|---------|-------------|
| `--input_dir` | Path | **Yes** | - | Path to the directory containing your `.hdf5` files (expected filenames: `episode_*.hdf5`). |
| `--repo_id` | String | **Yes** | - | The Hugging Face repository ID (e.g., `user/dataset_name`). This is required for generating the dataset metadata, even if you don't upload it. |
| `--root` | Path | No | `None` | The local directory where the converted dataset will be saved. If not provided, it defaults to `~/.cache/huggingface/lerobot/...`. |
| `--robot_type` | String | No | `generic_robot` | The name of the robot used in the dataset (e.g., `panda`, `ur5`). |
| `--fps` | Int | No | `30` | The recording frame rate of your dataset. |
| `--task` | String | No | `dummy task` | A natural language description of the task being performed. |
| `--push_to_hub` | Flag | No | `False` | If present, the script will automatically upload the converted dataset to the Hugging Face Hub after conversion. |

## Customization

The script `convert_directory_hdf5_to_lerobot.py` contains a `features` dictionary and an `obs_mapping` dictionary in the `main` function. **You must verify and modify these to match your specific HDF5 structure.**

Current default configuration (for `build_blocks` dataset):
- **State/Action Dimension**: 128
- **Cameras**: `cam_high`, `cam_left_wrist`, `cam_right_wrist`
- **Image Resolution**: 640x480

To adapt to a new dataset, edit the `features` definition in the script to match your data's keys and shapes.
