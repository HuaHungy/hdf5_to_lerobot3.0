# HDF5 转 LeRobot 数据集转换器

本仓库提供工具将标准的机器人 HDF5 数据集转换为 [LeRobot 3.0 数据集格式](https://github.com/huggingface/lerobot)。这使您能够利用 LeRobot 的工具对现有数据进行训练、可视化和评估。

## 特性

- **批量转换**：将包含 HDF5 文件的目录（例如 `episode_0.hdf5`, `episode_1.hdf5`）转换为 LeRobot 的标准化格式。
- **性能优化**：使用多线程并行解码压缩图像，显著加快转换过程。
- **进度追踪**：包含进度条和每个 episode 的耗时统计。
- **视频编码**：自动将图像观测数据编码为 AV1 MP4 视频。
- **标准化输出**：生成符合 LeRobot v3.0 标准的 `meta/`（元数据）、`data/`（Parquet 文件）和 `videos/` 目录。

##先决条件

- Python 3.10+
- `h5py`
- `lerobot` (从源码安装)
- `opencv-python`
- `tqdm`

## 安装

1.  **克隆 LeRobot 仓库并安装**:
    ```bash
    git clone https://github.com/huggingface/lerobot.git
    cd lerobot
    pip install -e .
    ```

2.  **安装依赖**:
    ```bash
    pip install h5py opencv-python tqdm
    ```

## 使用方法

主要脚本是 `convert_directory_hdf5_to_lerobot.py`。它接受一个包含 HDF5 文件的目录作为输入。

### 基本命令

```bash
python convert_directory_hdf5_to_lerobot.py \
  --input_dir /path/to/your/hdf5_folder \
  --root /path/to/output_dataset \
  --repo_id "your_username/dataset_name"
```

### 包含所有选项的完整命令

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

### 参数说明

| 参数 | 类型 | 必填 | 默认值 | 描述 |
|----------|------|----------|---------|-------------|
| `--input_dir` | 路径 | **是** | - | 包含 `.hdf5` 文件的目录路径（预期文件名：`episode_*.hdf5`）。 |
| `--repo_id` | 字符串 | **是** | - | Hugging Face 仓库 ID（例如 `user/dataset_name`）。即使不上传，生成数据集元数据也需要此参数。 |
| `--root` | 路径 | 否 | `None` | 转换后的数据集保存的本地目录。如果不提供，默认为 `~/.cache/huggingface/lerobot/...`。 |
| `--robot_type` | 字符串 | 否 | `generic_robot` | 数据集中使用的机器人名称（例如 `panda`, `ur5`）。 |
| `--fps` | 整数 | 否 | `30` | 数据集的录制帧率。 |
| `--task` | 字符串 | 否 | `dummy task` | 正在执行的任务的自然语言描述。 |
| `--push_to_hub` | 标志 | 否 | `False` | 如果存在，脚本将在转换后自动将转换后的数据集上传到 Hugging Face Hub。 |

## 自定义配置

脚本 `convert_directory_hdf5_to_lerobot.py` 在 `main` 函数中包含 `features` 字典和 `obs_mapping` 字典。**您必须验证并修改这些配置以匹配您的特定 HDF5 结构。**

当前的默认配置（针对 `build_blocks` 数据集）：
- **状态/动作维度**: 128
- **摄像头**: `cam_high`, `cam_left_wrist`, `cam_right_wrist`
- **图像分辨率**: 640x480

要适配新的数据集，请编辑脚本中的 `features` 定义以匹配您数据的键和形状。
