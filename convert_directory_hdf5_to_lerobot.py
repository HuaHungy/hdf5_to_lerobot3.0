
import argparse
import logging
import time
from pathlib import Path
from typing import Dict, Any, List

import h5py
import numpy as np
import torch
import cv2
import shutil
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Configure logging
logging.basicConfig(level=logging.INFO)

def convert_directory_hdf5_to_lerobot(
    input_dir: Path,
    repo_id: str,
    robot_type: str,
    fps: int,
    features: Dict[str, Any],
    obs_mapping: Dict[str, str],
    action_key: str = "action",
    push_to_hub: bool = False,
    task: str = "dummy task",
    root: Path = None,
):
    """
    Converts a directory of HDF5 episode files to LeRobot dataset format.
    """
    
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
    if root is not None and root.exists():
        logging.warning(f"Output directory {root} already exists. Deleting it to avoid conflicts.")
        shutil.rmtree(root)

    # Find all episode files
    episode_files = sorted(input_dir.glob("episode_*.hdf5"), key=lambda p: int(p.stem.split('_')[-1]))
    num_episodes = len(episode_files)
    
    if num_episodes == 0:
        raise ValueError(f"No episode_*.hdf5 files found in {input_dir}")
        
    logging.info(f"Found {num_episodes} episodes in {input_dir}.")

    # Create LeRobot dataset instance
    lerobot_dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type=robot_type,
        fps=fps,
        features=features,
        root=root,
    )

    total_start_time = time.time()
    
    # Pre-calculate which keys are images
    image_keys = [k for k in features.keys() if features[k]["dtype"] == "video"]

    def process_image(data):
        """Helper to decode a single image byte array."""
        if isinstance(data, np.ndarray) and data.ndim == 1:
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        elif isinstance(data, bytes):
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        else:
            return data
            
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    for episode_index, hdf5_path in enumerate(tqdm(episode_files, desc="Converting Episodes")):
        episode_start_time = time.time()
        with h5py.File(hdf5_path, "r") as f:
            # Read action
            if action_key not in f:
                 logging.warning(f"Action key '{action_key}' not found in {hdf5_path}. Skipping.")
                 continue
            
            actions = f[action_key][:]
            num_frames = actions.shape[0]
            
            # Prepare episode buffer for non-image data and compressed image data
            episode_data = {
                "action": actions,
            }
            
            # Read all data into memory
            for hdf5_key, lerobot_key in obs_mapping.items():
                if hdf5_key in f:
                    episode_data[lerobot_key] = f[hdf5_key][:]
                else:
                    logging.warning(f"Key {hdf5_key} not found in {hdf5_path}")
            
            # Decode images in parallel for this episode
            # Prepare list of tasks
            decoded_images = {}
            with ThreadPoolExecutor() as executor:
                for lerobot_key in image_keys:
                    if lerobot_key in episode_data:
                        raw_data = episode_data[lerobot_key]
                        # Map process_image over the list/array of image bytes
                        decoded_images[lerobot_key] = list(executor.map(process_image, raw_data))

            # Add frames
            for i in range(num_frames):
                frame = {
                    "action": episode_data["action"][i],
                    "task": task,
                }
                
                for hdf5_key, lerobot_key in obs_mapping.items():
                    if lerobot_key in episode_data:
                        if lerobot_key in image_keys:
                            img = decoded_images[lerobot_key][i]
                            if img is None:
                                logging.warning(f"Failed to decode image for {lerobot_key} at frame {i}")
                                continue
                            frame[lerobot_key] = img
                        else:
                            frame[lerobot_key] = episode_data[lerobot_key][i]
                
                lerobot_dataset.add_frame(frame)

            # Save episode
            lerobot_dataset.save_episode()
            
            episode_duration = time.time() - episode_start_time
            tqdm.write(f"Processed {hdf5_path.name} in {episode_duration:.2f}s")

    total_duration = time.time() - total_start_time
    lerobot_dataset.finalize()
    logging.info(f"Dataset conversion completed. Total time: {total_duration:.2f}s")

    if push_to_hub:
        logging.info("Pushing dataset to Hugging Face Hub...")
        lerobot_dataset.push_to_hub(tags=["converted", "hdf5"], private=False)
        logging.info("Push completed.")

def main():
    parser = argparse.ArgumentParser(description="Convert directory of HDF5 episodes to LeRobot format.")
    parser.add_argument("--input_dir", type=Path, required=True, help="Path to input directory containing episode_*.hdf5 files.")
    parser.add_argument("--repo_id", type=str, required=True, help="Hugging Face repo ID.")
    parser.add_argument("--robot_type", type=str, default="generic_robot", help="Robot type.")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second.")
    parser.add_argument("--task", type=str, default="dummy task", help="Task description.")
    parser.add_argument("--root", type=Path, default=None, help="Root directory for dataset.")
    parser.add_argument("--push_to_hub", action="store_true", help="Push to Hub.")
    
    args = parser.parse_args()
    
    # Define features based on inspection
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (128,), 
            "names": {"axes": [f"joint_{i}" for i in range(128)]},
        },
        "observation.images.cam_high": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.cam_left_wrist": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.cam_right_wrist": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        },
        "action": {
            "dtype": "float32",
            "shape": (128,), 
            "names": {"axes": [f"joint_{i}" for i in range(128)]},
        },
    }
    
    obs_mapping = {
        "observations/qpos": "observation.state",
        "observations/images/cam_high": "observation.images.cam_high",
        "observations/images/cam_left_wrist": "observation.images.cam_left_wrist",
        "observations/images/cam_right_wrist": "observation.images.cam_right_wrist",
    }
    
    convert_directory_hdf5_to_lerobot(
        input_dir=args.input_dir,
        repo_id=args.repo_id,
        robot_type=args.robot_type,
        fps=args.fps,
        features=features,
        obs_mapping=obs_mapping,
        push_to_hub=args.push_to_hub,
        task=args.task,
        root=args.root,
    )

if __name__ == "__main__":
    main()
