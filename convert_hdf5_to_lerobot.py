
import argparse
import logging
import time
from pathlib import Path
from typing import Dict, Any, List

import h5py
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Configure logging
logging.basicConfig(level=logging.INFO)

def convert_hdf5_to_lerobot(
    hdf5_path: Path,
    repo_id: str,
    robot_type: str,
    fps: int,
    features: Dict[str, Any],
    obs_mapping: Dict[str, str],
    action_key: str = "actions",
    push_to_hub: bool = False,
    task: str = "dummy task",
    root: Path = None,
):
    """
    Converts an HDF5 dataset to LeRobot dataset format.
    
    Args:
        hdf5_path: Path to the input HDF5 file.
        repo_id: Hugging Face repository ID.
        robot_type: Name of the robot (e.g., "Franka").
        fps: Frames per second.
        features: Dictionary defining the LeRobot dataset features.
        obs_mapping: Dictionary mapping HDF5 observation keys to LeRobot observation keys.
        action_key: Key for actions in HDF5.
        push_to_hub: Whether to push the dataset to Hugging Face Hub.
        task: Task description string.
        root: Root directory for dataset storage.
    """
    
    if not hdf5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")

    # Create LeRobot dataset instance
    lerobot_dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type=robot_type,
        fps=fps,
        features=features,
        root=root,
    )

    start_time = time.time()
    
    with h5py.File(hdf5_path, "r") as f:
        # Assume data is stored under "data" group or root
        # This part needs to be adapted based on the specific HDF5 structure
        # Here we assume a structure like: data/demo_0, data/demo_1, ...
        data_group = f["data"] if "data" in f else f
        
        # Sort demo keys to ensure consistent order (e.g., demo_0, demo_1, ...)
        # We try to sort numerically if keys end with numbers
        try:
            demo_keys = sorted(data_group.keys(), key=lambda k: int(k.split('_')[-1]) if '_' in k and k.split('_')[-1].isdigit() else k)
        except Exception:
            demo_keys = sorted(data_group.keys())
            
        num_episodes = len(demo_keys)
        logging.info(f"Found {num_episodes} episodes in HDF5 file.")

        for episode_index, demo_key in enumerate(demo_keys):
            demo_group = data_group[demo_key]
            
            # Determine episode length from actions
            if action_key not in demo_group:
                 logging.warning(f"Action key '{action_key}' not found in episode {demo_key}. Skipping.")
                 continue
                 
            actions = demo_group[action_key][:]
            num_frames = actions.shape[0]
            
            # Retrieve observations
            # Sometimes observations are in a subgroup "obs" or "observations"
            obs_group = demo_group
            if "obs" in demo_group:
                obs_group = demo_group["obs"]
            elif "observations" in demo_group:
                obs_group = demo_group["observations"]
            
            # Prepare data buffers for the whole episode to minimize reads
            episode_data = {
                "action": actions,
            }
            
            # Map observations
            for hdf5_obs_key, lerobot_obs_key in obs_mapping.items():
                if hdf5_obs_key in obs_group:
                    episode_data[lerobot_obs_key] = obs_group[hdf5_obs_key][:]
                else:
                    logging.warning(f"Observation key {hdf5_obs_key} not found in episode {demo_key}")
            
            # Add frames to dataset
            for i in range(num_frames):
                frame = {
                    "action": episode_data["action"][i],
                    "task": task,
                }
                
                for lerobot_obs_key in obs_mapping.values():
                    if lerobot_obs_key in episode_data:
                        frame[lerobot_obs_key] = episode_data[lerobot_obs_key][i]
                
                lerobot_dataset.add_frame(frame)

            # Save episode
            lerobot_dataset.save_episode()
            
            if (episode_index + 1) % 10 == 0:
                elapsed_time = time.time() - start_time
                # Simple elapsed time formatting
                logging.info(f"Processed {episode_index + 1}/{num_episodes} episodes (Elapsed: {elapsed_time:.2f}s)")

    lerobot_dataset.finalize()
    logging.info("Dataset conversion completed.")

    if push_to_hub:
        logging.info("Pushing dataset to Hugging Face Hub...")
        lerobot_dataset.push_to_hub(tags=["converted", "hdf5"], private=False)
        logging.info("Push completed.")

def main():
    parser = argparse.ArgumentParser(description="Convert HDF5 dataset to LeRobot format.")
    parser.add_argument("--hdf5_path", type=Path, required=True, help="Path to input HDF5 file.")
    parser.add_argument("--repo_id", type=str, required=True, help="Hugging Face repo ID (e.g., user/dataset).")
    parser.add_argument("--robot_type", type=str, default="generic_robot", help="Robot type.")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second.")
    parser.add_argument("--task", type=str, default="dummy task", help="Task description.")
    parser.add_argument("--root", type=Path, default=None, help="Root directory for dataset.")
    parser.add_argument("--push_to_hub", action="store_true", help="Push to Hub.")
    
    args = parser.parse_args()
    
    # Define features and mapping (This should be customized based on the HDF5 structure)
    # Example for a simple robot with joint state and image
    # You might want to make this configurable via a YAML file or command line args
    
    # Placeholder features - USER NEEDS TO ADJUST THIS
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (6,), # Adjust based on your data
            "names": {"axes": ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]},
        },
        "observation.images.agentview": {
            "dtype": "video",
            "shape": (256, 256, 3), # H, W, C
             "names": ["height", "width", "channels"],
        },
        "action": {
            "dtype": "float32",
            "shape": (6,), # Adjust based on your data
            "names": {"axes": ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]},
        },
    }
    
    obs_mapping = {
        "joint_positions": "observation.state",
        "agentview_rgb": "observation.images.agentview",
    }
    
    convert_hdf5_to_lerobot(
        hdf5_path=args.hdf5_path,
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
