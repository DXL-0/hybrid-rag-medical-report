"""Common utilities for Hybrid-RAG Medical Report Generation."""

import functools
import os
import random
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import yaml
from omegaconf import DictConfig, OmegaConf


@contextmanager
def temporary_env_vars(**env_vars):
    """
    Context manager to temporarily set environment variables.
    
    Usage:
        with temporary_env_vars(TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1"):
            # Code that runs with modified env vars
            pass
        # Original env vars are restored here
    
    Args:
        **env_vars: Environment variable key-value pairs to set temporarily
    """
    # Store original values
    original_values = {}
    for key in env_vars:
        original_values[key] = os.environ.get(key)
    
    # Set new values
    for key, value in env_vars.items():
        os.environ[key] = value
    
    try:
        yield
    finally:
        # Restore original values
        for key, original_value in original_values.items():
            if original_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = original_value


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: Union[str, Path]) -> DictConfig:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return OmegaConf.create(config)


def save_config(config: DictConfig, save_path: Union[str, Path]):
    """
    Save configuration to YAML file.

    Args:
        config: Configuration dictionary
        save_path: Path to save configuration
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w") as f:
        yaml.dump(OmegaConf.to_container(config), f, default_flow_style=False)


def get_device(device_id: int = 0) -> torch.device:
    """
    Get torch device.

    Args:
        device_id: GPU device ID

    Returns:
        torch device
    """
    if torch.cuda.is_available():
        return torch.device(f"cuda:{device_id}")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """
    Count model parameters.

    Args:
        model: PyTorch model
        trainable_only: Whether to count only trainable parameters

    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def timer(func):
    """
    Decorator to measure function execution time.

    Usage:
        @timer
        def my_function():
            pass
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        import logging
        logging.getLogger(func.__module__).info(
            f"{func.__name__} took {end_time - start_time:.2f} seconds"
        )
        return result
    return wrapper


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self) -> str:
        return f"{self.name}: {self.avg:.4f}"


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve."""

    def __init__(
        self,
        patience: int = 7,
        min_delta: float = 0.0,
        mode: str = "min",
    ):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as an improvement
            mode: 'min' or 'max' for loss or metric
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if not.

    Args:
        path: Directory path

    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_list(
    directory: Union[str, Path],
    extension: str = "*",
    recursive: bool = True,
) -> List[Path]:
    """
    Get list of files in directory.

    Args:
        directory: Directory path
        extension: File extension pattern (e.g., "*.jpg")
        recursive: Whether to search recursively

    Returns:
        List of file paths
    """
    directory = Path(directory)
    if recursive:
        return sorted(directory.rglob(extension))
    return sorted(directory.glob(extension))


def get_git_hash() -> str:
    """
    Get current git commit hash for experiment tracking.

    Returns:
        Git commit hash or 'unknown' if not in a git repo
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=os.getcwd(),
        )
        if result.returncode == 0:
            return result.stdout.strip()[:8]
    except (subprocess.SubprocessError, FileNotFoundError):
        pass
    return "unknown"


def get_environment_info() -> Dict[str, Any]:
    """
    Get environment information for experiment reproducibility.

    Returns:
        Dictionary with environment details
    """
    info = {
        "python_version": _get_python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "git_hash": get_git_hash(),
    }

    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory"] = torch.cuda.get_device_properties(0).total_memory

    return info


def _get_python_version() -> str:
    """Get Python version string."""
    import sys
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def labels_to_names(
    labels: Union[np.ndarray, List, torch.Tensor],
    label_names: List[str],
    threshold: float = 0.5,
) -> List[str]:
    """
    Convert binary labels to condition names.

    Args:
        labels: Binary label vector or array
        label_names: List of label names
        threshold: Threshold for probability vectors

    Returns:
        List of label names where value > threshold
    """
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    if isinstance(labels, list):
        labels = np.array(labels)

    labels = labels.flatten()

    names = []
    for i, val in enumerate(labels):
        if val > threshold and i < len(label_names):
            names.append(label_names[i])

    return names


def save_experiment_info(
    save_dir: Union[str, Path],
    config: DictConfig,
    experiment_name: Optional[str] = None,
) -> Path:
    """
    Save complete experiment information for reproducibility.

    Args:
        save_dir: Directory to save experiment info
        config: Experiment configuration
        experiment_name: Optional experiment name

    Returns:
        Path to saved experiment info file
    """
    save_dir = ensure_dir(save_dir)

    # Collect experiment info
    exp_info = {
        "config": OmegaConf.to_container(config),
        "environment": get_environment_info(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if experiment_name:
        exp_info["experiment_name"] = experiment_name

    # Save to file
    info_path = save_dir / "experiment_info.yaml"
    with open(info_path, "w") as f:
        yaml.dump(exp_info, f, default_flow_style=False)

    return info_path
