"""
Unit tests for common utilities.

Tests for seed setting, configuration loading, and utility functions.
"""

import pytest
import tempfile
import yaml
from pathlib import Path
import numpy as np
import torch

from utils.common import (
    set_seed,
    load_config,
    save_config,
    get_device,
    count_parameters,
    AverageMeter,
    EarlyStopping,
    ensure_dir,
    get_file_list,
    labels_to_names,
)


class TestSetSeed:
    """Tests for set_seed function."""

    def test_reproducibility(self):
        """Test that seeding produces reproducible results."""
        import random

        set_seed(42)
        a = random.random()

        set_seed(42)
        b = random.random()

        assert a == b

    def test_numpy_reproducibility(self):
        """Test numpy reproducibility."""
        set_seed(42)
        a = np.random.rand(5)

        set_seed(42)
        b = np.random.rand(5)

        np.testing.assert_array_equal(a, b)


class TestConfig:
    """Tests for configuration functions."""

    def test_load_config(self, tmp_path):
        """Test loading configuration from YAML file."""
        config_data = {
            "model": {"name": "test"},
            "training": {"epochs": 10}
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(config_data, f)

        config = load_config(config_file)

        assert config.model.name == "test"
        assert config.training.epochs == 10

    def test_load_config_not_found(self):
        """Test error handling for missing config file."""
        with pytest.raises(FileNotFoundError):
            load_config("nonexistent_config.yaml")

    def test_save_config(self, tmp_path):
        """Test saving configuration to YAML file."""
        from omegaconf import DictConfig, OmegaConf

        config = DictConfig({"model": {"name": "test"}})
        save_path = tmp_path / "saved_config.yaml"

        save_config(config, save_path)

        assert save_path.exists()
        with open(save_path) as f:
            loaded = yaml.safe_load(f)
        assert loaded["model"]["name"] == "test"


class TestAverageMeter:
    """Tests for AverageMeter class."""

    def test_basic_update(self):
        """Test basic update functionality."""
        meter = AverageMeter("test")
        meter.update(1.0)
        meter.update(2.0)

        assert meter.avg == 1.5
        assert meter.count == 2

    def test_weighted_update(self):
        """Test weighted update."""
        meter = AverageMeter("test")
        meter.update(1.0, n=2)
        meter.update(2.0, n=2)

        assert meter.avg == 1.5
        assert meter.count == 4

    def test_reset(self):
        """Test reset functionality."""
        meter = AverageMeter("test")
        meter.update(5.0)
        meter.reset()

        assert meter.avg == 0
        assert meter.count == 0


class TestEarlyStopping:
    """Tests for EarlyStopping class."""

    def test_no_early_stop(self):
        """Test that early stopping doesn't trigger immediately."""
        stopper = EarlyStopping(patience=3, mode="min")

        for i in range(3):
            assert stopper(i) is False

    def test_early_stop_triggers(self):
        """Test that early stopping triggers after patience."""
        stopper = EarlyStopping(patience=2, mode="min")

        stopper(1.0)  # best
        stopper(1.0)  # counter = 1
        assert stopper(1.0) is True  # counter = 2, triggers

    def test_min_delta(self):
        """Test minimum delta threshold."""
        stopper = EarlyStopping(patience=2, min_delta=0.1, mode="min")

        stopper(1.0)  # best = 1.0
        stopper(0.95)  # improvement < 0.1, counter = 1
        stopper(0.91)  # improvement < 0.1, counter = 2, triggers
        assert stopper.early_stop is True


class TestEnsureDir:
    """Tests for ensure_dir function."""

    def test_create_directory(self, tmp_path):
        """Test directory creation."""
        new_dir = tmp_path / "new_dir"
        result = ensure_dir(new_dir)

        assert result.exists()
        assert result.is_dir()

    def test_existing_directory(self, tmp_path):
        """Test with existing directory."""
        result = ensure_dir(tmp_path)
        assert result.exists()


class TestGetFileList:
    """Tests for get_file_list function."""

    def test_list_files(self, tmp_path):
        """Test listing files with pattern."""
        (tmp_path / "file1.txt").touch()
        (tmp_path / "file2.txt").touch()
        (tmp_path / "file3.py").touch()

        files = get_file_list(tmp_path, "*.txt", recursive=False)

        assert len(files) == 2


class TestLabelsToNames:
    """Tests for labels_to_names function."""

    def test_basic_conversion(self):
        """Test basic label to name conversion."""
        labels = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        names = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N"]

        result = labels_to_names(labels, names)
        assert "A" in result
        assert "C" in result
        assert "B" not in result

    def test_list_input(self):
        """Test with list input."""
        labels = [1, 0, 1]
        names = ["A", "B", "C"]

        result = labels_to_names(labels, names)
        assert result == ["A", "C"]

    def test_threshold(self):
        """Test with custom threshold."""
        labels = np.array([0.7, 0.3, 0.9])
        names = ["A", "B", "C"]

        result = labels_to_names(labels, names, threshold=0.5)
        assert "A" in result
        assert "C" in result
        assert "B" not in result


class TestCountParameters:
    """Tests for count_parameters function."""

    def test_count_trainable(self):
        """Test counting trainable parameters."""
        model = torch.nn.Linear(10, 5)

        count = count_parameters(model, trainable_only=True)
        assert count == 55  # 10*5 + 5 bias

    def test_count_all(self):
        """Test counting all parameters."""
        model = torch.nn.Linear(10, 5)

        count = count_parameters(model, trainable_only=False)
        assert count == 55


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
