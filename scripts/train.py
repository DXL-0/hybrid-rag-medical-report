#!/usr/bin/env python
"""
Training script for Hybrid-RAG Medical Report Generation.

Usage:
    python scripts/train.py --config configs/default.yaml
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.mimic_cxr import MIMICCXRDataModule
from models.visual_encoder import BioMedCLIPVisualEncoder
from models.disease_classifier import DiseaseClassifier
from utils.logger import setup_logger
from utils.common import (
    load_config,
    save_config,
    set_seed,
    get_device,
    AverageMeter,
    EarlyStopping,
    ensure_dir,
    get_environment_info,
    save_experiment_info,
)

logger = setup_logger("train", log_dir="logs")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Override data directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU device ID",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size for training",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate",
    )
    parser.add_argument(
        "--local_model_path",
        type=str,
        default=None,
        help="Local path to BioMedCLIP model (for offline use)",
    )
    return parser.parse_args()


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: AdamW,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    config: DictConfig,
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()

    loss_meter = AverageMeter("Loss")
    acc_meter = AverageMeter("Accuracy")

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, batch in enumerate(pbar):
        images = batch["image"].to(device)
        labels = batch["labels"].to(device)

        # Forward pass
        logits = model(images)
        loss = criterion(logits, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if config.training.get("gradient_accumulation_steps", 1) > 1:
            if (batch_idx + 1) % config.training.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Update metrics
        loss_meter.update(loss.item(), images.size(0))

        # Compute accuracy
        preds = (torch.sigmoid(logits) > 0.5).float()
        accuracy = (preds == labels).float().mean()
        acc_meter.update(accuracy.item(), images.size(0))

        pbar.set_postfix({
            "loss": loss_meter.avg,
            "acc": acc_meter.avg,
        })

    return {
        "loss": loss_meter.avg,
        "accuracy": acc_meter.avg,
    }


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Validate model."""
    model.eval()

    loss_meter = AverageMeter("Loss")
    acc_meter = AverageMeter("Accuracy")

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            images = batch["image"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass
            logits = model(images)
            loss = criterion(logits, labels)

            # Update metrics
            loss_meter.update(loss.item(), images.size(0))

            # Compute accuracy
            preds = (torch.sigmoid(logits) > 0.5).float()
            accuracy = (preds == labels).float().mean()
            acc_meter.update(accuracy.item(), images.size(0))

    return {
        "loss": loss_meter.avg,
        "accuracy": acc_meter.avg,
    }


def main() -> None:
    """Main training function."""
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # Override config with command line args
    if args.data_dir:
        config.data.data_dir = args.data_dir
    if args.output_dir:
        config.training.save_dir = args.output_dir
    if args.epochs is not None:
        config.training.num_epochs = args.epochs
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.lr is not None:
        config.training.learning_rate = args.lr

    # Set seed
    set_seed(config.device.get("seed", 42))

    # Setup device
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    # Create output directory
    save_dir = ensure_dir(config.training.save_dir)
    save_config(config, save_dir / "config.yaml")

    # Save experiment info for reproducibility
    save_experiment_info(save_dir, config, experiment_name="disease_classifier_training")
    logger.info(f"Environment: {get_environment_info()}")

    # Load data
    logger.info("Loading data...")
    data_module = MIMICCXRDataModule(
        data_dir=config.data.data_dir,
        batch_size=config.training.batch_size,
        num_workers=4,
        image_size=config.data.image_size,
    )

    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()

    logger.info(f"Train samples: {len(data_module.train_dataset)}")
    logger.info(f"Valid samples: {len(data_module.valid_dataset)}")

    # Initialize model
    logger.info("Initializing model...")

    # Visual encoder
    visual_encoder = BioMedCLIPVisualEncoder(
        device=str(device),
        freeze=config.model.visual_encoder.freeze,
        local_model_path=args.local_model_path,
    )

    # Disease classifier
    model = DiseaseClassifier(
        visual_encoder=visual_encoder,
        input_dim=config.model.visual_encoder.feature_dim,
        num_classes=config.model.disease_classifier.num_classes,
        hidden_dim=config.model.disease_classifier.hidden_dim,
        dropout=config.model.disease_classifier.dropout,
        freeze_encoder=config.model.visual_encoder.freeze,
    ).to(device)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss function
    criterion = nn.BCEWithLogitsLoss()

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    # Scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.training.num_epochs,
    )

    # Early stopping
    early_stopping = EarlyStopping(
        patience=5,
        mode="min",
    )

    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        logger.info(f"Resuming from {args.resume}")
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]

    # Training loop
    best_val_loss = float("inf")

    for epoch in range(start_epoch, config.training.num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{config.training.num_epochs}")

        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, criterion, device, epoch, config
        )
        logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}")

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)
        logger.info(f"Valid - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}")

        # Update scheduler
        scheduler.step()

        # Save checkpoint
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            checkpoint_path = save_dir / "best_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_metrics["loss"],
                "config": config,
            }, checkpoint_path)
            logger.info(f"Saved best model to {checkpoint_path}")

        # Save latest checkpoint
        checkpoint_path = save_dir / "latest_model.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }, checkpoint_path)

        # Early stopping
        if early_stopping(val_metrics["loss"]):
            logger.info("Early stopping triggered")
            break

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
