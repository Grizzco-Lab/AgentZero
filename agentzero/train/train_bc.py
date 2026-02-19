"""Behavior cloning training script"""

import argparse
from pathlib import Path
from typing import Dict, Any
import yaml

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from agentzero.common import paths
from agentzero.dataset.dataloader import create_dataloader, split_dataset
from agentzero.dataset.transforms import VideoTransform, InputTransform
from agentzero.models.cnn_policy import create_cnn_policy
from agentzero.models.temporal_policy import create_temporal_policy
from agentzero.models.action_head import compute_action_loss


def train_epoch(model, dataloader, optimizer, device, epoch: int):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    stick_loss_sum = 0.0
    button_loss_sum = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for frames, inputs in pbar:
        frames = frames.to(device)
        target_sticks = inputs['sticks'].to(device)
        target_buttons = inputs['buttons'].to(device)
        
        # Forward pass
        predictions = model(frames)
        
        # Compute loss
        targets = {
            'sticks': target_sticks,
            'buttons': target_buttons
        }
        loss, loss_dict = compute_action_loss(predictions, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Accumulate losses
        total_loss += loss.item()
        stick_loss_sum += loss_dict['stick'].item()
        button_loss_sum += loss_dict['button'].item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'stick': f"{loss_dict['stick'].item():.4f}",
            'button': f"{loss_dict['button'].item():.4f}"
        })
    
    return {
        'total': total_loss / num_batches,
        'stick': stick_loss_sum / num_batches,
        'button': button_loss_sum / num_batches
    }


def validate(model, dataloader, device):
    """Validate model."""
    model.eval()
    total_loss = 0.0
    stick_loss_sum = 0.0
    button_loss_sum = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for frames, inputs in tqdm(dataloader, desc="Validating"):
            frames = frames.to(device)
            target_sticks = inputs['sticks'].to(device)
            target_buttons = inputs['buttons'].to(device)
            
            # Forward pass
            predictions = model(frames)
            
            # Compute loss
            targets = {
                'sticks': target_sticks,
                'buttons': target_buttons
            }
            loss, loss_dict = compute_action_loss(predictions, targets)
            
            # Accumulate losses
            total_loss += loss.item()
            stick_loss_sum += loss_dict['stick'].item()
            button_loss_sum += loss_dict['button'].item()
            num_batches += 1
    
    return {
        'total': total_loss / num_batches,
        'stick': stick_loss_sum / num_batches,
        'button': button_loss_sum / num_batches
    }


def train(config: Dict[str, Any], dataset_dir: Path, output_dir: Path):
    """Main training function."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    paths.ensure_dir(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    paths.ensure_dir(checkpoint_dir)
    log_dir = output_dir / "logs"
    paths.ensure_dir(log_dir)
    
    # Split dataset
    train_runs, val_runs, test_runs = split_dataset(
        dataset_dir,
        train_ratio=config.get('dataset', {}).get('train_split', 0.8),
        val_ratio=config.get('dataset', {}).get('val_split', 0.1),
        test_ratio=config.get('dataset', {}).get('test_split', 0.1),
        seed=config.get('dataset', {}).get('seed', 42)
    )
    
    print(f"Dataset split: {len(train_runs)} train, {len(val_runs)} val, {len(test_runs)} test")
    
    # Create transforms
    video_config = config.get('video', {})
    video_transform = VideoTransform(
        resize=(video_config.get('resize', {}).get('width', 640),
                video_config.get('resize', {}).get('height', 360)),
        normalize=video_config.get('normalize', True),
        color_format=video_config.get('format', 'RGB')
    )
    
    # Create dataloaders
    batch_size = config.get('training', {}).get('batch_size', 32)
    frame_stack = config.get('dataset', {}).get('frame_stack', 1)
    
    train_loader = create_dataloader(
        dataset_dir, batch_size=batch_size, shuffle=True,
        runs=train_runs, video_transform=video_transform,
        frame_stack=frame_stack
    )
    
    val_loader = create_dataloader(
        dataset_dir, batch_size=batch_size, shuffle=False,
        runs=val_runs, video_transform=video_transform,
        frame_stack=frame_stack
    )
    
    # Create model
    model_type = config.get('model', {}).get('type', 'cnn_policy')
    if model_type == 'cnn_policy':
        model = create_cnn_policy(config)
    elif model_type == 'temporal_policy':
        model = create_temporal_policy(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model = model.to(device)
    print(f"Model: {model_type}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create optimizer
    lr = config.get('training', {}).get('learning_rate', 0.001)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Learning rate scheduler
    scheduler = None
    scheduler_type = config.get('training', {}).get('scheduler', 'step')
    if scheduler_type == 'step':
        scheduler_params = config.get('training', {}).get('scheduler_params', {})
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_params.get('step_size', 10),
            gamma=scheduler_params.get('gamma', 0.5)
        )
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir) if config.get('logging', {}).get('tensorboard', True) else None
    
    # Training loop
    epochs = config.get('training', {}).get('epochs', 50)
    best_val_loss = float('inf')
    patience = config.get('training', {}).get('early_stopping', {}).get('patience', 10)
    patience_counter = 0
    
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        
        # Train
        train_losses = train_epoch(model, train_loader, optimizer, device, epoch)
        print(f"Train - Total: {train_losses['total']:.4f}, "
              f"Stick: {train_losses['stick']:.4f}, Button: {train_losses['button']:.4f}")
        
        # Validate
        val_losses = validate(model, val_loader, device)
        print(f"Val - Total: {val_losses['total']:.4f}, "
              f"Stick: {val_losses['stick']:.4f}, Button: {val_losses['button']:.4f}")
        
        # Log to TensorBoard
        if writer:
            writer.add_scalar('Loss/train_total', train_losses['total'], epoch)
            writer.add_scalar('Loss/train_stick', train_losses['stick'], epoch)
            writer.add_scalar('Loss/train_button', train_losses['button'], epoch)
            writer.add_scalar('Loss/val_total', val_losses['total'], epoch)
            writer.add_scalar('Loss/val_stick', val_losses['stick'], epoch)
            writer.add_scalar('Loss/val_button', val_losses['button'], epoch)
            writer.add_scalar('Learning_rate', optimizer.param_groups[0]['lr'], epoch)
        
        # Save checkpoint
        if epoch % config.get('logging', {}).get('save_frequency', 5) == 0:
            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_losses['total'],
                'val_loss': val_losses['total'],
            }, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
        
        # Save best model
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            best_model_path = checkpoint_dir / "best_model.pt"
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model! Val loss: {best_val_loss:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if config.get('training', {}).get('early_stopping', {}).get('enabled', True):
            if patience_counter >= patience:
                print(f"Early stopping after {epoch} epochs")
                break
        
        # Update learning rate
        if scheduler:
            scheduler.step()
    
    if writer:
        writer.close()
    
    print(f"\nTraining complete! Best val loss: {best_val_loss:.4f}")
    print(f"Model saved to: {checkpoint_dir / 'best_model.pt'}")


def main():
    """CLI for training."""
    parser = argparse.ArgumentParser(description="Train AgentZero behavior cloning model")
    parser.add_argument('dataset_dir', type=Path, help="Path to processed dataset")
    parser.add_argument('-o', '--output', type=Path, default=Path('output'),
                        help="Output directory for checkpoints and logs")
    parser.add_argument('-c', '--config', type=Path, default=None,
                        help="Configuration file")
    
    args = parser.parse_args()
    
    # Load config
    if args.config is None:
        args.config = paths.get_config_dir() / "default.yaml"
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    train(config, args.dataset_dir, args.output)


if __name__ == '__main__':
    main()
