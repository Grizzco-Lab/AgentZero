"""Offline evaluation metrics for trained models"""

import argparse
from pathlib import Path
from typing import Dict, Any
import yaml

import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from agentzero.common import paths
from agentzero.dataset.dataloader import create_dataloader, split_dataset
from agentzero.dataset.transforms import VideoTransform
from agentzero.models.cnn_policy import create_cnn_policy
from agentzero.models.temporal_policy import create_temporal_policy


def compute_metrics(model, dataloader, device) -> Dict[str, Any]:
    """Compute evaluation metrics.
    
    Args:
        model: Trained model
        dataloader: DataLoader for evaluation
        device: Device to run on
        
    Returns:
        Dictionary of metrics
    """
    model.eval()
    
    # Collect predictions and targets
    all_stick_preds = []
    all_stick_targets = []
    all_button_preds = []
    all_button_targets = []
    
    with torch.no_grad():
        for frames, inputs in tqdm(dataloader, desc="Evaluating"):
            frames = frames.to(device)
            
            # Get predictions
            predictions = model.predict(frames, button_threshold=0.5)
            
            # Collect stick predictions
            stick_preds = predictions['sticks'].cpu().numpy()
            stick_targets = inputs['sticks'].numpy()
            all_stick_preds.append(stick_preds)
            all_stick_targets.append(stick_targets)
            
            # Collect button predictions
            button_preds = predictions['buttons'].cpu().numpy()
            button_targets = inputs['buttons'].numpy()
            all_button_preds.append(button_preds)
            all_button_targets.append(button_targets)
    
    # Concatenate all batches
    stick_preds = np.concatenate(all_stick_preds, axis=0)
    stick_targets = np.concatenate(all_stick_targets, axis=0)
    button_preds = np.concatenate(all_button_preds, axis=0)
    button_targets = np.concatenate(all_button_targets, axis=0)
    
    # Compute stick metrics (MSE and MAE)
    stick_mse = np.mean((stick_preds - stick_targets) ** 2, axis=0)
    stick_mae = np.mean(np.abs(stick_preds - stick_targets), axis=0)
    
    stick_names = ['lstick_x', 'lstick_y', 'rstick_x', 'rstick_y']
    stick_metrics = {
        'mse': {name: float(mse) for name, mse in zip(stick_names, stick_mse)},
        'mae': {name: float(mae) for name, mae in zip(stick_names, stick_mae)},
        'mse_mean': float(stick_mse.mean()),
        'mae_mean': float(stick_mae.mean())
    }
    
    # Compute button metrics (accuracy, precision, recall, F1)
    button_names = [
        'a', 'b', 'x', 'y', 'l', 'r', 'zl', 'zr',
        'plus', 'minus', 'dpad_up', 'dpad_down', 'dpad_left', 'dpad_right'
    ]
    
    button_accuracy = {}
    button_precision = {}
    button_recall = {}
    button_f1 = {}
    
    for i, name in enumerate(button_names):
        preds = button_preds[:, i]
        targets = button_targets[:, i]
        
        accuracy = accuracy_score(targets, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, preds, average='binary', zero_division=0
        )
        
        button_accuracy[name] = float(accuracy)
        button_precision[name] = float(precision)
        button_recall[name] = float(recall)
        button_f1[name] = float(f1)
    
    button_metrics = {
        'accuracy': button_accuracy,
        'precision': button_precision,
        'recall': button_recall,
        'f1': button_f1,
        'accuracy_mean': float(np.mean(list(button_accuracy.values()))),
        'precision_mean': float(np.mean(list(button_precision.values()))),
        'recall_mean': float(np.mean(list(button_recall.values()))),
        'f1_mean': float(np.mean(list(button_f1.values())))
    }
    
    # Compute action entropy (diversity of predictions)
    button_probs = button_preds.mean(axis=0)
    button_entropy = -np.sum(
        button_probs * np.log(button_probs + 1e-8) +
        (1 - button_probs) * np.log(1 - button_probs + 1e-8)
    ) / len(button_names)
    
    return {
        'sticks': stick_metrics,
        'buttons': button_metrics,
        'action_entropy': float(button_entropy)
    }


def evaluate(config: Dict[str, Any], dataset_dir: Path, model_path: Path, output_file: Path):
    """Evaluate model and save metrics."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Split dataset
    train_runs, val_runs, test_runs = split_dataset(
        dataset_dir,
        train_ratio=config.get('dataset', {}).get('train_split', 0.8),
        val_ratio=config.get('dataset', {}).get('val_split', 0.1),
        test_ratio=config.get('dataset', {}).get('test_split', 0.1),
        seed=config.get('dataset', {}).get('seed', 42)
    )
    
    # Create transforms
    video_config = config.get('video', {})
    video_transform = VideoTransform(
        resize=(video_config.get('resize', {}).get('width', 640),
                video_config.get('resize', {}).get('height', 360)),
        normalize=video_config.get('normalize', True),
        color_format=video_config.get('format', 'RGB')
    )
    
    # Create test dataloader
    batch_size = config.get('training', {}).get('batch_size', 32)
    frame_stack = config.get('dataset', {}).get('frame_stack', 1)
    
    test_loader = create_dataloader(
        dataset_dir, batch_size=batch_size, shuffle=False,
        runs=test_runs, video_transform=video_transform,
        frame_stack=frame_stack
    )
    
    # Load model
    model_type = config.get('model', {}).get('type', 'cnn_policy')
    if model_type == 'cnn_policy':
        model = create_cnn_policy(config)
    elif model_type == 'temporal_policy':
        model = create_temporal_policy(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    
    print(f"Loaded model from: {model_path}")
    
    # Compute metrics
    metrics = compute_metrics(model, test_loader, device)
    
    # Print metrics
    print("\n=== Evaluation Results ===")
    print("\nStick Metrics:")
    print(f"  Mean MSE: {metrics['sticks']['mse_mean']:.6f}")
    print(f"  Mean MAE: {metrics['sticks']['mae_mean']:.6f}")
    for name in ['lstick_x', 'lstick_y', 'rstick_x', 'rstick_y']:
        print(f"  {name} - MSE: {metrics['sticks']['mse'][name]:.6f}, "
              f"MAE: {metrics['sticks']['mae'][name]:.6f}")
    
    print("\nButton Metrics:")
    print(f"  Mean Accuracy: {metrics['buttons']['accuracy_mean']:.4f}")
    print(f"  Mean Precision: {metrics['buttons']['precision_mean']:.4f}")
    print(f"  Mean Recall: {metrics['buttons']['recall_mean']:.4f}")
    print(f"  Mean F1: {metrics['buttons']['f1_mean']:.4f}")
    
    print(f"\nAction Entropy: {metrics['action_entropy']:.4f}")
    
    # Save metrics
    import json
    with open(output_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nMetrics saved to: {output_file}")


def main():
    """CLI for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate AgentZero model")
    parser.add_argument('dataset_dir', type=Path, help="Path to processed dataset")
    parser.add_argument('model_path', type=Path, help="Path to trained model")
    parser.add_argument('-o', '--output', type=Path, default=Path('metrics.json'),
                        help="Output file for metrics")
    parser.add_argument('-c', '--config', type=Path, default=None,
                        help="Configuration file")
    
    args = parser.parse_args()
    
    # Load config
    if args.config is None:
        args.config = paths.get_config_dir() / "default.yaml"
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    evaluate(config, args.dataset_dir, args.model_path, args.output)


if __name__ == '__main__':
    main()
