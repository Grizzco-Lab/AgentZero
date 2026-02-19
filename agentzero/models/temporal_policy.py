"""Temporal policy network with sequence modeling"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional

from agentzero.models.cnn_policy import CNNPolicy
from agentzero.models.action_head import ActionHead


class TemporalPolicy(nn.Module):
    """Policy network with temporal modeling using LSTM or Transformer.
    
    Processes sequences of frames to capture temporal dependencies.
    """
    
    def __init__(
        self,
        input_channels: int = 3,
        image_size: tuple = (360, 640),
        conv_channels: List[int] = [32, 64, 128],
        kernel_sizes: List[int] = [5, 3, 3],
        strides: List[int] = [2, 2, 2],
        use_batch_norm: bool = True,
        sequence_length: int = 8,
        use_lstm: bool = True,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_sticks: int = 4,
        num_buttons: int = 14
    ):
        """Initialize temporal policy.
        
        Args:
            input_channels: Number of input channels per frame
            image_size: Input image size (height, width)
            conv_channels: Conv layer channels
            kernel_sizes: Conv kernel sizes
            strides: Conv strides
            use_batch_norm: Whether to use batch norm
            sequence_length: Number of frames in sequence
            use_lstm: Use LSTM (True) or Transformer (False)
            hidden_size: Hidden size for temporal model
            num_layers: Number of LSTM/Transformer layers
            dropout: Dropout probability
            num_sticks: Number of stick axes
            num_buttons: Number of buttons
        """
        super().__init__()
        
        self.sequence_length = sequence_length
        self.use_lstm = use_lstm
        
        # Frame encoder (shared across timesteps)
        self.frame_encoder = self._build_encoder(
            input_channels, image_size, conv_channels,
            kernel_sizes, strides, use_batch_norm
        )
        
        # Get feature dimension
        self.feature_dim = self._get_feature_dim(input_channels, image_size)
        
        # Temporal model
        if use_lstm:
            self.temporal_model = nn.LSTM(
                input_size=self.feature_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0
            )
            self.temporal_out_dim = hidden_size
        else:
            # Simple Transformer encoder
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.feature_dim,
                nhead=8,
                dim_feedforward=hidden_size,
                dropout=dropout,
                batch_first=True
            )
            self.temporal_model = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers
            )
            self.temporal_out_dim = self.feature_dim
        
        # Action head
        self.action_head = ActionHead(
            input_dim=self.temporal_out_dim,
            num_sticks=num_sticks,
            num_buttons=num_buttons,
            hidden_dim=128
        )
    
    def _build_encoder(
        self,
        input_channels: int,
        image_size: tuple,
        conv_channels: List[int],
        kernel_sizes: List[int],
        strides: List[int],
        use_batch_norm: bool
    ) -> nn.Module:
        """Build frame encoder."""
        layers = []
        in_channels = input_channels
        
        for out_channels, kernel_size, stride in zip(conv_channels, kernel_sizes, strides):
            layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size//2)
            )
            if use_batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU())
            in_channels = out_channels
        
        return nn.Sequential(*layers)
    
    def _get_feature_dim(self, input_channels: int, image_size: tuple) -> int:
        """Calculate feature dimension from encoder."""
        dummy_input = torch.zeros(1, input_channels, *image_size)
        dummy_output = self.frame_encoder(dummy_input)
        return dummy_output.view(1, -1).size(1)
    
    def encode_frames(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of frame sequences.
        
        Args:
            x: Input with shape (batch_size, seq_len, channels, height, width)
            
        Returns:
            Encoded features with shape (batch_size, seq_len, feature_dim)
        """
        batch_size, seq_len = x.size(0), x.size(1)
        
        # Reshape to process all frames at once
        x_flat = x.view(batch_size * seq_len, *x.shape[2:])
        
        # Encode frames
        features = self.frame_encoder(x_flat)
        features = features.view(batch_size * seq_len, -1)
        
        # Reshape back to sequences
        features = features.view(batch_size, seq_len, -1)
        
        return features
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.
        
        Args:
            x: Input sequences with shape (batch_size, seq_len, channels, height, width)
            
        Returns:
            Dictionary with 'sticks' and 'buttons' predictions for last timestep
        """
        # Encode frames
        features = self.encode_frames(x)
        
        # Temporal modeling
        if self.use_lstm:
            temporal_out, _ = self.temporal_model(features)
            # Use last timestep
            temporal_features = temporal_out[:, -1, :]
        else:
            temporal_out = self.temporal_model(features)
            # Use last timestep
            temporal_features = temporal_out[:, -1, :]
        
        # Action head
        return self.action_head(temporal_features)
    
    def predict(self, x: torch.Tensor, button_threshold: float = 0.5) -> Dict[str, torch.Tensor]:
        """Predict actions with button thresholding.
        
        Args:
            x: Input sequences
            button_threshold: Threshold for button predictions
            
        Returns:
            Dictionary with stick positions and binary button values
        """
        with torch.no_grad():
            features = self.encode_frames(x)
            
            if self.use_lstm:
                temporal_out, _ = self.temporal_model(features)
                temporal_features = temporal_out[:, -1, :]
            else:
                temporal_out = self.temporal_model(features)
                temporal_features = temporal_out[:, -1, :]
            
            return self.action_head.predict(temporal_features, button_threshold)


def create_temporal_policy(config: dict) -> TemporalPolicy:
    """Create temporal policy from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Initialized temporal policy
    """
    model_config = config.get('model', {})
    cnn_config = model_config.get('cnn', {})
    temporal_config = model_config.get('temporal', {})
    video_config = config.get('video', {})
    
    # Get image size
    resize_config = video_config.get('resize', {})
    image_height = resize_config.get('height', 360)
    image_width = resize_config.get('width', 640)
    
    return TemporalPolicy(
        input_channels=3,
        image_size=(image_height, image_width),
        conv_channels=cnn_config.get('channels', [32, 64, 128]),
        kernel_sizes=cnn_config.get('kernel_sizes', [5, 3, 3]),
        strides=cnn_config.get('strides', [2, 2, 2]),
        use_batch_norm=cnn_config.get('use_batch_norm', True),
        sequence_length=temporal_config.get('sequence_length', 8),
        use_lstm=temporal_config.get('use_lstm', True),
        hidden_size=temporal_config.get('hidden_size', 256),
        num_layers=2,
        dropout=model_config.get('fc', {}).get('dropout', 0.2)
    )
