"""Simple CNN-based policy network"""

import torch
import torch.nn as nn
from typing import Dict, List

from agentzero.models.action_head import ActionHead


class CNNPolicy(nn.Module):
    """Simple CNN-based policy for predicting controller inputs from frames.
    
    This is the baseline model that processes individual frames.
    """
    
    def __init__(
        self,
        input_channels: int = 3,
        image_size: tuple = (360, 640),
        conv_channels: List[int] = [32, 64, 128],
        kernel_sizes: List[int] = [5, 3, 3],
        strides: List[int] = [2, 2, 2],
        use_batch_norm: bool = True,
        fc_hidden_dims: List[int] = [256, 128],
        dropout: float = 0.2,
        num_sticks: int = 4,
        num_buttons: int = 14
    ):
        """Initialize CNN policy.
        
        Args:
            input_channels: Number of input channels (3 for RGB)
            image_size: Input image size (height, width)
            conv_channels: List of channel counts for conv layers
            kernel_sizes: List of kernel sizes for conv layers
            strides: List of strides for conv layers
            use_batch_norm: Whether to use batch normalization
            fc_hidden_dims: Hidden dimensions for FC layers
            dropout: Dropout probability
            num_sticks: Number of stick axes
            num_buttons: Number of buttons
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.image_size = image_size
        
        # Build convolutional layers
        conv_layers = []
        in_channels = input_channels
        
        for out_channels, kernel_size, stride in zip(conv_channels, kernel_sizes, strides):
            conv_layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size//2)
            )
            if use_batch_norm:
                conv_layers.append(nn.BatchNorm2d(out_channels))
            conv_layers.append(nn.ReLU())
            in_channels = out_channels
        
        self.conv = nn.Sequential(*conv_layers)
        
        # Calculate feature map size after convolutions
        self.feature_size = self._get_conv_output_size()
        
        # Build fully connected layers
        fc_layers = []
        in_dim = self.feature_size
        
        for hidden_dim in fc_hidden_dims:
            fc_layers.append(nn.Linear(in_dim, hidden_dim))
            fc_layers.append(nn.ReLU())
            if dropout > 0:
                fc_layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        
        self.fc = nn.Sequential(*fc_layers)
        
        # Action head
        self.action_head = ActionHead(
            input_dim=in_dim,
            num_sticks=num_sticks,
            num_buttons=num_buttons,
            hidden_dim=128
        )
    
    def _get_conv_output_size(self) -> int:
        """Calculate the output size of convolutional layers."""
        # Create dummy input
        dummy_input = torch.zeros(1, self.input_channels, *self.image_size)
        dummy_output = self.conv(dummy_input)
        return dummy_output.view(1, -1).size(1)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.
        
        Args:
            x: Input frames with shape (batch_size, channels, height, width)
            
        Returns:
            Dictionary with 'sticks' and 'buttons' predictions
        """
        # Convolutional layers
        features = self.conv(x)
        
        # Flatten
        features = features.view(features.size(0), -1)
        
        # Fully connected layers
        features = self.fc(features)
        
        # Action head
        return self.action_head(features)
    
    def predict(self, x: torch.Tensor, button_threshold: float = 0.5) -> Dict[str, torch.Tensor]:
        """Predict actions with button thresholding.
        
        Args:
            x: Input frames
            button_threshold: Threshold for button predictions
            
        Returns:
            Dictionary with stick positions and binary button values
        """
        with torch.no_grad():
            features = self.conv(x)
            features = features.view(features.size(0), -1)
            features = self.fc(features)
            return self.action_head.predict(features, button_threshold)


def create_cnn_policy(config: dict) -> CNNPolicy:
    """Create CNN policy from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Initialized CNN policy
    """
    model_config = config.get('model', {})
    cnn_config = model_config.get('cnn', {})
    fc_config = model_config.get('fc', {})
    video_config = config.get('video', {})
    
    # Get image size from config
    resize_config = video_config.get('resize', {})
    image_height = resize_config.get('height', 360)
    image_width = resize_config.get('width', 640)
    
    # Get input channels (might be multiplied by frame_stack)
    frame_stack = config.get('dataset', {}).get('frame_stack', 1)
    input_channels = 3 * frame_stack
    
    return CNNPolicy(
        input_channels=input_channels,
        image_size=(image_height, image_width),
        conv_channels=cnn_config.get('channels', [32, 64, 128]),
        kernel_sizes=cnn_config.get('kernel_sizes', [5, 3, 3]),
        strides=cnn_config.get('strides', [2, 2, 2]),
        use_batch_norm=cnn_config.get('use_batch_norm', True),
        fc_hidden_dims=fc_config.get('hidden_dims', [256, 128]),
        dropout=fc_config.get('dropout', 0.2)
    )
