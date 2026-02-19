"""Action head for converting network outputs to controller actions"""

import torch
import torch.nn as nn
from typing import Dict, Tuple


class ActionHead(nn.Module):
    """Output head for predicting controller actions.
    
    Predicts both stick positions (continuous) and button presses (binary).
    """
    
    def __init__(
        self,
        input_dim: int,
        num_sticks: int = 4,
        num_buttons: int = 14,
        hidden_dim: int = 128
    ):
        """Initialize action head.
        
        Args:
            input_dim: Dimension of input features
            num_sticks: Number of stick axes (default: 4 for lstick_x/y, rstick_x/y)
            num_buttons: Number of buttons (default: 14)
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.num_sticks = num_sticks
        self.num_buttons = num_buttons
        
        # Shared hidden layer
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Stick prediction (continuous values in [-1, 1])
        self.stick_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_sticks),
            nn.Tanh()  # Output in [-1, 1]
        )
        
        # Button prediction (binary values)
        self.button_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_buttons)
            # No activation here - we'll use BCEWithLogitsLoss
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.
        
        Args:
            x: Input features with shape (batch_size, input_dim)
            
        Returns:
            Dictionary with:
            - 'sticks': Stick predictions (batch_size, num_sticks)
            - 'buttons': Button logits (batch_size, num_buttons)
        """
        shared_features = self.shared(x)
        
        sticks = self.stick_head(shared_features)
        button_logits = self.button_head(shared_features)
        
        return {
            'sticks': sticks,
            'buttons': button_logits
        }
    
    def predict(self, x: torch.Tensor, button_threshold: float = 0.5) -> Dict[str, torch.Tensor]:
        """Predict actions with thresholding for buttons.
        
        Args:
            x: Input features
            button_threshold: Threshold for button predictions
            
        Returns:
            Dictionary with stick positions and binary button values
        """
        outputs = self.forward(x)
        
        # Apply sigmoid to button logits and threshold
        button_probs = torch.sigmoid(outputs['buttons'])
        button_preds = (button_probs > button_threshold).float()
        
        return {
            'sticks': outputs['sticks'],
            'buttons': button_preds
        }


def compute_action_loss(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    stick_weight: float = 1.0,
    button_weight: float = 1.0
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute loss for action predictions.
    
    Args:
        predictions: Dictionary with 'sticks' and 'buttons' predictions
        targets: Dictionary with 'sticks' and 'buttons' targets
        stick_weight: Weight for stick loss
        button_weight: Weight for button loss
        
    Returns:
        Tuple of (total_loss, loss_dict) where loss_dict contains individual losses
    """
    # Stick loss (MSE)
    stick_loss = nn.functional.mse_loss(predictions['sticks'], targets['sticks'])
    
    # Button loss (BCE with logits)
    button_loss = nn.functional.binary_cross_entropy_with_logits(
        predictions['buttons'], targets['buttons']
    )
    
    # Total loss
    total_loss = stick_weight * stick_loss + button_weight * button_loss
    
    loss_dict = {
        'total': total_loss,
        'stick': stick_loss,
        'button': button_loss
    }
    
    return total_loss, loss_dict
