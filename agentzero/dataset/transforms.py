"""Video and input transformation utilities"""

from typing import Optional, Tuple
import cv2
import numpy as np


class VideoTransform:
    """Transform pipeline for video frames."""
    
    def __init__(
        self,
        resize: Optional[Tuple[int, int]] = None,
        normalize: bool = True,
        color_format: str = 'RGB'
    ):
        """Initialize video transform.
        
        Args:
            resize: Target (width, height) for resizing, or None to keep original
            normalize: Whether to normalize pixel values to [0, 1]
            color_format: Output color format ('RGB' or 'BGR')
        """
        self.resize = resize
        self.normalize = normalize
        self.color_format = color_format.upper()
        
        if self.color_format not in ['RGB', 'BGR']:
            raise ValueError(f"color_format must be 'RGB' or 'BGR', got {color_format}")
    
    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Apply transformations to a frame.
        
        Args:
            frame: Input frame (assumed to be BGR from OpenCV)
            
        Returns:
            Transformed frame
        """
        # Convert color format if needed
        if self.color_format == 'RGB':
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize if specified
        if self.resize is not None:
            frame = cv2.resize(frame, self.resize, interpolation=cv2.INTER_LINEAR)
        
        # Normalize if specified
        if self.normalize:
            frame = frame.astype(np.float32) / 255.0
        
        return frame


def sample_frames_uniform(total_frames: int, target_fps: float, source_fps: float) -> list[int]:
    """Sample frames uniformly to achieve target FPS.
    
    Args:
        total_frames: Total number of frames in video
        target_fps: Desired output frames per second
        source_fps: Source video frames per second
        
    Returns:
        List of frame indices to sample
    """
    if target_fps >= source_fps:
        # Keep all frames if target FPS is higher or equal
        return list(range(total_frames))
    
    # Calculate sampling interval
    interval = source_fps / target_fps
    
    # Sample frames
    sampled_indices = []
    current = 0.0
    while int(current) < total_frames:
        sampled_indices.append(int(current))
        current += interval
    
    return sampled_indices


def stack_frames(frames: list[np.ndarray]) -> np.ndarray:
    """Stack multiple frames along channel dimension.
    
    Args:
        frames: List of frames with shape (H, W, C)
        
    Returns:
        Stacked frames with shape (H, W, C * num_frames)
    """
    if not frames:
        raise ValueError("frames list is empty")
    
    return np.concatenate(frames, axis=-1)


def augment_frame(
    frame: np.ndarray,
    brightness_range: Tuple[float, float] = (0.8, 1.2),
    contrast_range: Tuple[float, float] = (0.8, 1.2),
    noise_std: float = 0.01,
    apply_probability: float = 0.5
) -> np.ndarray:
    """Apply random augmentations to a frame.
    
    Args:
        frame: Input frame (assumed to be float in [0, 1])
        brightness_range: Range for brightness adjustment
        contrast_range: Range for contrast adjustment
        noise_std: Standard deviation of Gaussian noise
        apply_probability: Probability of applying augmentations
        
    Returns:
        Augmented frame
    """
    if np.random.random() > apply_probability:
        return frame
    
    result = frame.copy()
    
    # Brightness adjustment
    if np.random.random() > 0.5:
        brightness_factor = np.random.uniform(*brightness_range)
        result = np.clip(result * brightness_factor, 0.0, 1.0)
    
    # Contrast adjustment
    if np.random.random() > 0.5:
        contrast_factor = np.random.uniform(*contrast_range)
        mean = result.mean()
        result = np.clip((result - mean) * contrast_factor + mean, 0.0, 1.0)
    
    # Add Gaussian noise
    if np.random.random() > 0.5 and noise_std > 0:
        noise = np.random.normal(0, noise_std, result.shape).astype(np.float32)
        result = np.clip(result + noise, 0.0, 1.0)
    
    return result


def normalize_stick_value(value: float, input_range: Tuple[float, float] = (-1.0, 1.0)) -> float:
    """Normalize stick value to [-1, 1] range.
    
    Args:
        value: Input stick value
        input_range: Expected input range
        
    Returns:
        Normalized value in [-1, 1]
    """
    min_val, max_val = input_range
    normalized = 2.0 * (value - min_val) / (max_val - min_val) - 1.0
    return np.clip(normalized, -1.0, 1.0)


def apply_deadzone(value: float, deadzone: float = 0.1) -> float:
    """Apply deadzone to stick value.
    
    Args:
        value: Input value in [-1, 1]
        deadzone: Deadzone threshold
        
    Returns:
        Value with deadzone applied
    """
    if abs(value) < deadzone:
        return 0.0
    
    # Scale remaining range
    sign = np.sign(value)
    scaled = (abs(value) - deadzone) / (1.0 - deadzone)
    return sign * scaled


class InputTransform:
    """Transform pipeline for controller inputs."""
    
    def __init__(
        self,
        apply_deadzone: bool = False,
        deadzone: float = 0.1,
        normalize_range: Optional[Tuple[float, float]] = None
    ):
        """Initialize input transform.
        
        Args:
            apply_deadzone: Whether to apply deadzone to stick values
            deadzone: Deadzone threshold
            normalize_range: Input range to normalize from, or None if already normalized
        """
        self.apply_deadzone = apply_deadzone
        self.deadzone = deadzone
        self.normalize_range = normalize_range
    
    def transform_stick(self, value: float) -> float:
        """Transform a stick value.
        
        Args:
            value: Input stick value
            
        Returns:
            Transformed value
        """
        # Normalize if needed
        if self.normalize_range is not None:
            value = normalize_stick_value(value, self.normalize_range)
        
        # Apply deadzone if needed
        if self.apply_deadzone:
            value = apply_deadzone(value, self.deadzone)
        
        return value
    
    def __call__(self, inputs: dict) -> dict:
        """Transform input dictionary.
        
        Args:
            inputs: Dictionary with input values
            
        Returns:
            Transformed inputs
        """
        result = inputs.copy()
        
        # Transform stick values
        stick_keys = ['lstick_x', 'lstick_y', 'rstick_x', 'rstick_y']
        for key in stick_keys:
            if key in result:
                result[key] = self.transform_stick(result[key])
        
        return result
