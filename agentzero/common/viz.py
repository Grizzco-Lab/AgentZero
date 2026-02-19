"""Visualization utilities for overlaying inputs on video frames"""

from typing import Optional, Tuple
import cv2
import numpy as np


def draw_stick(
    img: np.ndarray,
    center: Tuple[int, int],
    stick_x: float,
    stick_y: float,
    radius: int = 30,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """Draw a controller stick position on an image.
    
    Args:
        img: Image to draw on (modified in-place)
        center: Center position (x, y) for the stick
        stick_x: Stick X position (-1.0 to 1.0)
        stick_y: Stick Y position (-1.0 to 1.0)
        radius: Radius of the stick indicator
        color: Color in BGR format
        thickness: Line thickness
        
    Returns:
        Modified image
    """
    # Draw outer circle
    cv2.circle(img, center, radius, color, thickness)
    
    # Draw stick position (inverted Y for screen coordinates)
    stick_pos = (
        int(center[0] + stick_x * radius * 0.8),
        int(center[1] - stick_y * radius * 0.8)  # Inverted Y
    )
    cv2.circle(img, stick_pos, radius // 4, color, -1)
    
    # Draw center dot
    cv2.circle(img, center, 2, color, -1)
    
    return img


def draw_button(
    img: np.ndarray,
    position: Tuple[int, int],
    label: str,
    pressed: bool,
    size: int = 25,
    color_on: Tuple[int, int, int] = (0, 255, 0),
    color_off: Tuple[int, int, int] = (100, 100, 100)
) -> np.ndarray:
    """Draw a button indicator on an image.
    
    Args:
        img: Image to draw on (modified in-place)
        position: Position (x, y) for the button
        label: Button label text
        pressed: Whether button is pressed
        size: Size of the button indicator
        color_on: Color when pressed (BGR)
        color_off: Color when not pressed (BGR)
        
    Returns:
        Modified image
    """
    color = color_on if pressed else color_off
    thickness = -1 if pressed else 2
    
    # Draw circle
    cv2.circle(img, position, size // 2, color, thickness)
    
    # Draw label
    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
    text_pos = (
        position[0] - text_size[0] // 2,
        position[1] + text_size[1] // 2
    )
    cv2.putText(
        img, label, text_pos,
        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
        (255, 255, 255), 1, cv2.LINE_AA
    )
    
    return img


def overlay_inputs(
    img: np.ndarray,
    inputs: dict,
    position: str = "bottom-left",
    alpha: float = 0.7
) -> np.ndarray:
    """Overlay controller inputs on a video frame.
    
    Args:
        img: Video frame (BGR format)
        inputs: Dictionary with input values
        position: Overlay position ('bottom-left', 'bottom-right', etc.)
        alpha: Transparency of overlay background
        
    Returns:
        Frame with overlaid inputs
    """
    h, w = img.shape[:2]
    result = img.copy()
    
    # Create semi-transparent overlay background
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Determine base position
    if position == "bottom-left":
        base_x, base_y = 20, h - 150
    elif position == "bottom-right":
        base_x, base_y = w - 200, h - 150
    elif position == "top-left":
        base_x, base_y = 20, 150
    else:  # top-right
        base_x, base_y = w - 200, 150
    
    # Draw sticks
    lstick_x = inputs.get('lstick_x', 0.0)
    lstick_y = inputs.get('lstick_y', 0.0)
    rstick_x = inputs.get('rstick_x', 0.0)
    rstick_y = inputs.get('rstick_y', 0.0)
    
    draw_stick(result, (base_x + 40, base_y + 40), lstick_x, lstick_y)
    draw_stick(result, (base_x + 130, base_y + 40), rstick_x, rstick_y)
    
    # Draw buttons in a compact layout
    button_layout = {
        'a': (base_x + 110, base_y + 100),
        'b': (base_x + 135, base_y + 85),
        'x': (base_x + 85, base_y + 85),
        'y': (base_x + 110, base_y + 70),
        'l': (base_x + 20, base_y),
        'r': (base_x + 160, base_y),
        'zl': (base_x + 20, base_y + 120),
        'zr': (base_x + 160, base_y + 120),
    }
    
    for button, pos in button_layout.items():
        pressed = bool(inputs.get(button, 0))
        draw_button(result, pos, button.upper(), pressed, size=20)
    
    return result


def put_text_with_background(
    img: np.ndarray,
    text: str,
    position: Tuple[int, int],
    font_scale: float = 0.6,
    color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    padding: int = 5
) -> np.ndarray:
    """Draw text with a background rectangle.
    
    Args:
        img: Image to draw on
        text: Text to draw
        position: Bottom-left position of text
        font_scale: Font scale
        color: Text color (BGR)
        bg_color: Background color (BGR)
        padding: Padding around text
        
    Returns:
        Modified image
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    
    # Draw background rectangle
    x, y = position
    cv2.rectangle(
        img,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + baseline + padding),
        bg_color,
        -1
    )
    
    # Draw text
    cv2.putText(
        img, text, position, font, font_scale,
        color, thickness, cv2.LINE_AA
    )
    
    return img
