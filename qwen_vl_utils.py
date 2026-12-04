"""
Qwen VL Utility Functions
Based on the official Qwen VL examples
"""

from typing import Dict, List
import torch
from PIL import Image


def process_vision_info(messages: List[Dict]) -> tuple:
    """
    Process vision information from messages for Qwen VL models.
    
    Args:
        messages: List of message dictionaries containing content with images/videos
        
    Returns:
        tuple: (image_inputs, video_inputs) where each is a list of processed inputs
    """
    image_inputs = []
    video_inputs = []
    
    for message in messages:
        if isinstance(message, dict) and "content" in message:
            for content_item in message["content"]:
                if isinstance(content_item, dict):
                    content_type = content_item.get("type", "")
                    
                    # Handle standard image keys
                    if "image" in content_item:
                        image_path = content_item["image"]
                        if isinstance(image_path, str):
                            image = Image.open(image_path).convert("RGB")
                            image_inputs.append(image)
                        elif isinstance(image_path, Image.Image):
                            image_inputs.append(image_path)
                        continue
                    
                    # Handle text types (skip)
                    if content_type == "text":
                        continue
                    
                    # Handle standard "image" type
                    if content_type == "image" or content_type.startswith("image"):
                        # May have explicit image field or the type itself is the path
                        if "image" in content_item:
                            image_path = content_item["image"]
                            if isinstance(image_path, str):
                                image = Image.open(image_path).convert("RGB")
                                image_inputs.append(image)
                            elif isinstance(image_path, Image.Image):
                                image_inputs.append(image_path)
                        continue
                    
                    # Handle direct path case: {"type": "/path/to/image.jpg"}
                    # This is the pattern used in the codebase
                    if isinstance(content_type, str):
                        # Try to open it as an image file
                        try:
                            # Check if it looks like a file path
                            if '/' in content_type or '\\' in content_type or content_type.endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.gif', '.JPEG', '.JPG', '.PNG')):
                                image = Image.open(content_type).convert("RGB")
                                image_inputs.append(image)
                        except Exception as e:
                            # Not a valid image path, skip silently
                            pass
                            
                    # Handle video types (placeholder for future)
                    if content_type == "video":
                        # Qwen VL 2.5 supports video, but we'll keep this simple for now
                        pass
    
    return image_inputs, video_inputs


def fetch_image(image_url_or_path: str) -> Image.Image:
    """
    Fetch an image from a URL or local path.
    
    Args:
        image_url_or_path: URL or local file path
        
    Returns:
        PIL Image object
    """
    if image_url_or_path.startswith(('http://', 'https://')):
        import requests
        from io import BytesIO
        
        response = requests.get(image_url_or_path)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(image_url_or_path).convert("RGB")
    
    return image


def smart_resize(image: Image.Image, max_pixels: int = 1280 * 28 * 28) -> Image.Image:
    """
    Resize image while maintaining aspect ratio and staying within max_pixels.
    
    Args:
        image: PIL Image
        max_pixels: Maximum number of pixels (default from Qwen VL config)
        
    Returns:
        Resized PIL Image
    """
    width, height = image.size
    total_pixels = width * height
    
    if total_pixels > max_pixels:
        scale = (max_pixels / total_pixels) ** 0.5
        new_width = int(width * scale)
        new_height = int(height * scale)
        image = image.resize((new_width, new_height), Image.LANCZOS)
    
    return image
