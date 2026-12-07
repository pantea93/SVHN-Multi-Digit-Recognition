
import math
import numpy as np
import torch
from PIL import Image, ImageOps


def crop_house_number(image, digits, expansion=0.30):
    left = min(d["left"] for d in digits)
    top = min(d["top"] for d in digits)

    right = max(d["left"] + d["width"] for d in digits)
    bottom = max(d["top"] + d["height"] for d in digits)

    width = right - left
    height = bottom - top

    pad_x = width * expansion / 2
    pad_y = height * expansion / 2

    crop_left = max(0, math.floor(left - pad_x))
    crop_top = max(0, math.floor(top - pad_y))
    crop_right = min(image.width, math.ceil(right + pad_x))
    crop_bottom = min(image.height, math.ceil(bottom + pad_y))

    if crop_right <= crop_left or crop_bottom <= crop_top:
        raise ValueError("Invalid house-number crop")

    return image.crop(
        (crop_left, crop_top, crop_right, crop_bottom)
    )


def preprocess_house_number(image, target_size=64):
    image = image.convert("RGB")

    resized = ImageOps.contain(
        image,
        (target_size, target_size),
        method=Image.Resampling.BILINEAR
    )

    padded = ImageOps.pad(
        resized,
        (target_size, target_size),
        method=Image.Resampling.BILINEAR,
        color=(0, 0, 0),
        centering=(0.5, 0.5)
    )

    array = np.asarray(padded, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(
        array.transpose(2, 0, 1).copy()
    )

    return padded, tensor
