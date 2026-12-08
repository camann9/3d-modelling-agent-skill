#!/usr/bin/env python3
"""
Reference Photo Normalizer & Edge Feature Extractor.
Flattens micro-textures (siding lines, grass texture, sun glare) using bilateral filtering
and extracts clean structural architectural edge maps (Canny & LSD) for robust visual diffing.
"""

import os
import sys
import numpy as np
import cv2

def normalize_photo(
    image_path: str,
    output_dir: str,
    bilateral_d: int = 15,
    bilateral_sigma_color: float = 75.0,
    bilateral_sigma_space: float = 75.0,
    canny_thresh1: float = 50.0,
    canny_thresh2: float = 150.0,
    clutter_masks: list = None,
) -> dict:
    """
    Processes a reference photograph:
    1. Color flattening with a 2-stage bilateral filter.
    2. Masks out foreground occluders/clutter polygons if specified.
    3. Extracts clean structural architectural edge lines.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    H, W = img.shape[:2]
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    # 1. Bilateral filter for texture flattening while preserving architectural boundary edges
    # Repeated 2-stage pass for smooth planar regions
    flattened = cv2.bilateralFilter(img, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)
    flattened = cv2.bilateralFilter(flattened, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)

    # 2. Optional foreground clutter mask (vehicles, foliage, temporary obstructions)
    mask = np.ones((H, W), dtype=np.uint8) * 255
    if clutter_masks:
        for poly in clutter_masks:
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 0)

    # 3. Structural Edge Extraction
    gray = cv2.cvtColor(flattened, cv2.COLOR_BGR2GRAY)
    blurred_gray = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blurred_gray, canny_thresh1, canny_thresh2)

    # Apply clutter mask to edges
    masked_edges = cv2.bitwise_and(edges, edges, mask=mask)
    masked_flattened = cv2.bitwise_and(flattened, flattened, mask=mask)

    # File paths
    flattened_path = os.path.join(output_dir, f"{base_name}_flattened.png")
    edges_path = os.path.join(output_dir, f"{base_name}_edges.png")
    masked_path = os.path.join(output_dir, f"{base_name}_masked.png")

    cv2.imwrite(flattened_path, flattened)
    cv2.imwrite(edges_path, masked_edges)
    cv2.imwrite(masked_path, masked_flattened)

    return {
        "flattened": flattened_path,
        "edges": edges_path,
        "masked": masked_path,
        "dimensions": (W, H)
    }

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python photo_normalizer.py <reference_image.png> <output_dir>")
        sys.exit(1)

    res = normalize_photo(sys.argv[1], sys.argv[2])
    print(f"Photo normalized successfully:")
    print(f" - Flattened: {res['flattened']}")
    print(f" - Edges: {res['edges']}")
    print(f" - Masked: {res['masked']}")
