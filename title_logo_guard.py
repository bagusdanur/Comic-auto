"""Detect illustrated multi-color decorative comic title logos so OCR does not mangle them."""
from __future__ import annotations

import cv2
import numpy as np


def is_decorative_title_logo(reference: np.ndarray, box: dict, surface: dict | None = None) -> bool:
    """Return True when `box` sits on a large multi-hue illustrated splash/title emblem.

    Comic chapter title logos (e.g. "The Girl I Saved Wants Me") are stylized
    graphic emblems with multi-color double outlines, gradients, hearts/crowns,
    and decorative swirls on a clean splash background. OCR typically detects
    only a broken fragment ("The ISaved"), and inpainting + typesetting over
    that fragment ruins the illustration.
    """
    if reference is None or reference.size == 0 or not box:
        return False
    ph, pw = reference.shape[:2]
    x, y, w, h = (int(box[k]) for k in ("x", "y", "width", "height"))
    if w < pw * 0.38 or h < 110:
        return False
    # Examine a padded window around the box to inspect the full graphic emblem
    pad_x = max(40, int(w * 0.25))
    pad_y = max(40, int(h * 0.50))
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(pw, x + w + pad_x), min(ph, y + h + pad_y)
    crop = reference[y0:y1, x0:x1]
    if crop.size == 0:
        return False

    # Title splash logos sit on a predominantly clean uniform background (usually white or black)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]], axis=0)
    bg_white_frac = float((border.min(axis=1) > 230).mean())
    bg_black_frac = float((border.max(axis=1) < 30).mean())
    if max(bg_white_frac, bg_black_frac) < 0.72:
        return False

    # Require rich multi-hue saturated artwork (e.g. blue + pink/purple/gold decorative lettering)
    sat_mask = (hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 60)
    sat_pixels = int(sat_mask.sum())
    if sat_pixels < max(1500, int(w * h * 0.04)):
        return False

    # Quantize hue into 12 bins (30 deg each) and check for >= 2 well-separated vivid hues
    hue_bins = ((hsv[:, :, 0][sat_mask].astype(int) + 7) // 15) % 12
    counts = np.bincount(hue_bins, minlength=12)
    strong_bins = [i for i, c in enumerate(counts) if c >= max(400, int(sat_pixels * 0.12))]
    # Merge adjacent hue bins (within 1 bin = 15 deg) into distinct hue families
    distinct = []
    for b_idx in strong_bins:
        if not any(min(abs(b_idx - d), 12 - abs(b_idx - d)) <= 1 for d in distinct):
            distinct.append(b_idx)
    if len(distinct) < 2:
        return False

    # Check if the colored graphic emblem extends notably beyond the OCR box
    # (partial OCR of a decorative logo) OR covers the whole wide splash width.
    ys, xs = np.nonzero(sat_mask)
    gx0, gx1 = int(xs.min()) + x0, int(xs.max()) + x0
    gy0, gy1 = int(ys.min()) + y0, int(ys.max()) + y0
    graphic_area = max(1, (gx1 - gx0) * (gy1 - gy0))
    ocr_area = max(1, w * h)
    extends_beyond = (
        graphic_area > ocr_area * 1.25
        or (gy1 - (y + h)) > 25
        or (gx1 - (x + w)) > 25
    )
    return bool(extends_beyond and (gx1 - gx0) >= pw * 0.50)
