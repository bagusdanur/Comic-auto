"""Find a genuinely enclosed speech balloon (light, dark spiky, or colored)."""
import cv2
import numpy as np


def _split_merged_bubbles(mask, a, b, box, others):
    """Separate connected multi-bubbles cleanly along the midpoint between text boxes."""
    x, y, w, h = (int(box[k]) for k in ('x', 'y', 'width', 'height'))
    cx, cy = x + w / 2.0 - a, y + h / 2.0 - b
    mh, mw = mask.shape
    ys_grid, xs_grid = None, None
    for other in others:
        ox, oy, ow, oh = (int(other[k]) for k in ('x', 'y', 'width', 'height'))
        l, t = max(0, ox - a - 6), max(0, oy - b - 6)
        r, bt = min(mw, ox + ow - a + 6), min(mh, oy + oh - b + 6)
        if r <= l or bt <= t:
            continue
        if np.count_nonzero(mask[t:bt, l:r]) > 0:
            ocx, ocy = ox + ow / 2.0 - a, oy + oh / 2.0 - b
            vx, vy = ocx - cx, ocy - cy
            dist = float(np.hypot(vx, vy))
            if dist > 20.0:
                if ys_grid is None:
                    ys_grid, xs_grid = np.ogrid[:mh, :mw]
                mx, my = (cx + ocx) / 2.0, (cy + ocy) / 2.0
                proj = (xs_grid - mx) * (vx / dist) + (ys_grid - my) * (vy / dist)
                mask[proj > -6.0] = 0
        mask[t:bt, l:r] = 0
    return mask


def _erode_with_margin(mask, min_area_ratio=0.28):
    """Erode bubble interior proportionally so text keeps comfortable breathing room."""
    orig_area = int(np.count_nonzero(mask))
    if orig_area == 0:
        return mask
    ys, xs = np.nonzero(mask)
    span = min(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1))
    target = max(15, min(31, int(round(span * 0.105)) | 1))
    for k in range(target, 7, -2):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        eroded = cv2.erode(mask, kernel)
        if int(np.count_nonzero(eroded)) >= orig_area * min_area_ratio:
            return eroded
    return cv2.erode(mask, np.ones((9, 9), np.uint8))


def _keep_seed_component(mask, x, y, w, h, a, b):
    """Keep only the connected component overlapping the source text box."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return mask
    best_lab, best_ov = 0, 0
    y0, y1 = max(0, y - b), min(mask.shape[0], y + h - b)
    x0, x1 = max(0, x - a), min(mask.shape[1], x + w - a)
    for lab in range(1, n):
        ov = int(np.count_nonzero(labels[y0:y1, x0:x1] == lab))
        if ov > best_ov:
            best_lab, best_ov = lab, ov
    if best_lab:
        return ((labels == best_lab).astype(np.uint8)) * 255
    return mask


def _covers_raw_box(bounds, submask, box, min_frac=0.80):
    x1, y1, x2, y2 = bounds
    rx1 = max(0, int(box["x"]) - x1)
    ry1 = max(0, int(box["y"]) - y1)
    rx2 = min(submask.shape[1], int(box["x"] + box["width"]) - x1)
    ry2 = min(submask.shape[0], int(box["y"] + box["height"]) - y1)
    if rx2 <= rx1 or ry2 <= ry1:
        return False
    raw_area = max(1, int(box["width"]) * int(box["height"]))
    covered = int((submask[ry1:ry2, rx1:rx2] > 0).sum())
    if (covered / raw_area) < min_frac:
        return False
    # Also reject partial gradient floods whose mask centroid drifts far off RAW text center
    # while barely covering one side of the RAW box (e.g. ornate gradient frames)
    ys, xs = np.nonzero(submask > 0)
    if len(xs):
        mcx = x1 + float(xs.mean())
        mcy = y1 + float(ys.mean())
        rcx = float(box["x"]) + float(box["width"]) / 2.0
        rcy = float(box["y"]) + float(box["height"]) / 2.0
        if abs(mcx - rcx) > max(45.0, float(box["width"]) * 0.35) or abs(mcy - rcy) > max(45.0, float(box["height"]) * 0.45):
            # Only allow large shift if mask genuinely surrounds RAW cleanly on all 4 sides
            pad_top = int(box["y"]) - y1
            pad_bot = y2 - int(box["y"] + box["height"])
            pad_left = int(box["x"]) - x1
            pad_right = x2 - int(box["x"] + box["width"])
            if min(pad_top, pad_bot, pad_left, pad_right) < 8:
                return False
    return True


def enclosed_bubble_mask(reference, box, others):
    x, y, w, h = (int(box[k]) for k in ('x', 'y', 'width', 'height'))
    ph, pw = reference.shape[:2]
    for px_mul, py_mul, min_px, min_py in ((0.65, 1.3, 100, 110), (1.3, 2.8, 200, 360)):
        px = max(min_px, round(w * px_mul))
        py = max(min_py, round(h * py_mul))
        a, b = max(0, x - px), max(0, y - py)
        c, d = min(pw, x + w + px), min(ph, y + h + py)
        crop = reference[b:d, a:c]
        if crop.size == 0:
            return None

        # 1) Standard light bubble interior
        light = ((crop.min(axis=2) > 215) & (np.ptp(crop, axis=2) < 32)).astype(np.uint8)
        light = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(light)
        best = None
        clipped_candidate = False
        for label in range(1, n):
            sx, sy, sw, sh, area = stats[label]
            overlap = np.count_nonzero(labels[y - b:y + h - b, x - a:x + w - a] == label)
            if overlap < w * h * 0.35 or area < w * h * 0.5:
                continue
            if sx == 0 or sy == 0 or sx + sw >= c - a or sy + sh >= d - b:
                clipped_candidate = True
                continue
            if best is None or overlap > best[0]:
                best = (overlap, label)

        if best is not None:
            mask = (labels == best[1]).astype(np.uint8) * 255
            strict_area = int(stats[best[1], 4])
            loose = ((crop.min(axis=2) > 188) & (np.ptp(crop, axis=2) < 62)).astype(np.uint8)
            _, loose_lab = cv2.connectedComponents(loose)
            seeds = np.unique(loose_lab[mask > 0])
            seeds = seeds[seeds > 0]
            if len(seeds):
                grown = np.isin(loose_lab, seeds).astype(np.uint8) * 255
                gy, gx = np.where(grown)
                touches = len(gx) and (gx.min() == 0 or gy.min() == 0 or gx.max() >= c - a - 1 or gy.max() >= d - b - 1)
                if not touches and np.count_nonzero(grown) <= strict_area * 1.8:
                    mask = grown
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
            mask = _split_merged_bubbles(mask, a, b, box, others)
            mask = _keep_seed_component(mask, x, y, w, h, a, b)
            mask = _erode_with_margin(mask)
            mask = _keep_seed_component(mask, x, y, w, h, a, b)
            yy, xx = np.where(mask)
            if len(xx):
                l, t, r, bt = int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)
                _cand = ((a + l, b + t, a + r, b + bt), mask[t:bt, l:r])
                if _covers_raw_box(_cand[0], _cand[1], box):
                    return _cand

        # 2) Enclosed DARK bubble (e.g. black spiky shout bubbles with white text)
        box_crop = crop[max(0, y - b):min(d - b, y + h - b), max(0, x - a):min(c - a, x + w - a)]
        if box_crop.size and float(np.median(box_crop)) < 95:
            # Use grayscale luminance (< 92) instead of max(RGB) < 60 so dark-red,
            # dark-purple, and dark-navy gradient spiky bubbles are detected cleanly!
            dark = (cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) < 92).astype(np.uint8)
            # Fill white text holes inside the dark bubble, then open with a 15px disk
            # so thin panel borders & spiky outer needles detach from the solid bubble core.
            dark_closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            dark_core = cv2.morphologyEx(dark_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            dn, dlabels, dstats, _ = cv2.connectedComponentsWithStats(dark_core)
            dbest = None
            for label in range(1, dn):
                sx, sy, sw, sh, area = dstats[label]
                # Allow touching the actual page border (a==0 / c==pw), just not an internal crop edge
                touches_internal = (
                    (sx == 0 and a > 0) or (sy == 0 and b > 0)
                    or (sx + sw >= c - a and c < pw) or (sy + sh >= d - b and d < ph)
                )
                if touches_internal:
                    continue
                overlap = np.count_nonzero(dlabels[y - b:y + h - b, x - a:x + w - a] == label)
                if overlap < w * h * 0.30 or area < w * h * 0.65 or area > w * h * 10.0:
                    continue
                if dbest is None or overlap > dbest[0]:
                    dbest = (overlap, label)
            if dbest is not None:
                mask = (dlabels == dbest[1]).astype(np.uint8) * 255
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
                mask = _split_merged_bubbles(mask, a, b, box, others)
                mask = _keep_seed_component(mask, x, y, w, h, a, b)
                mask = _erode_with_margin(mask, min_area_ratio=0.22)
                mask = _keep_seed_component(mask, x, y, w, h, a, b)
                yy, xx = np.where(mask)
                if len(xx):
                    l, t, r, bt = int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)
                    _cand = ((a + l, b + t, a + r, b + bt), mask[t:bt, l:r])
                    if _covers_raw_box(_cand[0], _cand[1], box, min_frac=0.65):
                        return _cand

        if not clipped_candidate:
            break
    return None
