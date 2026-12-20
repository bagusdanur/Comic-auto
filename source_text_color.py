"""Estimate dominant RAW glyph fill, excluding its reconstructed background.

This is deliberately separate from bubble/background brightness. Color samples
must have been removed by cleaning and form repeated glyph-sized components.
"""
import cv2
import numpy as np


def source_text_color(reference, cleaned, box, include_mask=False):
    x, y, w, h = (int(box[k]) for k in ('x', 'y', 'width', 'height'))
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(reference.shape[1], x + w), min(reference.shape[0], y + h)
    raw = reference[y1:y2, x1:x2]
    back = cleaned[y1:y2, x1:x2]
    fallback = (255, 255, 255) if back.size and float(np.median(back)) < 100 else (0, 0, 0)
    result = {
        'color': fallback,
        'color_source': 'BACKGROUND_CONTRAST_FALLBACK',
        'color_confidence': 0.0,
        'fill_mode': 'solid',
    }
    if raw.size == 0 or raw.shape != back.shape:
        return result
    delta = np.max(np.abs(raw.astype(np.int16) - back.astype(np.int16)), axis=2)
    removed = delta > 25
    hsv = cv2.cvtColor(raw, cv2.COLOR_RGB2HSV)
    background_hsv = cv2.cvtColor(back, cv2.COLOR_RGB2HSV)
    hue_delta = np.abs(hsv[:, :, 0].astype(int) - background_hsv[:, :, 0].astype(int))
    hue_delta = np.minimum(hue_delta, 180 - hue_delta)
    # Antialiased black/white letters on colored surfaces have tinted edge pixels.
    # They are blends of the background, not chromatic glyph fill.
    distinct_color = (
        (background_hsv[:, :, 1] < 70)
        | (hue_delta > 9)
        | (hsv[:, :, 1].astype(int) > background_hsv[:, :, 1].astype(int) + 30)
    )
    chromatic = removed & distinct_color & (hsv[:, :, 1] > 12) & (hsv[:, :, 2] > 35)
    hue = ((hsv[:, :, 0].astype(int) + 5) // 10) % 18
    histogram = np.bincount(hue[chromatic], minlength=18)
    best = int(histogram.argmax())
    color_mask = chromatic & (hue == best)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(color_mask.astype(np.uint8))
    good = []
    for label in range(1, n):
        bx, by, bw, bh, area = stats[label]
        if area >= 3 and area < raw.shape[0] * raw.shape[1] * 0.25 and bh >= 3:
            good.append(label)
    pixels = np.isin(labels, good)
    count = int(np.count_nonzero(pixels))
    back_lum = float(np.median(back))
    back_sat = float(np.median(background_hsv[:, :, 1]))

    # Dark neutral glyph interiors take precedence over warm antialiased fringes.
    dark_core = removed & (hsv[:, :, 2] < 85) & (hsv[:, :, 1] < 95)
    if back_lum > 100 and dark_core.sum() > max(40, count * 1.4):
        style = {
            'color': (0, 0, 0),
            'color_source': 'RAW_DOMINANT_DARK_CORE',
            'color_confidence': round(float(dark_core.sum()) / max(1, int(removed.sum())), 3),
            'fill_mode': 'solid',
        }
        return glyph_effects(style, raw, back, dark_core, removed, include_mask)

    # Pure white glyph interiors on colored buttons/banners/dark surfaces take
    # precedence over pale tinted antialiased fringes (e.g. white text on light-blue UI button).
    light_core = removed & (hsv[:, :, 2] > 228) & (hsv[:, :, 1] < 36)
    dark_ink = removed & (hsv[:, :, 2] < 125)
    # Dark-filled letters with a white halo on pastel/lavender boxes have substantial dark_ink;
    # genuine white text on a colored button (e.g. POST DELET) has virtually zero dark_ink!
    _not_dark_with_halo = int(dark_ink.sum()) < max(16, int(light_core.sum() * 0.25))
    _is_mid_or_dark_bg = (back_lum < 232 or back_sat > 20) and _not_dark_with_halo
    if _is_mid_or_dark_bg and light_core.sum() > max(24, count * 1.05):
        style = {
            'color': (255, 255, 255),
            'color_source': 'RAW_DOMINANT_LIGHT_CORE',
            'color_confidence': round(float(light_core.sum()) / max(1, int(removed.sum())), 3),
            'fill_mode': 'solid',
        }
        return glyph_effects(style, raw, back, light_core, removed, include_mask)

    # Repeated components reject a lone patch of colored art in the OCR box.
    if len(good) >= 2 and count >= max(12, int(np.count_nonzero(removed) * 0.08)):
        samples = raw[pixels]
        fill = tuple(int(v) for v in np.median(samples, axis=0))
        # Reject pale fringe averages whose hue matches the colored background itself
        # when pure white core pixels exist (e.g. thin white UI text on pastel blue button).
        if _is_mid_or_dark_bg and back_sat >= 35 and light_core.sum() >= max(16, int(count * 0.45), int(dark_core.sum() * 1.3)):
            fill_hsv = cv2.cvtColor(np.uint8([[fill]]), cv2.COLOR_RGB2HSV)[0, 0]
            bg_hue = int(np.median(background_hsv[:, :, 0]))
            dh_bg = min(abs(int(fill_hsv[0]) - bg_hue), 180 - abs(int(fill_hsv[0]) - bg_hue))
            if dh_bg <= 18 and int(fill_hsv[1]) <= back_sat + 15:
                style = {
                    'color': (255, 255, 255),
                    'color_source': 'RAW_DOMINANT_LIGHT_CORE',
                    'color_confidence': round(float(light_core.sum()) / max(1, int(removed.sum())), 3),
                    'fill_mode': 'solid',
                }
                return glyph_effects(style, raw, back, light_core, removed, include_mask)
        # Low-luminance warm fringes around dark letters on pale balloons are
        # visually neutral ink; do not let a minority gold line tint the whole block.
        warm_dark = removed & (hsv[:, :, 2] < 65) & (hsv[:, :, 1] < 150)
        if back_lum > 170 and 5 <= best * 10 <= 30 and max(fill) < 140 and warm_dark.sum() > max(40, count * 0.35):
            style = {
                'color': (0, 0, 0),
                'color_source': 'RAW_DOMINANT_DARK_CORE',
                'color_confidence': 0.8,
                'fill_mode': 'solid',
                'color_correction_reason': 'DARK_WARM_CORE_ON_LIGHT_SURFACE',
            }
            return glyph_effects(style, raw, back, warm_dark, removed, include_mask)
        style = {
            'color': fill,
            'color_source': 'RAW_GLYPH_COLOR',
            'color_confidence': round(min(0.99, count / max(1, np.count_nonzero(chromatic))), 3),
            'fill_mode': 'solid',
        }
        return glyph_effects(style, raw, back, pixels, removed, include_mask)

    # RAW achromatic cores: preserve white lettering on light artwork with an
    # outline as well as black text on dark colored backgrounds.
    neutral = removed & (hsv[:, :, 1] < 70)
    dark = neutral & (hsv[:, :, 2] < 85)
    light = neutral & (hsv[:, :, 2] > 210)
    nd, nl = int(dark.sum()), int(light.sum())
    if max(nd, nl) >= max(12, int(removed.sum() * 0.15)):
        dominance = max(nd, nl) / max(1, nd + nl)
        if nd and nl and dominance < 0.58:
            fill = fallback
            source = 'RAW_GLYPH_NEUTRAL_CORE_TIEBREAK'
        else:
            fill = (255, 255, 255) if nl > nd else (0, 0, 0)
            source = 'RAW_GLYPH_NEUTRAL'
        style = {
            'color': fill,
            'color_source': source,
            'color_confidence': round(dominance, 3),
            'fill_mode': 'solid',
        }
        return glyph_effects(
            style, raw, back,
            light if nl > nd and source != 'RAW_GLYPH_NEUTRAL_CORE_TIEBREAK' else dark,
            removed, include_mask,
        )

    # Intentional neutral mid-gray lettering (e.g. social media handles/timestamps
    # like "@NAHI** · JUST NOW." or dimmed whisper/UI metadata on white cards).
    mid_gray = removed & (hsv[:, :, 1] < 38) & (hsv[:, :, 2] >= 85) & (hsv[:, :, 2] <= 210)
    mn, mlabels, mstats, _ = cv2.connectedComponentsWithStats(mid_gray.astype(np.uint8))
    mgood = [
        i for i in range(1, mn)
        if 3 <= mstats[i, 4] < raw.shape[0] * raw.shape[1] * 0.25 and mstats[i, 3] >= 3
    ]
    if len(mgood) >= 2:
        mpix = np.isin(mlabels, mgood)
        if int(mpix.sum()) >= max(12, int(removed.sum() * 0.20)):
            msamples = raw[mpix]
            mlums = msamples.mean(axis=1)
            # Sample stroke core (darker percentile on light bg, brighter on dark bg)
            q = 25 if back_lum >= 128 else 75
            core_v = int(round(float(np.percentile(mlums, q))))
            if back_lum >= 180:
                core_v = min(158, max(75, core_v))
            elif back_lum <= 75:
                core_v = max(120, min(215, core_v))
            if abs(core_v - back_lum) >= 45:
                style = {
                    'color': (core_v, core_v, core_v),
                    'color_source': 'RAW_GLYPH_NEUTRAL_GRAY',
                    'color_confidence': round(min(0.95, float(mpix.sum()) / max(1, int(removed.sum()))), 3),
                    'fill_mode': 'solid',
                }
                return glyph_effects(style, raw, back, mpix, removed, include_mask)
    return result


def glyph_effects(style, raw, back, pixels, removed, include_mask=False):
    """Measure effects only around repeated glyph cores; never sample the whole balloon."""
    core = pixels.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    valid = [i for i in range(1, n) if stats[i, 4] >= 6 and stats[i, 3] >= 4 and stats[i, 4] < core.size * 0.22]
    core = np.isin(labels, valid).astype(np.uint8)
    if include_mask:
        style['_glyph_mask'] = core
    style.update(outline_source='NONE', outline_confidence=0.0, outline_width_ratio=0.0, glow_radius_ratio=0.0, glow_opacity=0.0)
    if len(valid) < 2:
        return style
    heights = [stats[i, 3] for i in valid]
    height = float(np.median(heights))
    hsv = cv2.cvtColor(raw, cv2.COLOR_RGB2HSV)
    ring = cv2.dilate(core, np.ones((7, 7), np.uint8)) > 0
    ring &= ~core.astype(bool) & removed
    white = ring & (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 210)
    black = ring & (hsv[:, :, 2] < 55) & (hsv[:, :, 1] < 65)
    fill = np.array(style['color'])
    choices = [(white, (255, 255, 255)), (black, (0, 0, 0))]
    background_level = float(np.median(back))
    choices = [
        (m, c) for m, c in choices
        if not (c == (255, 255, 255) and background_level > 190)
        and not (c == (0, 0, 0) and background_level < 65)
    ]
    choices = [(m, c) for m, c in choices if np.max(np.abs(fill - np.array(c))) > 70]
    if choices:
        mask, color = max(choices, key=lambda item: int(item[0].sum()))
        support = sum(
            int(np.count_nonzero(mask & (cv2.dilate((labels == i).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0))) >= 3
            for i in valid
        )
        if support >= 2 and mask.sum() >= max(15, core.sum() * 0.08):
            distance = cv2.distanceTransform((1 - core).astype(np.uint8), cv2.DIST_L2, 3)
            width = float(np.percentile(distance[mask], 65))
            style.update(
                outline_color=color,
                outline_source='RAW_GLYPH_RING',
                outline_confidence=round(support / len(valid), 3),
                outline_width_ratio=round(min(0.16, max(0.025, width / height)), 4),
            )
            outer = (cv2.dilate((core.astype(bool) | mask).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~(core.astype(bool) | mask)
            glow = outer & removed & (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 35) & (hsv[:, :, 2] < 210)
            if color == (255, 255, 255) and glow.sum() > max(20, mask.sum() * 0.2):
                style.update(glow_color=color, glow_radius_ratio=0.10, glow_opacity=0.35)
    # Fit a smooth RGB trend to per-coordinate medians. Require broad coverage,
    # multiple repeated glyphs and strong fit, so artwork/noise stays solid.
    if style['color_source'] == 'RAW_GLYPH_COLOR':
        saturated = (hsv[:, :, 1] > 12) & (hsv[:, :, 2] > 35) & removed
        _, full_labels, full_stats, _ = cv2.connectedComponentsWithStats(saturated.astype(np.uint8))
        ids = [i for i in range(1, len(full_stats)) if 6 <= full_stats[i, 4] < core.size * 0.22 and full_stats[i, 3] >= 4]
        sample = np.isin(full_labels, ids)
        candidates = []
        if len(ids) >= 3 and sample.sum() >= 60:
            for name, axis in (('vertical', 0), ('horizontal', 1)):
                xs, vals = [], []
                for idx in range(sample.shape[axis]):
                    sl = raw[idx, sample[idx]] if axis == 0 else raw[sample[:, idx], idx]
                    if len(sl) >= 4:
                        xs.append(idx)
                        vals.append(np.median(sl, axis=0))
                if len(xs) < max(8, sample.shape[axis] * 0.35):
                    continue
                t = np.asarray(xs, dtype=float)
                t = (t - t.min()) / max(1.0, t.max() - t.min())
                y = np.asarray(vals, dtype=float)
                design = np.column_stack([np.ones_like(t), t])
                coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
                pred = design @ coef
                start, end = coef[0], coef[0] + coef[1]
                spread = float(np.linalg.norm(end - start))
                ss_res = float(np.sum((y - pred) ** 2))
                ss_tot = float(np.sum((y - y.mean(axis=0)) ** 2))
                r2 = 1.0 - ss_res / max(1e-6, ss_tot)
                if spread >= 55 and r2 >= 0.72:
                    candidates.append((r2 * spread, name, start, end, r2))
        if candidates:
            _, name, start, end, quality = max(candidates, key=lambda c: c[0])
            style.update(
                fill_mode='linear_gradient',
                gradient_axis=name,
                gradient_start=tuple(np.clip(start, 0, 255).astype(int).tolist()),
                gradient_end=tuple(np.clip(end, 0, 255).astype(int).tolist()),
                gradient_confidence=round(quality, 3),
            )
    return style


def harmonize_palette(styles):
    """Complete-link small colour clusters; distinct raw colours never inherit neighbours."""
    clusters = []
    for key, style in styles.items():
        if style.get('color_source') != 'RAW_GLYPH_COLOR' or style.get('fill_mode') != 'solid' or style.get('color_confidence', 0) < 0.55:
            continue
        color = np.array(style['color'], float)
        hsv = cv2.cvtColor(np.uint8([[style['color']]]), cv2.COLOR_RGB2HSV)[0, 0]
        for cluster in clusters:
            compatible = True
            for other in cluster:
                previous = styles[other]
                other_color = np.array(previous['color'], float)
                other_hsv = cv2.cvtColor(np.uint8([[previous['color']]]), cv2.COLOR_RGB2HSV)[0, 0]
                dh = abs(int(hsv[0]) - int(other_hsv[0]))
                dh = min(dh, 180 - dh)
                if np.linalg.norm(color - other_color) > 40 or dh > 8:
                    compatible = False
                    break
            if compatible:
                cluster.append(key)
                break
        else:
            clusters.append([key])
    for cluster in clusters:
        if len(cluster) < 2:
            continue
        canonical = tuple(np.median([styles[k]['color'] for k in cluster], axis=0).astype(int).tolist())
        for key in cluster:
            styles[key]['sampled_color'] = styles[key]['color']
            styles[key]['color'] = canonical
            styles[key]['palette_source'] = 'SIMILAR_RAW_COLORS_ON_PAGE'
            styles[key]['palette_members'] = len(cluster)
    return styles
