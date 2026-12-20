"""RAW typography cues & multi-family font routing for V5 comic typesetting."""
from __future__ import annotations

import re
from pathlib import Path
import cv2
import numpy as np
from source_text_color import source_text_color

# SINGLE_FONT_MODE: 1 font saja seperti awal (CC Wild Words Roman).
SINGLE_FONT_MODE = True

_TL_NOTE_RE = re.compile(r"^\s*(?:TL/?N|T/N|PR/?N|ED|TS|QC|NOTE|SHADOWI|6TRI|[A-Z0-9_]{2,10})\s*:\s*\S", re.I)
_UI_TEXT_RE = re.compile(
    r"(@[A-Za-z0-9_*]+|"
    r"\b(?:JUST NOW|YEARS?\s+AGO|DAYS?\s+AGO|HOURS?\s+AGO|MINS?\s+AGO|POST\s+DELET|DELETED|"
    r"ENTERTAINMENT|NOTIF|SEARCH|LOGIN|SIGN\s*UP|ONLINE|OFFLINE|BLOCKED|FOLLOW|"
    r"WOMEN'?S\s+CLOTHES|MEN'?S\s+CLOTHES|NOTICE\s+IS\s+UP)\b|"
    r"\b\d{1,2}:\d{2}\s*(?:AM|PM)?\b|\u00b7)",
    re.I,
)
_CAPTION_IMPACT_RE = re.compile(
    r"^\s*(?:TO\s+BE\s+CONTINUED\.?|END\s+OF\s+SEASON|PROLOGUE|EPILOGUE|CHAPTER\s+\d+|"
    r"\u203b?\s*IMAGINATION|FLASHBACK|NEXT\s+DAY|LATER|MEANWHILE)\s*$",
    re.I,
)


def source_typography(reference, cleaned, box, semantic_style="dialogue"):
    x, y, w, h = (int(box[k]) for k in ('x', 'y', 'width', 'height'))
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(reference.shape[1], x + w), min(reference.shape[0], y + h)
    raw = reference[y1:y2, x1:x2]
    back = cleaned[y1:y2, x1:x2]
    semantic_style = (
        semantic_style
        if semantic_style in {'dialogue', 'narration', 'thought', 'shout', 'sfx', 'chat'}
        else 'dialogue'
    )
    result = {
        'semantic_style': semantic_style,
        'font_variant': 'regular',
        'style_source': 'semantic_fallback',
        'style_confidence': 0.60,
        'raw_bold_score': 0.0,
        'raw_italic_score': 0.0,
        'raw_glyph_height': 0.0,
        'raw_glyph_aspect': 0.0,
        'raw_condensed_bold': False,
    }
    if semantic_style == 'thought':
        result.update(font_variant='italic', style_confidence=0.76)
    elif semantic_style == 'shout':
        result.update(font_variant='bold_italic', style_confidence=0.72)
    elif semantic_style in {'sfx', 'chat'}:
        result.update(font_variant='bold', style_confidence=0.76)
    if raw.size == 0 or raw.shape != back.shape:
        return result

    background = np.median(back.reshape(-1, 3), axis=0)
    contrast = np.max(np.abs(raw.astype(np.int16) - background.astype(np.int16)), axis=2) > 52
    gray = np.mean(raw, axis=2)
    background_gray = float(np.mean(background))
    if background_gray >= 170:
        contrast &= gray < background_gray - 38
    elif background_gray <= 90:
        contrast &= gray > background_gray + 38
    n, labels, stats, _ = cv2.connectedComponentsWithStats(contrast.astype(np.uint8))
    keep = []
    for label in range(1, n):
        _, _, cw, ch, area = stats[label]
        if 3 <= area <= raw.shape[0] * raw.shape[1] * 0.22 and ch >= 3:
            keep.append(label)
    ink = np.isin(labels, keep).astype(np.uint8)
    glyph = source_text_color(reference, cleaned, box, include_mask=True).get("_glyph_mask")
    if glyph is not None and glyph.sum() >= 30:
        ink = glyph
    if int(ink.sum()) < 30:
        return result

    distance = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    radii = distance[distance > 0]
    bold_score = float(np.percentile(radii, 80))
    _, _, glyph_stats, _ = cv2.connectedComponentsWithStats(ink)
    valid_glyphs = [row for row in glyph_stats[1:] if row[4] >= 6 and row[3] >= 6 and row[2] >= 2]
    glyph_heights = [row[3] for row in valid_glyphs]
    glyph_aspects = [row[3] / max(1.0, float(row[2])) for row in valid_glyphs if row[3] >= 10]
    cue_height = float(np.median(glyph_heights)) if glyph_heights else float(h)
    # 75th percentile captures uppercase cap height (ignoring short punctuation like commas/dots)
    cap_height = float(np.percentile(glyph_heights, 75)) if len(glyph_heights) >= 3 else cue_height
    glyph_aspect = float(np.median(glyph_aspects)) if len(glyph_aspects) >= 3 else 0.0
    result['raw_glyph_height'] = round(cap_height, 1)
    result['raw_glyph_aspect'] = round(glyph_aspect, 3)

    edges = cv2.Canny(ink * 255, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=max(5, round(cue_height / 5)),
        minLineLength=max(6, round(cue_height * 0.35)),
        maxLineGap=3,
    )
    slants = []
    if lines is not None:
        if lines.ndim == 3:
            lines = lines[:, 0]
        for x0, y0, x3, y3 in lines:
            dy = y3 - y0
            dx = x3 - x0
            if abs(dy) >= max(6, cue_height * 0.35) and abs(dx) <= abs(dy) * 0.75:
                slants.append(dx / dy)
    italic_score = abs(float(np.median(slants))) if len(slants) >= 2 else 0.0
    result['raw_bold_score'] = round(bold_score, 3)
    result['raw_italic_score'] = round(italic_score, 3)

    # Heavy condensed display captions (common in Korean webtoon narration):
    # tall aspect ratio + thick vertical stems.
    condensed_bold = bool(
        cap_height >= 24.0 and bold_score >= 2.35 and glyph_aspect >= 1.50
    )
    result['raw_condensed_bold'] = condensed_bold

    raw_italic = len(slants) >= 4 and italic_score >= 0.22
    raw_bold = bold_score >= 2.25
    variant = (
        'bold_italic' if raw_italic and raw_bold
        else 'italic' if raw_italic
        else 'bold' if raw_bold
        else 'regular'
    )
    confidence = min(0.95, 0.68 + (len(slants) >= 3) * 0.08 + abs(bold_score - 2.25) * 0.05)
    if semantic_style in {'sfx', 'chat'} and variant == 'regular':
        variant = 'bold'
    result.update(font_variant=variant, style_source='raw_visual', style_confidence=round(confidence, 3))
    return result


def _classify_comic_font_profile_varied(group, surface, typography, reference, cleaned_reference, has_enclosed_bubble=False):
    """Disciplined 6-category comic font routing matching RAW visual roles cleanly.

    Categories:
      1. dialogue (white speech bubbles) -> CC Wild Words Roman (uniform, never random bold/condensed!)
      2. thought (inner monologue)       -> CC Wild Words Italic
      3. shout (intense/spiky speech)    -> CC Wild Words Bold Italic (or Anton on black spiky impact)
      4. narration_heavy (borderless)    -> BarlowCondensed-ExtraBold (or Anton on short chapter captions)
      5. handwritten / sfx_casual        -> PatrickHand-Regular (mixed-case side comments & light SFX)
      6. ui / tl_note                    -> Barlow-Medium / Barlow-Bold
    """
    src_text = str(group.get('text') or '').strip()
    semantic = str(group.get('style') or typography.get('semantic_style') or 'dialogue').lower()
    surface_type = str(surface.get('surface_type') or 'BUBBLE_FLAT')
    b = group.get('bbox') or {}
    bw, bh = int(b.get('width', 0)), int(b.get('height', 0))
    raw_h = float(typography.get('raw_glyph_height') or 0.0)
    bold_score = float(typography.get('raw_bold_score') or 0.0)
    condensed_bold = bool(typography.get('raw_condensed_bold'))

    letters = [c for c in src_text if c.isalpha()]
    upper_ratio = (sum(c.isupper() for c in letters) / len(letters)) if letters else 1.0
    is_mixed_case = len(letters) >= 3 and upper_ratio < 0.55

    y0, y1 = max(0, int(b.get('y', 0))), min(cleaned_reference.shape[0], int(b.get('y', 0)) + bh)
    x0, x1 = max(0, int(b.get('x', 0))), min(cleaned_reference.shape[1], int(b.get('x', 0)) + bw)
    bg_crop = cleaned_reference[y0:y1, x0:x1]
    bg_lum = float(np.median(bg_crop)) if bg_crop.size else 255.0
    is_dark_bubble = bg_lum < 75.0

    # 1) Scanlator TL notes in margin (e.g. "SHADOWI: ...", "6TRI: ...")
    if not has_enclosed_bubble and _TL_NOTE_RE.match(src_text):
        prefix = src_text.split(':', 1)[0].strip().upper()
        if prefix in {'SHADOWI', '6TRI', 'TL', 'TLN', 'TL/N', 'T/N', 'PR', 'PRN', 'ED', 'TS', 'QC', 'NOTE'} or (
            raw_h > 0 and raw_h <= 18.0 and bh <= 110
        ):
            return {
                'font_variant': 'ui_regular',
                'style_source': 'TL_NOTE_SANS',
                'case_mode': 'preserve',
                'profile': 'tl_note',
                'alignment': 'left',
            }

    # 2) Social media / phone / search bar / button UI
    is_ui = (
        bool(_UI_TEXT_RE.search(src_text))
        or (surface_type == 'BUBBLE_COLORED' and not has_enclosed_bubble and bh <= 75)
    )
    if is_ui and not is_dark_bubble:
        is_muted_meta = ('@' in src_text and ('AGO' in src_text.upper() or 'JUST NOW' in src_text.upper() or '\u00b7' in src_text))
        variant = 'ui_regular' if (is_muted_meta or (raw_h > 0 and raw_h < 18.0 and bold_score < 2.0)) else 'ui_bold'
        return {
            'font_variant': variant,
            'style_source': 'UI_SANS',
            'case_mode': 'upper' if upper_ratio >= 0.75 else 'preserve',
            'profile': 'ui',
            'alignment': 'left' if ('@' in src_text or 'TROLL' in src_text.upper() or 'CLOTHES' in src_text.upper()) else 'center',
        }

    # 3) Dark spiky shout bubbles ("NOT MARRIED!", "NO BOYFRIEND...!") -> bold impact
    if is_dark_bubble and semantic in {'shout', 'sfx', 'dialogue'} and not is_mixed_case:
        return {
            'font_variant': 'display_impact',
            'style_source': 'DARK_SHOUT_IMPACT',
            'case_mode': 'upper',
            'profile': 'shout_dark',
            'alignment': 'center',
        }

    # 4) Borderless heavy condensed narration / chapter captions ONLY
    #    (Never promote ordinary dialogue speech bubbles into condensed narration!)
    if _CAPTION_IMPACT_RE.match(src_text):
        return {
            'font_variant': 'display_impact',
            'style_source': 'CHAPTER_CAPTION_IMPACT',
            'case_mode': 'upper',
            'profile': 'narration_heavy',
            'alignment': 'center',
        }
    if (
        not has_enclosed_bubble
        and not is_mixed_case
        and semantic == 'narration'
        and (condensed_bold or (bold_score >= 2.35 and raw_h >= 22.0 and bw >= 200))
    ):
        return {
            'font_variant': 'narration_heavy',
            'style_source': 'RAW_CONDENSED_NARRATION',
            'case_mode': 'upper',
            'profile': 'narration_heavy',
            'alignment': 'center',
        }

    # 5) Casual handwritten mixed-case side comments outside bubbles
    if is_mixed_case and semantic != 'sfx' and not has_enclosed_bubble:
        return {
            'font_variant': 'handwritten',
            'style_source': 'RAW_HANDWRITTEN_MIXED_CASE',
            'case_mode': 'preserve',
            'profile': 'handwritten',
            'alignment': 'center',
        }

    # 6) SFX (Sound Effects)
    if semantic == 'sfx':
        return {
            'font_variant': 'handwritten' if is_mixed_case else 'bold_italic',
            'style_source': 'RAW_SFX_CASUAL' if is_mixed_case else 'RAW_SFX_IMPACT',
            'case_mode': 'preserve' if is_mixed_case else 'upper',
            'profile': 'sfx',
            'alignment': 'center',
        }

    # 7) Thoughts / Inner monologue -> ALWAYS Italic!
    if semantic == 'thought':
        return {
            'font_variant': 'italic',
            'style_source': 'THOUGHT_ITALIC',
            'case_mode': 'upper',
            'profile': 'thought',
            'alignment': 'center',
        }

    # 8) Shouts / Strong exclamations -> ALWAYS Bold Italic!
    if semantic == 'shout':
        return {
            'font_variant': 'bold_italic',
            'style_source': 'SHOUT_BOLD_ITALIC',
            'case_mode': 'upper',
            'profile': 'shout',
            'alignment': 'center',
        }

    # 9) Standard dialogue & box narration -> ALWAYS clean uniform CC Wild Words Roman!
    return {
        'font_variant': 'regular',
        'style_source': 'DIALOGUE_ROMAN_UNIFORM',
        'case_mode': 'upper',
        'profile': 'dialogue',
        'alignment': 'center',
    }


def classify_comic_font_profile(group, surface, typography, reference, cleaned_reference, has_enclosed_bubble=False):
    info = _classify_comic_font_profile_varied(
        group, surface, typography, reference, cleaned_reference,
        has_enclosed_bubble=has_enclosed_bubble,
    )
    if SINGLE_FONT_MODE:
        info = {
            **info,
            'font_variant': 'regular',
            'style_source': str(info.get('style_source') or '') + '|SINGLE_FONT',
        }
    return info


def select_font(args, typography):
    regular = args.font_dialogue or args.font
    if SINGLE_FONT_MODE:
        return regular
    variant = typography.get('font_variant', 'regular')
    mapping = {
        'italic': getattr(args, 'font_thought', None),
        'bold_italic': getattr(args, 'font_shout', None),
        'bold': 'assets/fonts/animeace/animeace2bb_tt/animeace2_bld.ttf',
        'narration_heavy': 'assets/fonts/pro/BarlowCondensed-ExtraBold.ttf',
        'display_impact': 'assets/fonts/pro/Anton-Regular.ttf',
        'handwritten': 'assets/fonts/pro/PatrickHand-Regular.ttf',
        'sfx_impact': 'assets/fonts/pro/Bangers-Regular.ttf',
        'sfx_casual': 'assets/fonts/pro/ComicNeue-BoldItalic.ttf',
        'ui_regular': 'assets/fonts/pro/Barlow-Medium.ttf',
        'ui_bold': 'assets/fonts/pro/Barlow-Bold.ttf',
    }
    selected = mapping.get(variant) or regular
    if selected != regular and not Path(selected).is_file():
        typography['font_fallback_reason'] = 'FONT_UNAVAILABLE'
        return regular
    return selected


def italic_run_reconciliation(items, max_gap_factor=1.5):
    """Samakan varian huruf dalam satu alur bubble yang berdempetan."""
    ITALIC_FAMILY = ("italic", "bold_italic")
    order = sorted(
        (i for i in items if i.get("bbox")),
        key=lambda i: (i["bbox"].get("y", 0), i["bbox"].get("x", 0)),
    )
    runs, current = [], []
    for entry in order:
        bbox = entry["bbox"]
        if current:
            prev = current[-1]["bbox"]
            gap = bbox.get("y", 0) - (prev.get("y", 0) + prev.get("height", 0))
            span = max(prev.get("height", 1), bbox.get("height", 1), 1)
            same = (
                gap <= max_gap_factor * span
                and entry.get("semantic_style") == current[-1].get("semantic_style")
                and entry.get("surface_type") == current[-1].get("surface_type")
            )
            if not same:
                runs.append(current)
                current = []
        current.append(entry)
    if current:
        runs.append(current)
    touched = []
    for run in runs:
        variants = [e.get("font_variant") for e in run]

        if any(v in ITALIC_FAMILY for v in variants):
            for entry in run:
                if entry.get("font_variant") in ITALIC_FAMILY:
                    continue
                if float(entry.get("raw_italic_score") or 0.0) < 0.22:
                    continue
                entry["font_variant"] = "bold_italic" if entry.get("font_variant") == "bold" else "italic"
                entry["style_source"] = "adjacent_italic_run"
                entry["italic_run_promoted"] = True
                touched.append(entry.get("id"))

        variants = [e.get("font_variant") for e in run]
        if any(v in ITALIC_FAMILY for v in variants) and any(v not in ITALIC_FAMILY for v in variants):
            italic_ones = [e for e in run if e.get("font_variant") in ITALIC_FAMILY]
            weak = [e for e in italic_ones if float(e.get("raw_italic_score") or 0.0) < 0.45]
            if weak and len(weak) == len(italic_ones):
                for entry in weak:
                    entry["font_variant"] = "bold" if entry.get("font_variant") == "bold_italic" else "regular"
                    entry["style_source"] = "weak_italic_in_mixed_run"
                    entry["italic_demoted"] = True
                    touched.append(entry.get("id"))

        variants = [e.get("font_variant") for e in run]
        emphatic = any(v in ITALIC_FAMILY for v in variants)
        bold_ones = [e for e in run if e.get("font_variant") in ("bold", "bold_italic")]
        strong_bold = [e for e in bold_ones if float(e.get("raw_bold_score") or 0.0) >= 3.2]
        target_bold = None
        if not emphatic and not strong_bold:
            target_bold = len(bold_ones) * 2 > len(run)
        if target_bold is not None:
            for entry in run:
                italic_part = entry.get("font_variant") in ITALIC_FAMILY
                wanted = (
                    ("bold_italic" if italic_part else "bold")
                    if target_bold
                    else ("italic" if italic_part else "regular")
                )
                if wanted != entry.get("font_variant"):
                    entry["font_variant"] = wanted
                    entry["style_source"] = "uniform_run_weight"
                    entry["run_variant_uniformed"] = True
                    touched.append(entry.get("id"))
    return touched
