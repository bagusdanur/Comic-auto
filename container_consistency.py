"""Container & system-panel consistency lock for V6 Vision-Guided typesetting.

Guarantees that sibling text groups inside the SAME speech bubble, connected
multi-bubble, or RPG/system window NEVER receive mismatched fonts or erratic
colors/sizes.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Any

import cv2
import numpy as np

SYSTEM_KEYWORDS_RE = re.compile(
    r"(\[\s*[A-Za-z0-9 _'!-]{2,32}\s*\]|"
    r"\b(?:SYSTEM|QUEST|STATUS|SKILL|LEVEL|LV\.?\s*\d+|RANK\s*:|DESCRIPTION\s*:|"
    r"REWARD\s*:|PENALTY\s*:|TIME\s+LEFT|REMAINING\s+TIME|NOTIFICATION|ALERT|"
    r"CONGRATULATIONS|PLAYER|HP\s*:|MP\s*:|STR\s*:|AGI\s*:|INT\s*:|STAT\s+POINTS?)\b)",
    re.I,
)

ROLE_TO_FONT_VARIANT = {
    "dialogue": ("regular", "upper", "center"),
    "thought": ("italic", "upper", "center"),
    "shout": ("bold_italic", "upper", "center"),
    "shout_dark": ("display_impact", "upper", "center"),
    "narration": ("narration_heavy", "upper", "center"),
    "system_panel": ("ui_bold", "preserve", "center"),
    "phone_ui": ("ui_medium", "preserve", "left"),
    "handwritten": ("handwritten", "preserve", "center"),
    "sfx": ("bold_italic", "upper", "center"),
    "tl_note": ("ui_regular", "preserve", "left"),
}


def _horiz_overlap_ratio(a: dict, b: dict) -> float:
    l = max(a["x"], b["x"])
    r = min(a["x"] + a["width"], b["x"] + b["width"])
    return max(0.0, float(r - l)) / max(1.0, float(min(a["width"], b["width"])))


def _bg_median(cleaned: np.ndarray, box: dict) -> np.ndarray:
    h, w = cleaned.shape[:2]
    x0, y0 = max(0, int(box["x"])), max(0, int(box["y"]))
    x1, y1 = min(w, int(box["x"] + box["width"])), min(h, int(box["y"] + box["height"]))
    crop = cleaned[y0:y1, x0:x1]
    if not crop.size:
        return np.array([255.0, 255.0, 255.0])
    return np.median(crop.reshape(-1, 3), axis=0)


def _is_system_like_group(group: dict, bg_rgb: np.ndarray) -> bool:
    role = str(group.get("visual_role") or "").lower()
    if role == "system_panel":
        return True
    src = str(group.get("text") or "")
    if SYSTEM_KEYWORDS_RE.search(src):
        # Blue/dark-blue/translucent slate panels or bracketed system messages
        r, g, b = float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2])
        is_blueish_or_dark = (b > r + 14) or (float(bg_rgb.mean()) < 120.0)
        if is_blueish_or_dark or "[" in src or "RANK" in src.upper() or "QUEST" in src.upper() or "STATUS" in src.upper():
            return True
    return False


def resolve_containers(groups: list[dict], cleaned_reference: np.ndarray) -> dict[str, str]:
    """Assign a canonical container_id to every group (Vision IDs + spatial panel clustering)."""
    parent: dict[str, str] = {g["id"]: g["id"] for g in groups}

    def find(u: str) -> str:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(u: str, v: str) -> None:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru

    # 1) Union groups that Vision-LLM explicitly placed in the same container_id
    by_cid: dict[str, list[str]] = {}
    for g in groups:
        cid = str(g.get("container_id") or "").strip()
        if cid:
            by_cid.setdefault(cid, []).append(g["id"])
    for ids in by_cid.values():
        for other in ids[1:]:
            union(ids[0], other)

    # 2) Spatial union for system-panel lines stacked vertically on the same colored/dark card
    bg_map = {g["id"]: _bg_median(cleaned_reference, g["bbox"]) for g in groups}
    sys_flags = {g["id"]: _is_system_like_group(g, bg_map[g["id"]]) for g in groups}
    ordered = sorted(groups, key=lambda item: (item["bbox"]["y"], item["bbox"]["x"]))
    for i in range(len(ordered)):
        gi = ordered[i]
        bi = gi["bbox"]
        for j in range(i + 1, len(ordered)):
            gj = ordered[j]
            bj = gj["bbox"]
            vgap = bj["y"] - (bi["y"] + bi["height"])
            if vgap > 140:
                break
            if vgap < -min(bi["height"], bj["height"]) * 0.5:
                continue
            ov = _horiz_overlap_ratio(bi, bj)
            bg_diff = float(np.max(np.abs(bg_map[gi["id"]] - bg_map[gj["id"]])))
            # Same system panel: both sit on similar blue/dark card close together vertically
            if (sys_flags[gi["id"]] or sys_flags[gj["id"]]) and ov >= 0.30 and bg_diff <= 34.0 and vgap <= 95:
                union(gi["id"], gj["id"])
                sys_flags[gi["id"]] = True
                sys_flags[gj["id"]] = True

    return {g["id"]: f"ctr_{find(g['id'])}" for g in groups}


def enforce_container_consistency(
    groups: list[dict],
    surfaces: dict[str, dict],
    page_styles: dict[str, dict],
    cleaned_reference: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Return locked visual directives per group_id: container_id, visual_role,
    font_variant, case_mode, alignment, locked_color (optional), skip_reason (optional).
    """
    if not groups:
        return {}
    containers = resolve_containers(groups, cleaned_reference)
    by_container: dict[str, list[dict]] = {}
    for g in groups:
        by_container.setdefault(containers[g["id"]], []).append(g)

    directives: dict[str, dict[str, Any]] = {}
    bg_map = {g["id"]: _bg_median(cleaned_reference, g["bbox"]) for g in groups}

    for cid, members in by_container.items():
        # Collect Vision-provided visual_role hints
        vision_roles = [
            str(m.get("visual_role") or "").strip().lower()
            for m in members
            if str(m.get("visual_role") or "").strip()
        ]
        # Skip logos / artwork noise individually
        if len(members) == 1 and vision_roles and vision_roles[0] in ("skip_logo", "skip_noise"):
            directives[members[0]["id"]] = {
                "container_id": cid,
                "visual_role": vision_roles[0],
                "skip_reason": "VISION_SKIP_LOGO" if vision_roles[0] == "skip_logo" else "VISION_SKIP_NOISE",
            }
            continue

        # Determine unified container role:
        # - If any member is a system_panel (by Vision or system-keyword + dark/blue panel), LOCK whole container!
        any_system = any(r == "system_panel" for r in vision_roles) or any(
            _is_system_like_group(m, bg_map[m["id"]]) for m in members
        )
        locked_role: str | None = None
        if any_system:
            locked_role = "system_panel"
        elif vision_roles:
            non_skip = [r for r in vision_roles if r not in ("skip_logo", "skip_noise")]
            if non_skip:
                counts = Counter(non_skip)
                # Prefer consistency: majority visual role wins across the container
                locked_role = counts.most_common(1)[0][0]

        # Color harmonization inside the same container
        container_bg_lum = float(np.median([bg_map[m["id"]].mean() for m in members]))
        color_hints = [str(m.get("text_color_hint") or "").strip().lower() for m in members if str(m.get("text_color_hint") or "").strip()]
        white_votes = sum(1 for h in color_hints if h == "white")
        black_votes = sum(1 for h in color_hints if h == "black")
        locked_neutral_color: tuple[int, int, int] | None = None
        if locked_role == "system_panel":
            # Trust Vision's white/black hint first! Bright glowing cyan panels have
            # luminance ~170-190 yet still carry white text with black outline.
            if white_votes > black_votes:
                locked_neutral_color = (255, 255, 255)
            elif black_votes > white_votes:
                locked_neutral_color = (18, 18, 18)
            else:
                locked_neutral_color = (255, 255, 255) if container_bg_lum < 195.0 else (18, 18, 18)
        elif locked_role == "shout_dark":
            locked_neutral_color = (255, 255, 255)

        for m in members:
            gid = m["id"]
            vrole = str(m.get("visual_role") or "").strip().lower()
            if vrole in ("skip_logo", "skip_noise"):
                directives[gid] = {
                    "container_id": cid,
                    "visual_role": vrole,
                    "skip_reason": "VISION_SKIP_LOGO" if vrole == "skip_logo" else "VISION_SKIP_NOISE",
                }
                continue

            role = locked_role or vrole or None
            color_hint = str(m.get("text_color_hint") or "").strip().lower()
            st = page_styles.get(gid) or {}
            sampled_col = tuple(int(v) for v in (st.get("color") or (0, 0, 0)))
            sat = max(sampled_col) - min(sampled_col)

            forced_color = None
            if locked_neutral_color is not None:
                # Inside a system panel: preserve genuine vivid accent colors only when
                # Vision did NOT explicitly identify the text as white/black (prevents
                # glowing cyan background bleed from turning white text cyan!).
                if color_hint == "colored" and sat >= 55:
                    forced_color = sampled_col
                elif color_hint not in ("white", "black") and st.get("color_source") == "RAW_GLYPH_COLOR" and sat >= 75 and st.get("color_confidence", 0) >= 0.55:
                    forced_color = sampled_col
                else:
                    forced_color = locked_neutral_color
            else:
                if color_hint == "white" and bg_map[gid].mean() < 225.0:
                    forced_color = (255, 255, 255)
                elif color_hint == "black" and bg_map[gid].mean() > 90.0:
                    forced_color = (0, 0, 0)

            d: dict[str, Any] = {
                "container_id": cid,
                "visual_role": role,
                "forced_color": forced_color,
            }
            if role == "system_panel":
                src = str(m.get("text") or "").strip()
                letters = [ch for ch in src if ch.isalpha()]
                all_caps = bool(letters) and (sum(ch.isupper() for ch in letters) / len(letters) >= 0.85)
                is_header = ("[" in src and "]" in src) or len(src) <= 28 or all_caps
                is_kv_list = ("\n" in src and ":" in src and len(src) > 60)
                d["font_variant"] = "ui_bold" if is_header else "ui_regular"
                d["case_mode"] = "upper" if all_caps else "preserve"
                d["alignment"] = "left" if is_kv_list else "center"
                d["profile"] = "system_panel"
            elif role in ROLE_TO_FONT_VARIANT:
                fv, cm, al = ROLE_TO_FONT_VARIANT[role]
                if role == "phone_ui":
                    src = str(m.get("text") or "")
                    fv = "ui_regular" if ("@" in src and ("AGO" in src.upper() or "JUST NOW" in src.upper() or "\u00b7" in src)) else "ui_bold"
                    cm = "upper" if (sum(c.isupper() for c in src if c.isalpha()) / max(1, sum(c.isalpha() for c in src)) >= 0.75) else "preserve"
                    al = "left" if ("@" in src or "TROLL" in src.upper() or "CLOTHES" in src.upper()) else "center"
                elif role == "sfx":
                    src = str(m.get("text") or "")
                    letters = [c for c in src if c.isalpha()]
                    mixed = len(letters) >= 3 and (sum(c.isupper() for c in letters) / len(letters) < 0.55)
                    fv = "handwritten" if mixed else "bold_italic"
                    cm = "preserve" if mixed else "upper"
                elif role == "narration":
                    # Distinguish borderless heavy narration vs small boxed narration
                    b = m.get("bbox") or {}
                    fv = "narration_heavy" if int(b.get("width", 0)) >= 200 else "regular"
                d["font_variant"] = fv
                d["case_mode"] = cm
                d["alignment"] = al
                d["profile"] = role
            directives[gid] = d

    return directives
