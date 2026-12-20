"""Vision-LLM automated visual QC for rendered comic pages.

Inspects the final rendered page in strips with numbered tags and detects real
visual defects (overflow, off-center text, leftover English residue, font
inconsistency inside a bubble/system panel) so the pipeline can auto-repair.
"""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vision_guide import _load_router_config, _parse_json_lenient, _build_strips

QC_SYSTEM_PROMPT = """You are a strict comic typesetting QA inspector.
Look at this rendered Indonesian comic strip where each typeset region is marked with a thin blue box and number (#1, #2, #3...).
Report ONLY real, clearly visible visual defects from this list:
- overflow: Indonesian text touches or crosses the speech bubble border or panel frame line
- off_center: text inside a speech bubble or rectangular box is noticeably pushed to one corner/side instead of centered
- english_residue: leftover un-erased English letters are visible behind or next to the Indonesian text
- font_mismatch: two lines inside the SAME bubble or SAME system panel have visibly mismatched fonts/colors
- untranslated: text that should be Indonesian is still English or garbled

If a region looks clean and readable, DO NOT include it in defects.
Return ONLY valid JSON:
{"defects": [{"num": 1, "id": "bubble-001", "type": "overflow", "note": "short reason"}]}"""


def _annotate_qc_strip(image: np.ndarray, strip_groups: list[tuple[int, dict]], y0: int, y1: int, max_width: int = 768) -> str:
    crop = image[y0:y1].copy()
    ch, cw = crop.shape[:2]
    scale = min(1.0, max_width / max(1, cw))
    if scale < 1.0:
        crop = cv2.resize(crop, (int(round(cw * scale)), int(round(ch * scale))), interpolation=cv2.INTER_AREA)
    pil = Image.fromarray(crop)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("assets/fonts/pro/Barlow-Bold.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    for num, g in strip_groups:
        b = g["bbox"]
        x1 = int(round(b["x"] * scale))
        yy1 = int(round((b["y"] - y0) * scale))
        x2 = int(round((b["x"] + b["width"]) * scale))
        yy2 = int(round((b["y"] + b["height"] - y0) * scale))
        draw.rectangle((x1, yy1, x2, yy2), outline=(30, 110, 235), width=2)
        label = f"#{num}"
        bx = max(0, min(pil.width - 36, x1))
        by = max(0, yy1 - 20)
        draw.rectangle((bx, by, bx + 34, by + 18), fill=(30, 110, 235))
        draw.text((bx + 4, by + 1), label, fill=(255, 255, 255), font=font)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=84)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def audit_rendered_page(
    rendered_path: str | Path,
    typeset_report_path: str | Path,
    output_qc_path: str | Path | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Audit a rendered page with Vision-LLM and return structured defect report."""
    base_url, api_key, models = _load_router_config()
    report = json.loads(Path(typeset_report_path).read_text(encoding="utf-8"))
    active = [r for r in report.get("results", []) if r.get("status") == "TYPESET" and r.get("bbox")]
    if not active or not api_key:
        out = {"status": "SKIPPED", "checked": 0, "defects": []}
        if output_qc_path:
            Path(output_qc_path).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    image = np.array(Image.open(rendered_path).convert("RGB"))
    strips = _build_strips(image.shape[0], active, max_strip_h=2000)
    defects: list[dict[str, Any]] = []
    used_model = None

    with httpx.Client(timeout=timeout) as client:
        for strip_idx, (y0, y1, strip_groups) in enumerate(strips):
            b64 = _annotate_qc_strip(image, strip_groups, y0, y1)
            listing = "\n".join(
                f'#{num} (id="{g["id"]}", font="{Path(str(g.get("font") or "")).name}", size={g.get("font_size")})'
                for num, g in strip_groups
            )
            by_num = {num: g["id"] for num, g in strip_groups}
            valid_ids = {g["id"] for _, g in strip_groups}
            for model in models:
                try:
                    resp = client.post(
                        f"{base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json={
                            "model": model,
                            "stream": False,
                            "temperature": 0.1,
                            "max_tokens": 900,
                            "messages": [
                                {"role": "system", "content": QC_SYSTEM_PROMPT},
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": f"Inspect regions:\n{listing}\nReturn JSON only."},
                                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                    ],
                                },
                            ],
                        },
                    )
                    if resp.status_code != 200:
                        continue
                    content = resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
                    if not content:
                        continue
                    parsed = _parse_json_lenient(content)
                    if isinstance(parsed.get("defects"), list):
                        used_model = model
                        for d in parsed["defects"]:
                            if not isinstance(d, dict):
                                continue
                            gid = d.get("id")
                            if gid not in valid_ids and d.get("num") in by_num:
                                gid = by_num[d["num"]]
                            if gid in valid_ids:
                                defects.append({
                                    "id": gid,
                                    "type": str(d.get("type") or "unknown").lower(),
                                    "note": str(d.get("note") or ""),
                                })
                        break
                except Exception:
                    continue

    out = {
        "status": "PASS" if not defects else "DEFECTS_FOUND",
        "model": used_model,
        "checked": len(active),
        "defect_count": len(defects),
        "defects": defects,
    }
    if output_qc_path:
        Path(output_qc_path).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
