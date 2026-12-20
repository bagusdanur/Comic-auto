"""Vision-LLM guided comic analyzer: sees the actual panel image to classify
bubble/system-panel roles, lock container IDs, fix OCR errors, flag logos/noise,
and produce natural Indonesian comic translations in one multimodal pass.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VALID_ROLES = {
    "dialogue",
    "thought",
    "shout",
    "shout_dark",
    "narration",
    "system_panel",
    "phone_ui",
    "handwritten",
    "sfx",
    "tl_note",
    "skip_logo",
    "skip_noise",
}

DEFAULT_VISION_MODELS = [
    "cbai/deepseek-v4.1-flash",
    "agentrouter/gemini-4-carbon",
    "agentrouter/gemini-4-neon",
]

VISION_SYSTEM_PROMPT = """You are a senior Indonesian comic scanlation director & typesetter with vision.
You are looking at a comic page strip where each detected OCR text group is marked with a numbered red box (#1, #2, #3...) and its raw OCR text is provided below.

Because you CAN SEE the actual comic image, your job is to inspect every numbered box visually and return a clean JSON object:
{
  "groups": [
    {
      "num": 1,
      "id": "bubble-001",
      "corrected_source": "exact English text you visually read inside box #1 (fix OCR typos like CLTE->CUTE, WHAT EMON, missing spaces)",
      "translation": "ultra-natural spoken Indonesian comic dialogue matching the character's expression, relationship, and genre",
      "container_id": "short group key like 'c1', 'sys1', 'phone1' — IMPORTANT: assign the EXACT SAME container_id to all numbered boxes that belong inside the SAME speech bubble, SAME connected multi-bubble from one speaker, SAME RPG/system window, or SAME UI card so they get 100% consistent font & color!",
      "visual_role": "one of: dialogue | thought | shout | shout_dark | narration | system_panel | phone_ui | handwritten | sfx | tl_note | skip_logo | skip_noise",
      "text_color_hint": "black | white | gray | colored"
    }
  ]
}

STRICT VISUAL CLASSIFICATION RULES:
- dialogue: ordinary speech bubble (oval/round/rectangular speech balloon) — ALL connected ordinary speech bubbles from the same speaker MUST be `dialogue`, NEVER mix narration/shout unless visually jagged/screaming!
- thought: thought bubble (cloud, starburst, fuzzy black-rimmed monologue, internal voice).
- shout: jagged/spiky bright speech bubble or intense screaming/anger/exclamation.
- shout_dark: solid BLACK spiky/jagged shout bubble with white text inside.
- narration: borderless heavy bold narration text in white/black margin or dedicated narration caption box.
- system_panel: RPG/game status window, skill box, quest panel, item description card (ALL lines inside the same system panel MUST share the SAME container_id and visual_role='system_panel'!).
- phone_ui: smartphone screen, chat app, Twitter/social post, timestamp (@handle · just now), UI button, search bar.
- handwritten: small casual mixed-case handwritten side comments outside speech bubbles.
- sfx: sound effects (Creak, Tremble, Click, Grab, Boom).
- tl_note: English scanlator margin comments like "SHADOWI: ...", "6TRI: ...", "TL/N: ...".
- skip_logo: decorative illustrated comic title logo/emblem (e.g. multi-color stylized series title) — DO NOT translate, preserve intact!
- skip_noise: false-positive OCR hallucination on artwork/hair/background strokes (e.g. random 'of', 'CHT', 'BVZ' that isn't real readable text).

STRICT INDONESIAN TRANSLATION RULES:
- Use ultra-natural spoken Indonesian comic dialogue, NEVER stiff textbook Indonesian!
- Modern slice-of-life/romcom: casual aku/kamu, nggak, udah, kayaknya, aja, sih, kok, bikin, cepetan, beliin. NEVER use stiff "apakah", "bukankah", "tampaknya", "untukmu", "membuat pengumuman", "ya, dipahami".
- Action/murim/fantasy: punchy natural spoken Indonesian (aku/kau, tak/nggak, sialan, bajingan, siap/mengerti), NEVER awkward literal translation ("YA, DIPAHAMI" -> "SIAP, MENGERTI").
- NEVER leave ordinary English words untranslated ("seems nya" -> "kayaknya").
- NEVER split clitics ("ku kumpulkan" -> "kukumpulkan", "dantian ku" -> "dantianku").
- NEVER emit markdown backslash escapes like `\\*`.
- Keep translations concise to fit comfortably inside the bubble you see!
- Return ONLY valid JSON."""


def _load_router_config() -> tuple[str, str, list[str]]:
    env = dict(os.environ)
    env_file = Path(__file__).resolve().parent / ".env.9router"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env.setdefault(k.strip(), v.strip())
    base_url = env.get("NINEROUTER_BASE_URL", "https://router.ryukomik.com/v1").rstrip("/")
    api_key = env.get("NINEROUTER_API_KEY", "")
    custom = [m.strip() for m in env.get("VISION_LLM_MODELS", "").split(",") if m.strip()]
    models = custom if custom else list(DEFAULT_VISION_MODELS)
    return base_url, api_key, models


def _parse_json_lenient(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        s = text.find("{")
        e = text.rfind("}")
        if s >= 0 and e > s:
            return json.loads(text[s:e + 1])
        raise


def _annotate_strip(
    image: np.ndarray,
    strip_groups: list[tuple[int, dict]],
    y0: int,
    y1: int,
    max_width: int = 768,
) -> str:
    """Draw numbered red boxes onto the vertical strip [y0:y1] and return base64 JPEG."""
    crop = image[y0:y1].copy()
    ch, cw = crop.shape[:2]
    scale = min(1.0, max_width / max(1, cw))
    if scale < 1.0:
        crop = cv2.resize(crop, (int(round(cw * scale)), int(round(ch * scale))), interpolation=cv2.INTER_AREA)
    pil = Image.fromarray(crop)
    draw = ImageDraw.Draw(pil)
    try:
        badge_font = ImageFont.truetype("assets/fonts/pro/Barlow-Bold.ttf", 18)
    except Exception:
        badge_font = ImageFont.load_default()
    for num, g in strip_groups:
        b = g["bbox"]
        x1 = int(round(b["x"] * scale))
        yy1 = int(round((b["y"] - y0) * scale))
        x2 = int(round((b["x"] + b["width"]) * scale))
        yy2 = int(round((b["y"] + b["height"] - y0) * scale))
        draw.rectangle((x1, yy1, x2, yy2), outline=(235, 30, 30), width=3)
        label = f"#{num}"
        tb = draw.textbbox((0, 0), label, font=badge_font)
        lw, lh = tb[2] - tb[0] + 10, tb[3] - tb[1] + 6
        bx = max(0, min(pil.width - lw, x1))
        by = max(0, yy1 - lh - 2)
        draw.rectangle((bx, by, bx + lw, by + lh), fill=(235, 30, 30))
        draw.text((bx + 5, by + 2), label, fill=(255, 255, 255), font=badge_font)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=84)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_strips(image_height: int, groups: list[dict], max_strip_h: int = 1800) -> list[tuple[int, int, list[tuple[int, dict]]]]:
    """Group dialogue boxes into visual strips <= max_strip_h so Vision-LLM sees crisp detail."""
    indexed = sorted(enumerate(groups, 1), key=lambda item: (item[1]["bbox"]["y"], item[1]["bbox"]["x"]))
    strips: list[tuple[int, int, list[tuple[int, dict]]]] = []
    cur: list[tuple[int, dict]] = []
    cur_top = 0
    for num, g in indexed:
        b = g["bbox"]
        g_top = max(0, int(b["y"]) - 140)
        g_bot = min(image_height, int(b["y"] + b["height"]) + 140)
        if not cur:
            cur = [(num, g)]
            cur_top = g_top
            cur_bot = g_bot
        elif max(cur_bot, g_bot) - min(cur_top, g_top) <= max_strip_h and len(cur) < 10:
            cur.append((num, g))
            cur_top = min(cur_top, g_top)
            cur_bot = max(cur_bot, g_bot)
        else:
            strips.append((cur_top, cur_bot, cur))
            cur = [(num, g)]
            cur_top = g_top
            cur_bot = g_bot
    if cur:
        strips.append((cur_top, cur_bot, cur))
    return strips


def analyze_page_with_vision(
    image_path: str | Path,
    groups: list[dict],
    glossary: dict[str, str] | None = None,
    memory_context: dict[str, Any] | None = None,
    timeout: float = 25.0,
) -> dict[str, dict[str, Any]]:
    """Call Vision-LLM on annotated comic strips and return per-group guidance keyed by group id."""
    if not groups:
        return {}
    base_url, api_key, models = _load_router_config()
    if not api_key:
        return {}

    image = np.array(Image.open(image_path).convert("RGB"))
    h = image.shape[0]
    strips = _build_strips(h, groups)
    glossary_hint = json.dumps(glossary or {}, ensure_ascii=False)[:1200]
    results: dict[str, dict[str, Any]] = {}

    with httpx.Client(timeout=timeout) as client:
        for strip_idx, (y0, y1, strip_groups) in enumerate(strips):
            b64 = _annotate_strip(image, strip_groups, y0, y1)
            listing = "\n".join(
                f'#{num} (id="{g["id"]}"): OCR="{g.get("text", "")}"'
                for num, g in strip_groups
            )
            user_prompt = (
                f"Comic strip {strip_idx + 1}/{len(strips)}.\n"
                f"Glossary (preserve canonical terms): {glossary_hint}\n\n"
                f"Detected boxes to inspect visually:\n{listing}\n\n"
                "Return JSON with `groups` array containing every box above."
            )
            parsed = None
            used_model = None
            for model in models:
                try:
                    resp = client.post(
                        f"{base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json={
                            "model": model,
                            "stream": False,
                            "temperature": 0.2,
                            "max_tokens": 1800,
                            "messages": [
                                {"role": "system", "content": VISION_SYSTEM_PROMPT},
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": user_prompt},
                                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                    ],
                                },
                            ],
                        },
                    )
                    if resp.status_code != 200:
                        continue
                    body = resp.text
                    if "data: " in body and not body.lstrip().startswith("{"):
                        chunks = []
                        for line in body.splitlines():
                            if line.startswith("data: ") and line != "data: [DONE]":
                                try:
                                    d = json.loads(line[6:])
                                    delta = d.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                    if delta:
                                        chunks.append(delta)
                                except Exception:
                                    pass
                        content = "".join(chunks)
                    else:
                        content = resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
                    if not content:
                        continue
                    candidate = _parse_json_lenient(content)
                    if isinstance(candidate.get("groups"), list) and candidate["groups"]:
                        parsed = candidate
                        used_model = model
                        break
                except Exception:
                    continue

            if not parsed:
                continue
            by_num = {num: g["id"] for num, g in strip_groups}
            valid_ids = {g["id"] for _, g in strip_groups}
            for row in parsed["groups"]:
                if not isinstance(row, dict):
                    continue
                gid = row.get("id")
                if gid not in valid_ids and row.get("num") in by_num:
                    gid = by_num[row["num"]]
                if gid not in valid_ids:
                    continue
                role = str(row.get("visual_role") or "dialogue").strip().lower()
                if role not in VALID_ROLES:
                    role = "dialogue"
                cid = str(row.get("container_id") or "").strip()
                if cid:
                    cid = f"s{strip_idx}_{cid}"
                tr_text = str(row.get("translation") or "").strip()
                tr_text = re.sub(r"\\([*_~`\[\]])", r"\1", tr_text)
                results[gid] = {
                    "id": gid,
                    "corrected_source": str(row.get("corrected_source") or "").strip(),
                    "translation": tr_text,
                    "container_id": cid,
                    "visual_role": role,
                    "text_color_hint": str(row.get("text_color_hint") or "").strip().lower(),
                    "vision_model": used_model,
                }
    return results
