"""
Shared Groq API client with retry/back-off logic.
Both vision (Llama 4 Scout) and text (Llama 3.3 70B) calls go through here.
"""

import os
import base64
import time
import io
from pathlib import Path
from PIL import Image
from groq import Groq

# ── Model IDs ────────────────────────────────────────────────────────────────
MODEL_VISION = "meta-llama/llama-4-scout-17b-16e-instruct"   # image + text
MODEL_TEXT   = "llama-3.3-70b-versatile"                     # text only

_client: Groq | None = None


def get_client() -> Groq:
    """Return a shared Groq client (lazy init)."""
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY environment variable is not set.\n"
                "Get your free key at https://console.groq.com"
            )
        _client = Groq(api_key=api_key)
    return _client


def pil_to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
    """Convert a PIL image to a base64-encoded data URL."""
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/jpeg" if fmt == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{b64}"


def chat_vision(
    image: Image.Image,
    prompt: str,
    system: str = "",
    max_tokens: int = 1024,
    retries: int = 3,
) -> tuple[str, float]:
    """
    Send an image + text prompt to Llama 4 Scout (vision model).
    Returns (response_text, elapsed_seconds).
    """
    client   = get_client()
    data_url = pil_to_base64(image)
    messages = []

    if system:
        messages.append({"role": "system", "content": system})

    messages.append({
        "role": "user",
        "content": [
            {"type": "text",      "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
    })

    for attempt in range(retries):
        try:
            t0  = time.time()
            rsp = client.chat.completions.create(
                model=MODEL_VISION,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.2,
            )
            elapsed = time.time() - t0
            return rsp.choices[0].message.content.strip(), elapsed
        except Exception as exc:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"Groq vision call failed: {exc}") from exc


def chat_text(
    prompt: str,
    system: str = "",
    max_tokens: int = 1024,
    retries: int = 3,
) -> tuple[str, float]:
    """
    Send a text-only prompt to Llama 3.3 70B.
    Returns (response_text, elapsed_seconds).
    """
    client   = get_client()
    messages = []

    if system:
        messages.append({"role": "system", "content": system})

    messages.append({"role": "user", "content": prompt})

    for attempt in range(retries):
        try:
            t0  = time.time()
            rsp = client.chat.completions.create(
                model=MODEL_TEXT,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.2,
            )
            elapsed = time.time() - t0
            return rsp.choices[0].message.content.strip(), elapsed
        except Exception as exc:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"Groq text call failed: {exc}") from exc
