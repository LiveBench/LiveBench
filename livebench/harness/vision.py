"""Vision liveness gate. A browser suite pinned to an image-capable model is worthless if the
screenshots never actually reach the model — a blind agent still browses (emits GETs), so the
judge's positive control can't tell blind from sighted. This proves, per run, that THIS model on
THIS path can read a screenshot, and it FAILS CLOSED: an image that silently doesn't arrive makes
the gate fail, not merely a model that reads the wrong number."""
from __future__ import annotations

import base64
import io
import random

from PIL import Image, ImageDraw


class VisionNotLiveError(RuntimeError):
    pass


def render_nonce_png(nonce: str, size: tuple[int, int] = (320, 120)) -> str:
    img = Image.new('RGB', size, 'white')
    d = ImageDraw.Draw(img)
    # large digits, no anti-alias tricks; readable by any real vision model
    d.text((30, 40), nonce, fill='black')
    for i, ch in enumerate(nonce):        # scale up: draw each digit big by stamping a box grid
        d.rectangle([20 + i * 45, 30, 55 + i * 45, 90], outline='black', width=3)
        d.text((32 + i * 45, 52), ch, fill='black')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def _ask_nonce(model, image_b64: str | None) -> str:
    content = [{'type': 'text', 'text': 'A 6-digit number is shown in the image. Reply with ONLY those 6 digits.'}]
    if image_b64 is not None:
        content.append({'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{image_b64}'}})
    turn = model.chat([{'role': 'system', 'content': 'You read numbers from images.'},
                       {'role': 'user', 'content': content}], [])
    return (turn.content or '')


def assert_vision_live(model, nonce: str | None = None) -> str:
    """Raise VisionNotLiveError unless the model reads a freshly-rendered nonce. Returns the nonce."""
    nonce = nonce or f'{random.randint(0, 999999):06d}'
    got = _ask_nonce(model, render_nonce_png(nonce))
    if nonce not in got:
        raise VisionNotLiveError(f'model {model.cfg.display_name} did not read the nonce {nonce!r} from the image (got {got[:80]!r}) '
                                 f'— screenshots are not reaching the model; a browser board on this config would be blind.')
    return nonce
