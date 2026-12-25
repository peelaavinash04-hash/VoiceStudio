"""VoiceStudio native TTSPlugin for Orpheus TTS 3B (GGUF / CUDA, Apache 2.0)."""

from __future__ import annotations

import gc
import io
import logging
from pathlib import Path
from typing import Optional

from services.model_cache_files import _snapshot_dirs
from services.plugin_sdk import TTSPlugin, register_plugin

logger = logging.getLogger("omnivoice.plugins.orpheus_3b")

REPOS = ("unsloth/orpheus-3b-0.1-ft-GGUF", "canopylabs/orpheus-3b-0.1-ft")
ORPHEUS_VOICES = [
    {"id": "tara", "name": "Tara (Conversational Female)", "language": "en"},
    {"id": "leah", "name": "Leah (Warm Female)", "language": "en"},
    {"id": "jess", "name": "Jess (Expressive Female)", "language": "en"},
    {"id": "mia", "name": "Mia (Soft Female)", "language": "en"},
    {"id": "zoe", "name": "Zoe (Bright Female)", "language": "en"},
    {"id": "leo", "name": "Leo (Natural Male)", "language": "en"},
    {"id": "dan", "name": "Dan (Deep Male)", "language": "en"},
    {"id": "zac", "name": "Zac (Energetic Male)", "language": "en"},
]


def _find_cached_snapshot() -> Optional[str]:
    for repo in REPOS:
        snaps = _snapshot_dirs(repo)
        if snaps:
            return snaps[0]
    return None


@register_plugin
class Orpheus3BPlugin(TTSPlugin):
    """Orpheus TTS 3B — Apache 2.0 empathetic speech with <laugh>, <sigh>, <chuckle> tags."""

    id = "orpheus-3b"
    display_name = "Orpheus TTS 3B (Apache 2.0)"
    requires_api_key = False
    is_local = True
    supported_languages_hint = ["en"]

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        snap = _find_cached_snapshot()
        if not snap:
            return False, "Orpheus 3B weights not cached yet — click 'Colab GPU → Cache to Drive'."
        return True, f"Ready (cached at {Path(snap).name})"

    def generate(
        self,
        text: str,
        *,
        voice_id: Optional[str] = None,
        language: Optional[str] = None,
        speed: float = 1.0,
        **kwargs,
    ) -> bytes:
        import torch

        snap = _find_cached_snapshot()
        if not snap:
            raise RuntimeError("Orpheus 3B snapshot not cached in HF_HOME.")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        voice = voice_id or "tara"
        try:
            from orpheus_speech import OrpheusModel  # type: ignore
            import wave
        except ImportError as exc:
            raise RuntimeError(
                "Orpheus 3B weights are cached, but `orpheus-speech` runtime package is not installed yet."
            ) from exc

        model = OrpheusModel(model_name=snap)
        chunks = list(model.generate_speech(prompt=text, voice=voice))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            for chunk in chunks:
                wf.writeframes(chunk)
        return buf.getvalue()

    def list_voices(self) -> list[dict]:
        return list(ORPHEUS_VOICES)

    def get_sample_rate(self) -> int:
        return 24000
