"""VoiceStudio native TTSPlugin for Fish Audio S2 Pro (Q8_0 / CUDA)."""

from __future__ import annotations

import gc
import io
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from services.model_cache_files import _snapshot_dirs
from services.plugin_sdk import TTSPlugin, register_plugin

logger = logging.getLogger("omnivoice.plugins.fish_s2_pro")

REPO_ID = "fishaudio/s2-pro"


def _find_cached_snapshot() -> Optional[str]:
    snaps = _snapshot_dirs(REPO_ID)
    return snaps[0] if snaps else None


@register_plugin
class FishS2ProPlugin(TTSPlugin):
    """Fish Audio S2 Pro (8-bit Q8_0 / CUDA) local TTS plugin."""

    id = "fish-s2-pro"
    display_name = "Fish Audio S2 Pro (Q8_0)"
    requires_api_key = False
    is_local = True
    supported_languages_hint = [
        "en", "zh", "ja", "ko", "fr", "de", "es", "ar", "ru", "hi", "pt", "it",
    ]

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        snap = _find_cached_snapshot()
        if not snap:
            return False, "Fish Audio S2 Pro weights not cached yet — click 'Colab GPU → Cache to Drive'."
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
            raise RuntimeError("Fish Audio S2 Pro snapshot not cached in HF_HOME.")

        # Free other loaded TTS weights on L4 before running Fish S2 Pro
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Prefer s2.cpp / audio.cpp binary if installed; fallback to fish_speech Python runtime
        s2_bin = os.environ.get("FISH_S2_BIN") or "/usr/local/bin/s2-tts"
        if Path(s2_bin).is_file():
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                out_wav = tmp.name
            try:
                cmd = [s2_bin, "--model", snap, "--text", text, "--output", out_wav]
                if voice_id and Path(voice_id).is_file():
                    cmd.extend(["--reference-audio", voice_id])
                subprocess.run(cmd, check=True)
                return Path(out_wav).read_bytes()
            finally:
                Path(out_wav).unlink(missing_ok=True)

        try:
            from fish_speech.inference_engine import TTSInferenceEngine  # type: ignore
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "Fish Audio S2 Pro weights are cached, but runtime package `fish-speech` or `s2-tts` "
                "needs to be installed in the Colab environment."
            ) from exc

        engine = TTSInferenceEngine(checkpoint_path=snap, device="cuda" if torch.cuda.is_available() else "cpu")
        sr, audio = engine.inference(text=text, speed=speed)
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV")
        return buf.getvalue()

    def list_voices(self) -> list[dict]:
        return [
            {"id": "default", "name": "Fish S2 Pro Default", "language": "multi"},
            {"id": "expressive", "name": "Fish S2 Pro Expressive ([laughs], [whisper])", "language": "multi"},
        ]

    def get_sample_rate(self) -> int:
        return 44100
