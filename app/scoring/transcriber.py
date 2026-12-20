"""
Speech-to-Text via faster-whisper (CTranslate2, GPU-beschleunigt).

Liefert zeitgestempelte Transkript-Segmente. Diese dienen als zusaetzlicher
Kontext fuer das LLM-Wertigkeits-Scoring (Humor/Interessantheit anhand von
Sprache/Kommentar/Lachen-Beschreibung im Transkript), unabhaengig von den
YOLO-/Audio-Peak-Signalen.
"""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch

_MODEL_CACHE: dict = {}
_TRANSCRIPT_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "cache" / "transcripts"


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    # (start, end) je Wort - Whisper-Segmentgrenzen sind grob (oft ein festes Raster, z.B. 2 s) und
    # eignen sich nicht, um Sprechpausen zu finden; die Wort-Zeitstempel schon.
    words: list = field(default_factory=list)


# Teil des Cache-Schluessels: aeltere Caches ohne Wort-Zeitstempel werden nicht mehr verwendet
_CACHE_FORMAT = "words-v1"


def _cache_path(video_path: str, model_size: str, language: str | None) -> Path:
    video_file = Path(video_path).resolve()
    stat = video_file.stat()
    raw = "|".join([str(video_file), str(stat.st_size), str(stat.st_mtime), model_size, language or "auto",
                    _CACHE_FORMAT])
    return _TRANSCRIPT_CACHE_DIR / f"{hashlib.sha1(raw.encode('utf-8')).hexdigest()}.json"


def _load_cached(path: Path) -> list[TranscriptSegment] | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return [TranscriptSegment(float(s), float(e), str(t), [(float(a), float(b)) for a, b in w])
                    for s, e, t, w in json.load(f)]
    except Exception:
        return None


def _get_model(model_size: str):
    if model_size not in _MODEL_CACHE:
        from faster_whisper import WhisperModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        print(f"[STT] Lade Whisper-Modell '{model_size}' ({device}/{compute_type}) ...")
        _MODEL_CACHE[model_size] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _MODEL_CACHE[model_size]


def transcribe_audio(
    video_path: str,
    model_size: str = "small",
    language: str | None = None,
    progress_callback=None,
    cancel_event=None,
) -> list[TranscriptSegment]:
    """Transkribiert die Audiospur von video_path. Dekodiert die Audiospur selbst (ffmpeg/av).
    Das Ergebnis wird pro Video+Modell+Sprache gecacht (erneute Laeufe/FCPXML-Exporte sparen die Transkription)."""
    cache_file = _cache_path(video_path, model_size, language)
    cached = _load_cached(cache_file) if cache_file.exists() else None
    if cached is not None:
        print(f"[STT] Transkript aus Cache geladen ({len(cached)} Segmente).")
        if progress_callback is not None:
            progress_callback("Transkription", 100.0)
        return cached

    model = _get_model(model_size)

    print("[STT] Transkribiere Audiospur ...")
    segments_iter, info = model.transcribe(
        video_path,
        language=language,
        vad_filter=True,
        beam_size=1,
        word_timestamps=True,
    )

    segments: list[TranscriptSegment] = []
    total_duration = max(info.duration, 1.0)

    for seg in segments_iter:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Vorgang abgebrochen.")

        text = seg.text.strip()
        if text:
            words = [(w.start, w.end) for w in (seg.words or []) if w.end > w.start]
            segments.append(TranscriptSegment(start=seg.start, end=seg.end, text=text, words=words))

        if progress_callback is not None:
            progress_callback("Transkription", min(100.0, seg.end / total_duration * 100))

    print(f"[STT] {len(segments)} Transkript-Segmente erkannt.")
    try:
        _TRANSCRIPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump([[s.start, s.end, s.text, s.words] for s in segments], f, ensure_ascii=False)
    except OSError as e:
        print(f"[STT] Cache konnte nicht gespeichert werden: {e}")
    if progress_callback is not None:
        progress_callback("Transkription", 100.0)
    return segments
