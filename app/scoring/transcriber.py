"""
Speech-to-Text via faster-whisper (CTranslate2, GPU-beschleunigt).

Liefert zeitgestempelte Transkript-Segmente. Diese dienen als zusaetzlicher
Kontext fuer das LLM-Wertigkeits-Scoring (Humor/Interessantheit anhand von
Sprache/Kommentar/Lachen-Beschreibung im Transkript), unabhaengig von den
YOLO-/Audio-Peak-Signalen.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import os
import subprocess
import tempfile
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


def _cache_path(video_path: str, model_size: str, language: str | None, audio_track: int = 0,
                initial_prompt: str | None = None) -> Path:
    video_file = Path(video_path).resolve()
    stat = video_file.stat()
    parts = [str(video_file), str(stat.st_size), str(stat.st_mtime), model_size, language or "auto", _CACHE_FORMAT]
    # Nur bei Abweichung vom Standard anhaengen, damit bestehende Transkripte gueltig bleiben
    if audio_track:
        parts.append(f"track{audio_track}")
    if initial_prompt:
        parts.append("prompt:" + hashlib.sha1(initial_prompt.encode("utf-8")).hexdigest())
    return _TRANSCRIPT_CACHE_DIR / f"{hashlib.sha1('|'.join(parts).encode('utf-8')).hexdigest()}.json"


def count_audio_streams(video_path: str) -> int:
    """Anzahl der Audiospuren (0, falls ffprobe fehlschlaegt)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
             video_path],
            capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    return len([line for line in out.stdout.splitlines() if line.strip()]) if out.returncode == 0 else 0


@contextmanager
def _audio_source(video_path: str, audio_track: int):
    """Liefert den Pfad, den Whisper lesen soll. audio_track 0 = Standard (Whisper liest die erste Spur selbst);
    N >= 1 = N-te Audiospur (z.B. Mikrofon auf eigener OBS-Spur) - wird per ffmpeg als 16-kHz-Mono-WAV
    extrahiert und danach wieder geloescht. Bei Problemen faellt es mit Hinweis auf die erste Spur zurueck."""
    if not audio_track:
        yield video_path
        return

    count = count_audio_streams(video_path)
    if count == 0:
        print("[STT] Audio-Spuren konnten nicht gelesen werden - verwende die Standard-Spur.")
        yield video_path
        return
    if audio_track > count:
        print(f"[STT] Das Video hat nur {count} Audio-Spur(en), Spur {audio_track} gibt es nicht - verwende Spur 1.")
        yield video_path
        return
    if count == 1:
        yield video_path
        return

    print(f"[STT] Video hat {count} Audio-Spuren - transkribiere Spur {audio_track}.")
    fd, tmp_path = tempfile.mkstemp(suffix=".wav", prefix="whisper_track_")
    os.close(fd)
    try:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", video_path, "-map", f"0:a:{audio_track - 1}", "-vn",
             "-ac", "1", "-ar", "16000", tmp_path],
            capture_output=True, text=True,
        )
        if result.returncode != 0 or os.path.getsize(tmp_path) == 0:
            print(f"[STT] Spur {audio_track} konnte nicht extrahiert werden ({result.stderr.strip()[:200]}) - "
                  f"verwende Spur 1.")
            yield video_path
        else:
            yield tmp_path
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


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
    audio_track: int = 0,
    initial_prompt: str | None = None,
) -> list[TranscriptSegment]:
    """Transkribiert die Audiospur von video_path. Dekodiert die Audiospur selbst (ffmpeg/av).
    audio_track: 0 = Standard (erste Spur), N >= 1 = N-te Audiospur (z.B. Mikrofon auf eigener OBS-Spur).
    initial_prompt: Fachbegriffe/Namen/Insider, die Whisper richtig schreiben soll.
    Das Ergebnis wird pro Video+Modell+Sprache+Spur+Prompt gecacht (erneute Laeufe/FCPXML-Exporte sparen die
    Transkription)."""
    initial_prompt = (initial_prompt or "").strip() or None
    cache_file = _cache_path(video_path, model_size, language, audio_track, initial_prompt)
    cached = _load_cached(cache_file) if cache_file.exists() else None
    if cached is not None:
        print(f"[STT] Transkript aus Cache geladen ({len(cached)} Segmente).")
        if progress_callback is not None:
            progress_callback("Transkription", 100.0)
        return cached

    model = _get_model(model_size)

    print("[STT] Transkribiere Audiospur ...")
    with _audio_source(video_path, audio_track) as audio_path:
        segments_iter, info = model.transcribe(
            audio_path,
            language=language,
            vad_filter=True,
            beam_size=1,
            word_timestamps=True,
            initial_prompt=initial_prompt,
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
