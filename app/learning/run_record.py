"""
Run-Snapshot: wird bei jedem FCPXML-Export gespeichert und haelt fest, WAS das Tool vorgeschlagen hat
(Clips mit stabiler ID, Zeiten im Originalvideo, Merkmale, Cutter-Einstellungen). Gegen diesen Snapshot wird
spaeter die in Resolve fertig bearbeitete Timeline verglichen (siehe matcher.py / feedback.py).

Ablage: <Projekt>/feedback/<Spiel>/runs/<run_id>.json
"""

import dataclasses
import json
import os
import re
from datetime import datetime
from pathlib import Path

from app.export.naming import sanitize_name

SCHEMA_VERSION = 1
FEEDBACK_ROOT = Path(__file__).resolve().parents[2] / "feedback"

# Skalare Metadaten aus intro_metadata, die pro Clip mitgespeichert werden
_META_KEYS = (
    "cluster_size", "point_types", "yolo_count", "audio_count", "score",
    "llm_worthiness_score", "llm_humor_score", "llm_interest_score", "conversation_score",
)


def game_dir(game: str, root=None) -> Path:
    name = re.sub(r"\s+", " ", sanitize_name(game)) or "_unbenannt"
    return Path(root or FEEDBACK_ROOT) / name


def _cfg_snapshot(cfg) -> dict:
    if cfg is None or not dataclasses.is_dataclass(cfg):
        return {}
    snapshot = {}
    for key, value in dataclasses.asdict(cfg).items():
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        snapshot[key] = value
    return snapshot


def _video_fingerprint(path: str) -> dict:
    try:
        stat = os.stat(path)
        return {"size": stat.st_size, "mtime": int(stat.st_mtime)}
    except OSError:
        return {"size": None, "mtime": None}


def build_run_record(game: str, timeline_name: str, fcpxml_path: str, sources: list[dict], cfg=None,
                     cutter_mode: str = "static", combined: bool = False, now: datetime | None = None) -> dict:
    """
    sources: Ergebnisse von analyze_fcpxml_source() (Schluessel "video_path", "clips", "analysis",
    "fps_num", "fps_den"). Die Reihenfolge der Clips entspricht der von intro_metadata.

    cutter_mode: "static" (feste Cutter-Einstellungen) - spaeter "learned". Bei "learned" muessen die
    Clips zusaetzlich "static_start"/"static_end" tragen, damit immer gegen die statische Basis gelernt wird.
    """
    now = now or datetime.now()
    run_id = f"{now:%Y%m%d-%H%M%S}_{sanitize_name(timeline_name)[:60] or 'timeline'}"

    videos = []
    for video_idx, source in enumerate(sources):
        metadata = source.get("analysis", {}).get("intro_metadata", [])
        clips = []
        for clip_idx, clip in enumerate(source["clips"]):
            meta = metadata[clip_idx] if clip_idx < len(metadata) else {}
            entry = {
                "id": f"{run_id}:v{video_idx}:c{clip_idx + 1:03d}",
                "clip_nr": clip_idx + 1,
                "label": clip.get("label", f"Clip {clip_idx + 1}"),
                "start": round(clip["start"], 3),
                "end": round(clip["end"], 3),
                "features": meta.get("features") or {},
                "meta": {key: meta.get(key) for key in _META_KEYS},
            }
            if "static_start" in clip:
                entry["static_start"] = round(clip["static_start"], 3)
                entry["static_end"] = round(clip["static_end"], 3)
            clips.append(entry)

        video_path = source["video_path"]
        videos.append({
            "path": str(Path(video_path).resolve()),
            "filename": Path(video_path).name,
            **_video_fingerprint(video_path),
            "duration": round(source.get("source_duration_sec") or 0.0, 3),
            "fps": [source.get("fps_num"), source.get("fps_den")],
            "clips": clips,
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "game": game,
        "created_at": now.isoformat(timespec="seconds"),
        "timeline_name": timeline_name,
        "fcpxml_path": str(fcpxml_path),
        "combined": bool(combined),
        "cutter_mode": cutter_mode,
        "cfg": _cfg_snapshot(cfg),
        "videos": videos,
    }


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def save_run_record(record: dict, root=None) -> Path:
    path = game_dir(record["game"], root) / "runs" / f"{record['run_id']}.json"
    n = 1
    while path.exists():  # zwei Exporte in derselben Sekunde mit gleichem Namen
        n += 1
        path = path.with_name(f"{record['run_id']}_{n}.json")
    if n > 1:
        record["run_id"] = path.stem
    write_json(path, record)
    return path


def load_json_files(directory: Path) -> list[dict]:
    """Alle JSON-Objekte eines Ordners, aelteste Dateinamen zuerst. Defekte Dateien werden uebersprungen."""
    items = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            items.append(data)
    return items


def load_run_records(game: str, root=None) -> list[dict]:
    return [r for r in load_json_files(game_dir(game, root) / "runs") if "run_id" in r and "videos" in r]
