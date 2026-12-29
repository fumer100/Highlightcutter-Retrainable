"""
Vergleicht einen Run-Snapshot (was das Tool exportiert hat) mit der in Resolve fertig bearbeiteten Timeline.
Zugeordnet wird ueber die ZEIT IM ORIGINALVIDEO (nicht ueber Clip-Namen, die man in Resolve leicht aendert).

Status pro exportiertem Clip:
  kept      - unveraendert uebernommen (Abweichung <= TOLERANCE_SEC)
  adjusted  - Anfang und/oder Ende verschoben (start_delta/end_delta: + = spaeter, - = frueher)
  split     - in mehrere Stuecke zerlegt, dazwischen Teile entfernt (gaps_removed)
  merged    - mit einem Nachbarclip zu einem Stueck verbunden
  deleted   - nicht mehr in der Timeline
Zusaetzlich "added": Bereiche, die du selbst hinzugefuegt hast und die kein exportierter Clip abdeckt.
"""

import re
from statistics import mean, median

from app.learning.resolve_import import normalize_path

TOLERANCE_SEC = 0.1  # ~3 Frames; darunter gilt ein Schnittpunkt als unveraendert (Frame-Rundung)
MIN_OVERLAP_SEC = 0.25  # so viel muss sich ueberlappen, damit zwei Bereiche als "derselbe Clip" gelten
MIN_ADDED_SEC = 0.5  # kuerzere neue Stuecke sind eher Schnitt-Reste als ergaenzte Highlights

STATUSES = ("kept", "adjusted", "split", "merged", "deleted")


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _file_name(path: str) -> str:
    return re.split(r"[\\/]", path)[-1].lower() if path else ""


def same_video(run_video: dict, edit_clip: dict) -> bool:
    """Gleicher Pfad, sonst gleicher Dateiname (Video wurde verschoben/andere Laufwerksbuchstaben)."""
    run_path = normalize_path(run_video.get("path", ""))
    edit_path = normalize_path(edit_clip.get("path", ""))
    if run_path and edit_path and run_path == edit_path:
        return True
    name = (run_video.get("filename") or "").lower()
    return bool(name) and name in {_file_name(edit_path), (edit_clip.get("asset_name") or "").lower()}


def run_match_score(run: dict, edit: dict) -> float:
    """Anteil der bearbeiteten Clip-Dauer (aus Videos dieses Runs), der exportierte Clips des Runs abdeckt."""
    total = matched = 0.0
    for clip in edit["clips"]:
        video = next((v for v in run["videos"] if same_video(v, clip)), None)
        if video is None:
            continue
        total += clip["src_end"] - clip["src_start"]
        matched += sum(_overlap(clip["src_start"], clip["src_end"], k["start"], k["end"]) for k in video["clips"])
    return matched / total if total else 0.0


def _consolidate(fragments: list[list[float]], tol: float) -> list[list[float]]:
    """Fasst Stuecke zusammen, die in der Quelle lueckenlos aneinander liegen (reiner Schnitt ohne Entfernen)."""
    merged: list[list[float]] = []
    for start, end in sorted(fragments):
        if merged and start - merged[-1][1] <= tol:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _round(value):
    return None if value is None else round(value, 3)


def _diff_video(video: dict, video_idx: int, fragments: list[list[float]], tol: float, min_overlap: float):
    clips = video["clips"]
    frags = _consolidate(fragments, tol)
    clip_links: list[list[int]] = [[] for _ in clips]
    frag_links: list[list[int]] = [[] for _ in frags]
    for i, clip in enumerate(clips):
        for j, (fs, fe) in enumerate(frags):
            overlap = _overlap(clip["start"], clip["end"], fs, fe)
            need = min(min_overlap, 0.5 * min(clip["end"] - clip["start"], fe - fs))
            if overlap > 0 and overlap >= need:
                clip_links[i].append(j)
                frag_links[j].append(i)

    results = []
    for i, clip in enumerate(clips):
        linked = [frags[j] for j in clip_links[i]]
        entry = {
            "id": clip["id"], "clip_nr": clip["clip_nr"], "label": clip["label"],
            "video": video["filename"], "video_idx": video_idx,
            "exported": [clip["start"], clip["end"]], "edited": [_round_pair(f) for f in linked],
            "start_delta": None, "end_delta": None, "gaps_removed": [], "merged_with": [],
            "features": clip.get("features") or {}, "meta": clip.get("meta") or {},
        }
        if "static_start" in clip:
            entry["static_exported"] = [clip["static_start"], clip["static_end"]]
        if not linked:
            entry["status"] = "deleted"
            results.append(entry)
            continue

        partners = sorted({k for j in clip_links[i] if len(frag_links[j]) > 1 for k in frag_links[j]} - {i})
        start_delta = linked[0][0] - clip["start"]
        end_delta = linked[-1][1] - clip["end"]
        if partners:
            group = [i, *partners]
            entry["status"] = "merged"
            entry["merged_with"] = [clips[k]["id"] for k in partners]
            start_delta = start_delta if i == min(group) else None
            end_delta = end_delta if i == max(group) else None
        elif len(linked) > 1:
            entry["status"] = "split"
            entry["gaps_removed"] = [[round(a[1], 3), round(b[0], 3)] for a, b in zip(linked, linked[1:])]
        else:
            small = abs(start_delta) <= tol and abs(end_delta) <= tol
            entry["status"] = "kept" if small else "adjusted"
        entry["start_delta"], entry["end_delta"] = _round(start_delta), _round(end_delta)
        results.append(entry)

    added = [
        {"video": video["filename"], "video_idx": video_idx, "start": round(fs, 3), "end": round(fe, 3),
         "duration": round(fe - fs, 3)}
        for j, (fs, fe) in enumerate(frags) if not frag_links[j] and fe - fs >= MIN_ADDED_SEC
    ]
    return results, added


def _round_pair(pair):
    return [round(pair[0], 3), round(pair[1], 3)]


def _summarize(clips: list[dict], added: list[dict]) -> dict:
    counts = {status: sum(1 for c in clips if c["status"] == status) for status in STATUSES}
    total = len(clips)
    start_deltas = [c["start_delta"] for c in clips if c["start_delta"] is not None and c["status"] != "deleted"]
    end_deltas = [c["end_delta"] for c in clips if c["end_delta"] is not None and c["status"] != "deleted"]
    return {
        "exported_clips": total,
        **counts,
        "added": len(added),
        "added_seconds": round(sum(a["duration"] for a in added), 3),
        "kept_rate": round((total - counts["deleted"]) / total, 3) if total else None,
        "unchanged_rate": round(counts["kept"] / total, 3) if total else None,
        "mean_start_delta": round(mean(start_deltas), 3) if start_deltas else None,
        "median_start_delta": round(median(start_deltas), 3) if start_deltas else None,
        "mean_end_delta": round(mean(end_deltas), 3) if end_deltas else None,
        "median_end_delta": round(median(end_deltas), 3) if end_deltas else None,
    }


def match_edit_to_run(run: dict, edit: dict, tol: float = TOLERANCE_SEC,
                      min_overlap: float = MIN_OVERLAP_SEC) -> dict:
    """Videos des Runs, die in der bearbeiteten Timeline gar nicht vorkommen, werden NICHT als geloescht
    gewertet (sonst wuerde das Importieren einer Timeline eines anderen Videos alles als Loeschung zaehlen).
    Alles in der Timeline, was nicht aus einem Video des Runs stammt (Intro, Memes, Musik, Generatoren ...),
    wird nur gezaehlt ("foreign"/"generators") und beeinflusst weder Zuordnung noch Status."""
    clips: list[dict] = []
    added: list[dict] = []
    videos_not_in_edit: list[str] = []
    for video_idx, video in enumerate(run["videos"]):
        fragments = [[c["src_start"], c["src_end"]] for c in edit["clips"] if same_video(video, c)]
        if not fragments:
            videos_not_in_edit.append(video["filename"])
            continue
        video_clips, video_added = _diff_video(video, video_idx, fragments, tol, min_overlap)
        clips += video_clips
        added += video_added

    return {
        "run_id": run["run_id"],
        "game": run["game"],
        "run_timeline_name": run.get("timeline_name", ""),
        "edit_timeline_name": edit.get("timeline_name", ""),
        "cutter_mode": run.get("cutter_mode", "static"),
        "match_score": round(run_match_score(run, edit), 3),
        "summary": _summarize(clips, added),
        "clips": clips,
        "added": added,
        "videos_not_in_edit": videos_not_in_edit,
        "skipped": {
            "retimed": edit.get("retimed", 0),
            "unsupported": edit.get("unsupported", []),
            "generators": edit.get("generators", 0),
            "foreign": sum(1 for c in edit["clips"] if not any(same_video(v, c) for v in run["videos"])),
        },
    }
