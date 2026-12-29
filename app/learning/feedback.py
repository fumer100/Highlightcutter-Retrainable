"""
Rueckimport: liest eine in Resolve fertig bearbeitete FCPXML, ordnet sie dem passenden Export-Run zu und
speichert den Vergleich (Diff) pro Spiel.

Ablage: <Projekt>/feedback/<Spiel>/edits/<run_id>__<Zeitstempel>.json
Pro Run koennen mehrere Importe existieren (z.B. nach weiterem Feinschnitt); zum Lernen zaehlt der neueste.
"""

from datetime import datetime
from pathlib import Path

from app.learning.matcher import match_edit_to_run, run_match_score
from app.learning.resolve_import import FcpxmlImportError, parse_edited_timeline
from app.learning.run_record import game_dir, load_json_files, load_run_records, write_json


class FeedbackError(ValueError):
    pass


def _edits_dir(game: str, root=None) -> Path:
    return game_dir(game, root) / "edits"


def pick_run(runs: list[dict], edit: dict, run_id: str | None = None) -> tuple[dict, float]:
    """Waehlt den Run mit der groessten Zeit-Ueberlappung (bei Gleichstand den neuesten) bzw. den angegebenen."""
    if run_id:
        run = next((r for r in runs if r["run_id"] == run_id), None)
        if run is None:
            raise FeedbackError(f"Run '{run_id}' nicht gefunden.")
        return run, run_match_score(run, edit)
    scored = [(run_match_score(run, edit), run["created_at"], run) for run in runs]
    scored = [s for s in scored if s[0] > 0]
    if not scored:
        raise FeedbackError(
            "Zu dieser Timeline gibt es keinen passenden Export (kein Run mit denselben Videos und "
            "ueberlappenden Zeiten). Wurde die Timeline mit diesem Tool und fuer dieses Spiel exportiert?")
    score, _, run = max(scored, key=lambda s: (s[0], s[1]))
    return run, score


def import_edited_timeline(game: str, fcpxml_path: str, run_id: str | None = None, root=None,
                           now: datetime | None = None) -> dict:
    """Importiert eine bearbeitete Timeline, speichert den Diff und gibt ihn zurueck."""
    runs = load_run_records(game, root)
    if not runs:
        raise FeedbackError(f"Fuer '{game}' gibt es noch keine gespeicherten Exporte. "
                            f"Erst eine FCPXML exportieren, dann in Resolve bearbeiten, dann importieren.")
    try:
        edit = parse_edited_timeline(fcpxml_path)
    except FcpxmlImportError as e:
        raise FeedbackError(str(e)) from e
    if not edit["clips"]:
        raise FeedbackError("In der Timeline wurden keine auswertbaren Clips gefunden.")

    run, _ = pick_run(runs, edit, run_id)
    report = match_edit_to_run(run, edit)
    now = now or datetime.now()
    report["imported_at"] = now.isoformat(timespec="seconds")
    report["edit_source"] = str(fcpxml_path)

    path = _edits_dir(game, root) / f"{run['run_id']}__{now:%Y%m%d-%H%M%S}.json"
    write_json(path, report)
    report["saved_to"] = str(path)
    return report


def load_latest_edits(game: str, root=None) -> list[dict]:
    """Pro Run der neueste Import (Grundlage fuer das spaetere Lernen)."""
    latest: dict[str, dict] = {}
    for edit in load_json_files(_edits_dir(game, root)):  # nach Dateiname = nach Zeit sortiert
        latest[edit["run_id"]] = edit
    return list(latest.values())


def feedback_overview(game: str, root=None) -> dict:
    """Kurzueberblick fuers UI: wie viele Runs/Importe/Clips es gibt."""
    runs = load_run_records(game, root)
    edits = load_latest_edits(game, root)
    imported = {e["run_id"] for e in edits}
    return {
        "game": game,
        "runs": len(runs),
        "runs_imported": len(imported),
        "videos_with_feedback": sum(len(r["videos"]) for r in runs if r["run_id"] in imported),
        "clips_with_feedback": sum(e["summary"]["exported_clips"] for e in edits),
        "added_clips": sum(e["summary"]["added"] for e in edits),
    }
