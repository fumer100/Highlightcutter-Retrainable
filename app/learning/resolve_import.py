"""
Liest eine in DaVinci Resolve (oder einem anderen NLE) exportierte, fertig bearbeitete FCPXML und liefert pro
Timeline-Clip den verwendeten Bereich im ORIGINAL-Video (Quelldatei, Start, Ende in Sekunden).

Unterstuetzt asset-clip (so schreibt dieses Tool) sowie clip mit video/asset-clip-Kind (so exportiert Resolve
haeufig). Zeitlupe/Retiming, Compound-/Multicam-Clips und verbundene Spuren (lane) werden nicht ausgewertet,
aber gezaehlt, damit der Bericht sie nennen kann.
"""

import os
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname


class FcpxmlImportError(ValueError):
    pass


def parse_time(value, default: Fraction | None = Fraction(0)) -> Fraction | None:
    """'123/30s', '5s' oder '0.5s' -> Fraction (Sekunden)."""
    if value is None or value == "":
        return default
    text = str(value).strip()
    if text.endswith("s"):
        text = text[:-1]
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return default


def src_to_path(src: str) -> str:
    """file:///D:/Videos/a.mp4 (auch file://localhost/...) -> D:\\Videos\\a.mp4; Pfade ohne Schema bleiben."""
    if not src:
        return ""
    parsed = urlparse(src)
    if parsed.scheme != "file":
        return src
    path = parsed.path
    if parsed.netloc not in ("", "localhost"):
        path = f"//{parsed.netloc}{path}"  # UNC
    return url2pathname(unquote(path))


def normalize_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(path)) if path else ""


def _read_root(path: str) -> ET.Element:
    p = Path(path)
    if p.is_dir():  # .fcpxmld-Bundle
        p = p / "Info.fcpxml"
    if not p.is_file():
        raise FcpxmlImportError(f"Datei nicht gefunden: {path}")
    try:
        return ET.parse(p).getroot()
    except ET.ParseError as e:
        raise FcpxmlImportError(f"Keine gueltige FCPXML-Datei ({e}).") from e


def _collect_assets(root: ET.Element) -> tuple[dict, set]:
    assets = {}
    unsupported = set()
    resources = root.find("resources")
    if resources is None:
        return assets, unsupported
    for el in resources:
        el_id = el.get("id")
        if el.tag == "asset":
            src = el.get("src")
            if not src:  # FCPXML >= 1.10: Pfad steht in media-rep
                reps = el.findall("media-rep")
                chosen = next((r for r in reps if r.get("kind") == "original-media"), reps[0] if reps else None)
                src = chosen.get("src") if chosen is not None else ""
            assets[el_id] = {
                "name": el.get("name", ""),
                "path": src_to_path(src or ""),
                "start": parse_time(el.get("start")),
            }
        elif el.tag == "media":  # Compound-/Multicam-Ressource
            unsupported.add(el_id)
    return assets, unsupported


def parse_edited_timeline(path: str) -> dict:
    """
    Rueckgabe: {"timeline_name", "clips": [{"name", "asset_name", "path", "src_start", "src_end", "offset",
    "duration"}], "retimed": int, "unsupported": [Beschreibungen]}.
    Zeiten als float-Sekunden. Clips sind nach Timeline-Position sortiert.
    """
    root = _read_root(path)
    assets, unsupported_refs = _collect_assets(root)

    sequences = root.findall(".//sequence")
    if not sequences:
        raise FcpxmlImportError("Die Datei enthaelt keine Timeline (sequence).")
    project = root.find(".//project")
    timeline_name = project.get("name") if project is not None else ""

    clips: list[dict] = []
    skipped = {"retimed": 0, "unsupported": [], "generators": 0}

    def add_clip(el, ref_el, asset_time_in: Fraction):
        asset = assets.get(ref_el.get("ref"))
        if asset is None:
            if ref_el.get("ref") in unsupported_refs:
                skipped["unsupported"].append(f"{el.get('name') or ref_el.get('ref')}: Compound/Multicam")
            else:  # Generator/Effekt (Farbflaeche, Platzhalter ...) - kein Video aus einer Datei
                skipped["generators"] += 1
            return
        if el.find(".//timeMap") is not None:
            skipped["retimed"] += 1
            return
        duration = parse_time(el.get("duration"))
        if duration <= 0:
            return
        file_in = asset_time_in - asset["start"]
        clips.append({
            "name": el.get("name", ""),
            "asset_name": asset["name"],
            "path": asset["path"],
            "src_start": float(file_in),
            "src_end": float(file_in + duration),
            "offset": float(parse_time(el.get("offset"))),
            "duration": float(duration),
        })

    def visit(parent, in_gap=False):
        for el in parent:
            lane = el.get("lane")
            if lane not in (None, "0") and not in_gap:
                continue  # verbundene Spur (Musik, Audio-Duplikate ...)
            if el.tag == "asset-clip":
                add_clip(el, el, parse_time(el.get("start")))
            elif el.tag == "clip":
                ref_el = next((c for c in el if c.tag in ("video", "asset-clip") and c.get("ref")), None)
                if ref_el is None:
                    continue
                # Quellzeit am Clip-Beginn = start des Kindes + (Clip-start - offset des Kindes im Clip)
                asset_time_in = parse_time(ref_el.get("start")) + (
                    parse_time(el.get("start")) - parse_time(ref_el.get("offset")))
                add_clip(el, ref_el, asset_time_in)
            elif el.tag == "video" and el.get("ref"):
                add_clip(el, el, parse_time(el.get("start")))
            elif el.tag in ("ref-clip", "mc-clip", "sync-clip"):
                skipped["unsupported"].append(f"{el.get('name') or el.tag}: {el.tag}")
            elif el.tag == "gap":
                visit(el, in_gap=True)

    for sequence in sequences:
        for spine in sequence.findall("spine"):
            visit(spine)

    clips.sort(key=lambda c: c["offset"])
    return {
        "timeline_name": timeline_name,
        "clips": clips,
        "retimed": skipped["retimed"],
        "generators": skipped["generators"],
        "unsupported": skipped["unsupported"],
    }
