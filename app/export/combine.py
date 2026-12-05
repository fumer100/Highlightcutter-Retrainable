"""
Hilfsfunktionen fuer den Export MEHRERER Videos in EINE FCPXML-Timeline (Solo-Modus):
Formatpruefung und das Zusammenfuehren der Report-Daten (Log/Tabellen) je Video.
Reine Logik ohne ffprobe/ffmpeg, damit sie sich einfach testen laesst.
"""

from fractions import Fraction
from pathlib import Path


def _fps_text(info: dict) -> str:
    fps = Fraction(info["fps_num"], info["fps_den"])
    return f"{float(fps):.3f}".rstrip("0").rstrip(".") + " fps"


def format_label(info: dict) -> str:
    return f"{info['width']}x{info['height']}, {_fps_text(info)}"


def find_format_mismatch(infos: list[dict]) -> str | None:
    """
    infos: [{"path", "fps_num", "fps_den", "width", "height"}, ...] in Timeline-Reihenfolge.
    Eine Timeline hat genau ein Format, deshalb muessen alle Videos dieselbe Framerate und Aufloesung
    haben. Gibt None zurueck, wenn alles passt, sonst eine Fehlermeldung mit den abweichenden Videos.
    """
    if len(infos) < 2:
        return None

    def key(info):
        return (Fraction(info["fps_num"], info["fps_den"]), info["width"], info["height"])

    reference = infos[0]
    odd = [i for i in infos[1:] if key(i) != key(reference)]
    if not odd:
        return None
    lines = [f"Die Videos haben unterschiedliche Formate, eine gemeinsame Timeline ist so nicht moeglich. "
             f"Referenz (erstes Video) {Path(reference['path']).name}: {format_label(reference)}."]
    lines += [f"Abweichend: {Path(i['path']).name}: {format_label(i)}" for i in odd]
    return "\n".join(lines)


def merge_reports(sources: list[dict]) -> dict:
    """
    Fuehrt die Report-Daten der Einzelanalysen (Reihenfolge = Timeline-Reihenfolge) zusammen.
    sources: [{"video_path", "analysis": {"log_text", "timeline_rows", "final_timeline_rows"}}, ...]
    Clip-Nummern laufen durch; die Zeitstempel der finalen Timeline werden um die Laenge der
    vorherigen Videos verschoben, damit sie der Position in der gemeinsamen Timeline entsprechen.
    """
    log_parts: list[str] = []
    timeline_rows: list[tuple] = []
    final_rows: list[tuple] = []
    metadata: list[dict] = []
    clip_nr = 0
    time_offset = 0.0

    for position, source in enumerate(sources, start=1):
        name = Path(source["video_path"]).name
        analysis = source["analysis"]
        log_parts.append(f"{'=' * 70}\nVideo {position}/{len(sources)}: {name}\n{'=' * 70}\n"
                         f"{analysis['log_text']}")

        for _nr, s, e, d in analysis["timeline_rows"]:
            clip_nr += 1
            timeline_rows.append((clip_nr, s, e, d))

        video_end = time_offset
        final_nr = len(final_rows)
        for _nr, fs, fe, d, reason in analysis["final_timeline_rows"]:
            final_nr += 1
            final_rows.append((final_nr, fs + time_offset, fe + time_offset, d, f"Quelle: {name} || {reason}"))
            video_end = max(video_end, fe + time_offset)

        for meta in analysis.get("intro_metadata", []):
            metadata.append({
                **meta,
                "clip_nr": len(metadata) + 1,
                "start_in_output": round(meta["start_in_output"] + time_offset, 3),
                "end_in_output": round(meta["end_in_output"] + time_offset, 3),
                "source_video": name,
            })
        time_offset = video_end

    return {
        "log_text": "\n".join(log_parts),
        "timeline_rows": timeline_rows,
        "final_timeline_rows": final_rows,
        "intro_metadata": metadata,
    }
