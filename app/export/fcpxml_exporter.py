"""
FCPXML-Export: baut aus bereits berechneten Highlight-Segmenten eine
Timeline (FCPXML 1.9), OHNE das Video zu schneiden/zu rendern - zum
Importieren in DaVinci Resolve (Datei > Importieren > Timeline).

Jeder Clip wird als asset-clip auf dieselbe Quelldatei referenziert (In-/
Out-Punkte wie im Original), es entsteht also ein reiner Rohschnitt/Pointer
auf das Originalvideo - keine neue Videodatei.

Die Top-N Clips bekommen einen roten Marker in der Clip-Mitte. Resolve
mappt FCPXML "To-Do"-Marker mit completed="0" auf die Farbe Rot.
"""

from fractions import Fraction
from pathlib import Path
from xml.sax.saxutils import escape

# escape() ersetzt sonst keine Anfuehrungszeichen - in Attributwerten (Titel vom LLM!) braeche das das XML
_QUOTE_ENTITY = {'"': "&quot;"}


def _rational_time(seconds: float, fps: Fraction) -> str:
    """Rundet auf den naechsten Frame und gibt die Zeit als exaktes Rational
    (z.B. "12345/30000s") zurueck - vermeidet Rundungsfehler/Off-by-one-Frame
    Probleme beim Import."""
    return _frames_time(round(seconds * fps), fps)


def _frames_time(frames: int, fps: Fraction) -> str:
    """Gibt eine ganze Frame-Anzahl als exaktes Rational zurueck."""
    value = (Fraction(1, 1) / fps) * frames
    return f"{value.numerator}/{value.denominator}s"


def build_fcpxml(
    video_path: str,
    clips: list[dict],
    fps_num: int,
    fps_den: int,
    width: int,
    height: int,
    source_duration_sec: float,
    project_name: str,
    top_marker_indices: set,
) -> str:
    """
    clips: Liste von {"start": float, "end": float, "label": str,
    "marker_label": str} - start/end in Sekunden im ORIGINAL-Video, in
    finaler Schnitt-Reihenfolge (so wie sie auch aneinandergehaengt wuerden).

    top_marker_indices: Indizes in 'clips', die einen roten Marker in der
    Clip-Mitte bekommen sollen.
    """
    return build_fcpxml_combined(
        sources=[{
            "video_path": video_path,
            "clips": clips,
            "source_duration_sec": source_duration_sec,
            "top_marker_indices": top_marker_indices,
        }],
        fps_num=fps_num,
        fps_den=fps_den,
        width=width,
        height=height,
        project_name=project_name,
    )


def build_fcpxml_combined(
    sources: list[dict],
    fps_num: int,
    fps_den: int,
    width: int,
    height: int,
    project_name: str,
) -> str:
    """
    Baut EINE Timeline aus den Clips mehrerer Quellvideos, hintereinander in
    der Reihenfolge von 'sources' (Solo-Modus, kein Multicam). Alle Quellen
    muessen dieselbe Framerate/Aufloesung haben (die Timeline hat genau ein
    Format) - das prueft der Aufrufer.

    sources: [{"video_path": str, "clips": [{"start", "end", "label",
    "marker_label"}], "source_duration_sec": float, "top_marker_indices":
    set}, ...] - clips/top_marker_indices wie bei build_fcpxml.
    """
    fps = Fraction(fps_num, fps_den)
    frame_duration_frac = Fraction(1, 1) / fps
    frame_duration = f"{frame_duration_frac.numerator}/{frame_duration_frac.denominator}s"

    # Alle Clip-Positionen in GANZEN FRAMES berechnen. Start und Laenge werden je Clip gerundet und die
    # Timeline-Position ist die Summe der bereits gerundeten Laengen - so schliessen die Clips exakt
    # aneinander (keine Ueberlappung/Luecke von 1 Frame, sonst legt Resolve das Audio auf eine 2. Spur).
    # Das gilt auch ueber Videogrenzen hinweg: der Offset laeuft ueber alle Quellen weiter.
    resource_lines = [
        f'    <format id="r1" name="HighlightCutterFormat" frameDuration="{frame_duration}" '
        f'width="{width}" height="{height}"/>',
    ]
    frame_clips = []
    offset_frames = 0
    for source_idx, source in enumerate(sources):
        asset_id = f"r{source_idx + 2}"
        video_path = source["video_path"]
        asset_uri = Path(video_path).resolve().as_uri()
        asset_duration = _rational_time(source["source_duration_sec"], fps)
        resource_lines.append(
            f'    <asset id="{asset_id}" name="{escape(Path(video_path).name)}" '
            f'src="{escape(asset_uri)}" start="0s" duration="{asset_duration}" '
            f'hasVideo="1" hasAudio="1" format="r1" audioSources="1" audioChannels="2"/>'
        )

        asset_frames = round(source["source_duration_sec"] * fps)
        top_marker_indices = source["top_marker_indices"]
        for idx, clip in enumerate(source["clips"]):
            start_frames = max(0, round(clip["start"] * fps))
            dur_frames = max(1, round((clip["end"] - clip["start"]) * fps))
            if asset_frames and start_frames + dur_frames > asset_frames:
                dur_frames = max(1, asset_frames - start_frames)
            frame_clips.append((asset_id, idx, clip, idx in top_marker_indices, start_frames, dur_frames, offset_frames))
            offset_frames += dur_frames

    seq_duration = _frames_time(offset_frames, fps)

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<!DOCTYPE fcpxml>",
        '<fcpxml version="1.9">',
        "  <resources>",
        *resource_lines,
        "  </resources>",
        "  <library>",
        '    <event name="Highlight Cutter Export">',
        f'      <project name="{escape(project_name)}">',
        f'        <sequence format="r1" duration="{seq_duration}">',
        "          <spine>",
    ]

    for asset_id, idx, clip, is_top, start_frames, dur_frames, clip_offset_frames in frame_clips:
        offset = _frames_time(clip_offset_frames, fps)
        start = _frames_time(start_frames, fps)
        clip_dur = _frames_time(dur_frames, fps)
        name = escape(clip.get("label", f"Clip {idx + 1}"), _QUOTE_ENTITY)

        markers = []
        if clip.get("topic_marker"):
            # Themen-Titel (Gespraechsmodus) am Clip-Anfang, damit man in Resolve sofort sieht, worum es geht
            markers.append((start_frames, clip["topic_marker"]))
        if is_top:
            markers.append((start_frames + dur_frames // 2, clip.get("marker_label", "Top Highlight")))

        if markers:
            lines.append(
                f'            <asset-clip ref="{asset_id}" name="{name}" offset="{offset}" '
                f'start="{start}" duration="{clip_dur}">'
            )
            for marker_frames, marker_text in markers:
                lines.append(
                    f'              <marker start="{_frames_time(marker_frames, fps)}" duration="{frame_duration}" '
                    f'value="{escape(marker_text, _QUOTE_ENTITY)}" completed="0"/>'
                )
            lines.append("            </asset-clip>")
        else:
            lines.append(
                f'            <asset-clip ref="{asset_id}" name="{name}" offset="{offset}" '
                f'start="{start}" duration="{clip_dur}"/>'
            )

    lines += [
        "          </spine>",
        "        </sequence>",
        "      </project>",
        "    </event>",
        "  </library>",
        "</fcpxml>",
    ]

    return "\n".join(lines)


def build_fcpxml_multicam(
    perspectives: list[dict],
    segments: list[dict],
    global_duration_sec: float,
    fps_num: int,
    fps_den: int,
    width: int,
    height: int,
    project_name: str,
    debug_segment_titles: bool = False,
    debug_segment_texts: list[str] | None = None,
) -> str:
    """
    Baut eine FCPXML-Timeline mit MEHREREN Videospuren fuer den
    COOP-Multicam-Cutter (siehe docs/coop-multicam-cutter-roadmap.md
    Abschnitt 4.1):

      - je eine UNTERE Spur (lane 1..N) pro Perspektive mit der KOMPLETTEN
        synchronisierten Rohaufnahme ueber die gesamte Matchdauer - in
        Resolve frei manuell gegen die Auto-Schnitt-Spur austauschbar.
      - eine OBERSTE Spur (lane N+1) mit dem Auto-Schnitt-Vorschlag des
        COOP-Directors (luecklos aneinandergereihte Segmente, je eins pro
        gewaehlter Perspektive) - das ist die Spur, die beim Rendern
        sichtbar ist.

    Technisch werden alle Spuren als an einen einzigen, die gesamte
    Timeline umspannenden <gap> angehaengte (per "lane") <asset-clip>s
    umgesetzt - das vermeidet das fehleranfaellige, Resolve-Versions-
    abhaengige native FCPXML-"Multicam-Clip"-Element (<mc-clip>).

    perspectives: [{"video_path": str, "label": str | None, "offset": float,
                    "duration": float}, ...] - offset/duration wie von
                   coop_sync/coop_multicam geliefert (global_time =
                   local_time - offset).
    segments: [{"perspective": video_path, "global_start": float,
                "global_end": float, "local_start": float}, ...], sortiert
              nach global_start (direkt aus analyze_coop_match()["segments"]).
    global_duration_sec: Gesamtlaenge der Timeline (i.d.R. die Dauer der
                          Anker-Perspektive).
    debug_segment_titles: Debug-Option - blendet pro Segment "Segment #001 -
                          <Perspektive>" oben mittig als eigene, editierbare
                          Titel-Spur (lane N+2, ueber der Auto-Schnitt-Spur)
                          ein. Nutzt das FCPXML-"Basic Title"-Effekt-UID, das
                          DaVinci Resolve beim Import auf seinen eigenen
                          Text+-Generator abbildet (kein natives Apple-Motion-
                          Template noetig).
    debug_segment_texts: optional - EIN mehrzeiliger Text pro Segment
                          (gleiche Reihenfolge/Laenge wie `segments`), der
                          statt des kurzen "Segment #001 - Perspektive"-Labels
                          als Titel-Inhalt angezeigt wird (z.B. der komplette
                          Entscheidungs-Log-Eintrag inkl. Ausloeser/Peak-Score/
                          Alternative/Ausnahmefaelle - siehe
                          coop_multicam.build_debug_title_texts()). Ohne
                          diesen Parameter (None) bleibt es beim kurzen Label.
    """
    fps = Fraction(fps_num, fps_den)
    frame_duration_frac = Fraction(1, 1) / fps
    frame_duration = f"{frame_duration_frac.numerator}/{frame_duration_frac.denominator}s"

    asset_ids = {}
    resource_lines = [
        f'    <format id="r1" name="CoopMulticamFormat" frameDuration="{frame_duration}" '
        f'width="{width}" height="{height}" colorSpace="1-1-1 (Rec. 709)"/>',
    ]
    for idx, persp in enumerate(perspectives):
        asset_id = f"r{idx + 2}"
        asset_ids[persp["video_path"]] = asset_id
        asset_uri = Path(persp["video_path"]).resolve().as_uri()
        asset_duration = _rational_time(persp["duration"], fps)
        resource_lines.append(
            f'    <asset id="{asset_id}" name="{escape(Path(persp["video_path"]).name)}" '
            f'src="{escape(asset_uri)}" start="0s" duration="{asset_duration}" '
            f'hasVideo="1" hasAudio="1" format="r1" audioSources="1" audioChannels="2"/>'
        )

    title_effect_id = f"r{len(perspectives) + 2}"
    if debug_segment_titles:
        resource_lines.append(
            f'    <effect id="{title_effect_id}" name="Basic Title" '
            f'uid=".../Titles.localized/Build In:Out.localized/Basic Title.localized/Basic Title.moti"/>'
        )

    global_duration_frames = round(global_duration_sec * fps)
    seq_duration = _frames_time(global_duration_frames, fps)

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<!DOCTYPE fcpxml>",
        '<fcpxml version="1.9">',
        "  <resources>",
        *resource_lines,
        "  </resources>",
        "  <library>",
        '    <event name="Highlight Cutter COOP Export">',
        f'      <project name="{escape(project_name)}">',
        f'        <sequence format="r1" duration="{seq_duration}">',
        "          <spine>",
        # Alle Spuren haengen als Lanes an diesem einen, die ganze Timeline
        # umspannenden Gap - offset="0s"/start="0s" sorgt dafuer, dass die
        # "offset"-Werte der angehaengten Lane-Clips direkt der ABSOLUTEN
        # Sequenz-Position entsprechen (keine Koordinaten-Umrechnung noetig).
        f'            <gap name="Timeline" offset="0s" start="0s" duration="{seq_duration}">',
    ]

    # --- Untere Spuren: je 1 Clip pro Perspektive (komplette Rohaufnahme,
    # gekappt auf den global sichtbaren Bereich [0, global_duration_sec]) ---
    for idx, persp in enumerate(perspectives):
        lane = idx + 1
        offset = persp["offset"]
        duration = persp["duration"]

        avail_start = -offset  # == coop_sync.to_global_time(0.0, offset)
        avail_end = duration - offset  # == coop_sync.to_global_time(duration, offset)
        clipped_start = max(0.0, avail_start)
        clipped_end = min(global_duration_sec, avail_end)

        if clipped_end <= clipped_start:
            # Perspektive ueberlappt zeitlich gar nicht mit der sichtbaren Timeline.
            continue

        offset_frames = round(clipped_start * fps)
        start_frames = round((clipped_start + offset) * fps)  # to_local_time(clipped_start, offset)
        dur_frames = max(1, round((clipped_end - clipped_start) * fps))

        name = escape(persp.get("label") or Path(persp["video_path"]).stem)
        lines.append(
            f'              <asset-clip ref="{asset_ids[persp["video_path"]]}" name="{name}" '
            f'lane="{lane}" offset="{_frames_time(offset_frames, fps)}" '
            f'start="{_frames_time(start_frames, fps)}" duration="{_frames_time(dur_frames, fps)}"/>'
        )

    # --- Oberste Spur: Auto-Schnitt-Vorschlag des Directors (luecklos) ---
    top_lane = len(perspectives) + 1
    offset_frames = 0
    for seg_idx, seg in enumerate(segments, start=1):
        asset_id = asset_ids.get(seg["perspective"])
        if asset_id is None:
            continue

        start_frames = round(seg["local_start"] * fps)
        dur_frames = max(1, round((seg["global_end"] - seg["global_start"]) * fps))
        if offset_frames + dur_frames > global_duration_frames:
            dur_frames = max(1, global_duration_frames - offset_frames)

        name = escape(f"Director: {Path(seg['perspective']).stem}")
        start_t = _frames_time(start_frames, fps)
        dur_t = _frames_time(dur_frames, fps)

        if not debug_segment_titles:
            lines.append(
                f'              <asset-clip ref="{asset_id}" name="{name}" lane="{top_lane}" '
                f'offset="{_frames_time(offset_frames, fps)}" start="{start_t}" duration="{dur_t}"/>'
            )
        else:
            # Der Debug-Titel wird als CONNECTED CLIP innerhalb des Director-
            # asset-clips verschachtelt (statt als eigenstaendiges Geschwister-
            # Element direkt am Timeline-Gap) - exakt wie bei Final Cut/Resolve
            # ueblich und von Resolve beim Import auch so erwartet, damit das
            # "Basic Title" tatsaechlich ueber dem Video compositet wird statt
            # unsichtbar zu bleiben. lane="1" ist hier relativ zu DIESEM Clip
            # (eine Lane hoeher als sein direkter Elter), nicht zur Gesamt-
            # Timeline. offset eines verschachtelten Clips wird im Koordinaten-
            # system des Elternclips geschrieben (offset = parent "start", da
            # der Titel exakt zeitgleich mit dem Clip beginnen und enden soll).
            lines.append(
                f'              <asset-clip ref="{asset_id}" name="{name}" lane="{top_lane}" '
                f'offset="{_frames_time(offset_frames, fps)}" start="{start_t}" duration="{dur_t}">'
            )

            segment_label = escape(f"Segment #{seg_idx:03d} - {Path(seg['perspective']).stem}")
            rich_text = debug_segment_texts[seg_idx - 1] if debug_segment_texts is not None and seg_idx - 1 < len(debug_segment_texts) else None
            display_text = escape(rich_text) if rich_text is not None else segment_label
            # Oben mittig: x=0 (horizontal zentriert), y positiv = Richtung oberer Bildrand.
            # WICHTIG: adjust-transform "position" ist laut Apple-FCPXML-Referenz NICHT in
            # Pixeln, sondern in PROZENT DER FRAME-HOEHE angegeben (z.B. verschiebt
            # position="0 10" bei 1080px Hoehe um 108px - 10% von 1080). Der fruehere Code
            # schrieb hier faelschlich einen Pixelwert (height * 0.42), der dann als
            # "42 * height Prozent" interpretiert wurde und den Titel weit ausserhalb des
            # sichtbaren Bildes platzierte. Da unsere Zielposition oehnehin "42% der
            # Frame-Hoehe nach oben" ist, ist der korrekte Wert einfach die Konstante 42
            # (unabhaengig von der tatsaechlichen Aufloesung).
            # Der ausfuehrliche Entscheidungs-Log-Text (mehrzeilig) braucht mehr Platz und
            # ist links ausgerichtet (wie ein Log-Block), der kurze Fallback bleibt mittig
            # oben mit grosser Schrift.
            if rich_text is not None:
                title_y = 10
                font_size = 26
                alignment = "left"
            else:
                title_y = 42
                font_size = 48
                alignment = "center"
            style_id = f"segTitleStyle{seg_idx}"
            lines.append(
                f'                <title ref="{title_effect_id}" name="{segment_label}" '
                f'lane="1" offset="{start_t}" start="0s" duration="{dur_t}">'
            )
            lines.append(f'                  <adjust-transform position="0 {title_y}"/>')
            lines.append("                  <text>")
            lines.append(f'                    <text-style ref="{style_id}">{display_text}</text-style>')
            lines.append("                  </text>")
            lines.append(
                f'                  <text-style-def id="{style_id}">'
                f'<text-style font="Helvetica" fontSize="{font_size}" fontFace="Bold" '
                f'fontColor="1 1 1 1" alignment="{alignment}" strokeColor="0 0 0 1" strokeWidth="2"/>'
                "</text-style-def>"
            )
            lines.append("                </title>")
            lines.append("              </asset-clip>")

        offset_frames += dur_frames

    lines += [
        "            </gap>",
        "          </spine>",
        "        </sequence>",
        "      </project>",
        "    </event>",
        "  </library>",
        "</fcpxml>",
    ]

    return "\n".join(lines)
