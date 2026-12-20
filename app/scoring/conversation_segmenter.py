"""
Gespraechsmodus: interessante Gespraechs-Abschnitte aus dem Transkript finden
und per Jump-Cut auf die gesprochenen Stellen straffen.

Ablauf (alle Schnittpunkte kommen deterministisch aus den Whisper-Zeitstempeln,
das LLM entscheidet nur, ob ein Block INTERESSANT ist):

  1. build_conversation_blocks:   Transkript -> Themenbloecke (lange Sprechpause
                                  = neuer Block, zu lange Bloecke werden an der
                                  groessten internen Pause geteilt)
  2. score_conversation_blocks:   LLM bewertet jeden Block (Humor, Streit/Drama,
                                  Fakt/Geschichte, Emotion) - Fuellstoff faellt raus
  3. shape_block_spans:           Innerhalb eines behaltenen Blocks werden
                                  Sprechpausen herausgeschnitten (Jump-Cut), ausser
                                  dort passiert etwas (YOLO-Event / lauter Moment).
"""

import numpy as np

from app.scoring.worthiness_scorer import score_windows

_MIN_SPAN_SPEECH_SEC = 0.5   # isolierte Mini-Schnipsel (z.B. einzelnes "ja") nicht als eigener Clip
_MAX_EXCERPT_CHARS = 1800

_CONVERSATION_PROMPT = """Du bewertest zusammenhaengende Gespraechs-Abschnitte eines \
Gaming-Streamers/Let's-Players, in denen spielerisch gerade wenig passiert. Du bekommst \
pro Abschnitt das Transkript und Kennzahlen (Dauer, Sprechanteil, Lautstaerke-Anteil). \
Du bekommst NIE das Video oder Audio selbst.

Entscheide, ob ein Zuschauer diesen Abschnitt in einem Highlight-Video sehen WILL.
Interessant sind:
- Humor/Lachen, witzige Kommentare, Pointen
- Streit, Diskussion, Drama, Meinungsverschiedenheit
- interessante Fakten, Geschichten oder Anekdoten
- starke Emotion (Aufregung, Schreien, Frust, Begeisterung)
NICHT interessant ist Fuellstoff: Smalltalk ohne Inhalt, Bestaetigungen ("ja", "okay", \
"mhm"), Selbstgespraech zum Spielablauf, Technik-/Menue-Gerede, Wiederholungen, \
unzusammenhaengende Satzfetzen.

Bewerte pro Abschnitt:
- score (0-100): wie sehenswert der Abschnitt ist. Fuellstoff = unter 30. Nur \
wirklich unterhaltsame/spannende Abschnitte ueber 60.
- humor_score (0-100): wie lustig.
- interest_score (0-100): wie inhaltlich interessant (Story, Fakt, Streit, Emotion).
- reason: EIN kurzer deutscher Satz.
- title: kurzer deutscher Titel (3-8 Woerter), der das THEMA des Abschnitts benennt, \
z.B. "Untergang von BF6: KI macht alles kaputt". Auch bei Fuellstoff ein sachlicher Titel.

Antworte NUR mit JSON in exakt diesem Format, ohne zusaetzlichen Text:
{"results": [{"index": 0, "score": 0-100, "humor_score": 0-100, "interest_score": 0-100, "title": "...", "reason": "..."}]}

Die Liste "results" muss GENAU so viele Eintraege haben wie Abschnitte im Input, \
in der gleichen Reihenfolge (index = Position im Input, beginnend bei 0)."""


def _fmt_clock(sec: float) -> str:
    total = int(round(sec))
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def format_conversation_log(rows: list[dict]) -> str:
    """Gespraechs-Log: pro Themenblock Zeitbereich im Quellvideo, Titel und Interessantheits-Score.
    rows: Ergebnis von score_conversation_blocks (optional mit "source_video" bei mehreren Videos)."""
    lines = ["Gespraechs-Log - Zeitstempel im ORIGINALVIDEO", "=" * 90, ""]
    current_source = None
    for row in sorted(rows, key=lambda r: (r.get("source_order", 0), r["start"])):
        source = row.get("source_video")
        if source and source != current_source:
            lines += [f"--- {source} ---", ""]
            current_source = source
        tag = "BEHALTEN" if row["kept"] else "verworfen"
        lines.append(f"{_fmt_clock(row['start'])} - {_fmt_clock(row['end'])}  |  {row['title']}  |  "
                     f"Score {row['score']:.0f}  [{tag}]")
        lines.append(f"    Humor {row['humor_score']:.0f}, Interesse {row['interest_score']:.0f} - {row['reason']}")
        lines.append("")
    return "\n".join(lines)


def _split_long_run(run: list, max_block_sec: float) -> list[list]:
    """Teilt eine lange Segmentfolge nur ZWISCHEN Segmenten, bevorzugt an der groessten Pause."""
    if len(run) < 2 or run[-1].end - run[0].start <= max_block_sec:
        return [run]

    candidates = [i for i in range(len(run) - 1) if run[i].end - run[0].start <= max_block_sec]
    if not candidates:
        candidates = [0]
    balanced = [i for i in candidates if run[i].end - run[0].start >= max_block_sec * 0.4]
    pool = balanced or candidates
    # Bei gleich grossen Luecken (z.B. Raster-Zeitstempel) den spaetesten Kandidaten nehmen, nicht den fruehesten
    split_at = max(pool, key=lambda i: (round(run[i + 1].start - run[i].end, 2), i))

    return _split_long_run(run[:split_at + 1], max_block_sec) + _split_long_run(run[split_at + 1:], max_block_sec)


def build_conversation_blocks(transcript: list, cfg) -> list[dict]:
    """Gruppiert Transkript-Segmente zu Themenbloecken und verwirft zu wenig Gesprochenes."""
    runs: list[list] = []
    current: list = []
    for seg in sorted(transcript, key=lambda s: s.start):
        if current and seg.start - current[-1].end >= cfg.conversation_topic_gap_sec:
            runs.append(current)
            current = []
        current.append(seg)
    if current:
        runs.append(current)

    blocks = []
    for run in runs:
        for part in _split_long_run(run, cfg.conversation_max_block_sec):
            speech_sec = sum(s.end - s.start for s in part)
            if speech_sec < cfg.conversation_min_speech_sec:
                continue
            blocks.append({
                "start": part[0].start,
                "end": part[-1].end,
                "segments": part,
                "speech_sec": speech_sec,
            })
    return blocks


def _loud_ratio(rms: np.ndarray, times: np.ndarray, start: float, end: float, threshold: float) -> float:
    mask = (times >= start) & (times <= end)
    window = rms[mask]
    return float(np.mean(window >= threshold)) if len(window) else 0.0


def _build_block_payload(block: dict, rms, times, loud_threshold, cfg, game_name, game_context) -> dict:
    text = " ".join(s.text for s in block["segments"])
    if len(text) > _MAX_EXCERPT_CHARS:
        half = _MAX_EXCERPT_CHARS // 2
        text = text[:half] + " [...] " + text[-half:]

    payload = {
        "game": game_name or "unbekannt",
        "duration_sec": round(block["end"] - block["start"], 1),
        "speech_sec": round(block["speech_sec"], 1),
        "transcript": text,
    }
    if game_context:
        payload["game_glossary"] = game_context
    if not cfg.ignore_audio and rms is not None and len(rms):
        payload["loud_ratio_in_block"] = round(_loud_ratio(rms, times, block["start"], block["end"], loud_threshold), 3)
    return payload


def score_conversation_blocks(blocks: list[dict], rms, times, cfg, game_name=None, game_context=None):
    """Bewertet Bloecke per LLM. Gibt (behaltene Bloecke, Log-Zeilen fuer ALLE Bloecke) zurueck;
    behalten wird ab conversation_interest_threshold.

    Faellt das LLM aus, werden die Bloecke verworfen (Fail-Closed): bei langen
    Aufnahmen wuerde "alles Gesprochene behalten" das Highlight-Video fluten.
    """
    if not blocks:
        return [], []

    loud_threshold = float(np.percentile(rms, 75.0)) if rms is not None and len(rms) else 0.0
    payloads = [_build_block_payload(b, rms, times, loud_threshold, cfg, game_name, game_context) for b in blocks]

    print(f"\n[Gespraech] Bewerte {len(payloads)} Gespraechs-Bloecke per LLM ({cfg.llm_provider}/{cfg.llm_model}) ...")
    results = score_windows(
        payloads,
        llm_model=cfg.llm_model,
        batch_size=cfg.llm_batch_size,
        provider=cfg.llm_provider,
        ollama_base_url=cfg.ollama_base_url,
        system_prompt=_CONVERSATION_PROMPT,
        fallback_score=0.0,
    )

    kept = []
    rows = []
    for block, r in zip(blocks, results):
        scored = dict(block)
        scored["score"] = r["score"]
        scored["humor_score"] = r["humor_score"]
        scored["interest_score"] = r["interest_score"]
        scored["reason"] = r["reason"]
        scored["title"] = r.get("title") or "(ohne Titel)"
        keep = r["score"] >= cfg.conversation_interest_threshold
        rows.append({
            "start": block["start"], "end": block["end"], "title": scored["title"],
            "score": r["score"], "humor_score": r["humor_score"], "interest_score": r["interest_score"],
            "reason": r["reason"], "kept": keep,
        })
        print(f"  [Gespraech] {'BEHALTEN' if keep else 'VERWORFEN'} score={r['score']:.0f} "
              f"(humor={r['humor_score']:.0f}, interesse={r['interest_score']:.0f}) "
              f"{block['start']:.1f}s -> {block['end']:.1f}s - {scored['title']} - {r['reason']}")
        if keep:
            kept.append(scored)

    print(f"[Gespraech] {len(kept)}/{len(blocks)} Bloecke behalten (Mindest-Score {cfg.conversation_interest_threshold}).")
    return kept, rows


def shape_block_spans(
    block: dict,
    rms: np.ndarray,
    times: np.ndarray,
    trigger_times,
    cfg,
    video_duration: float,
) -> list[tuple[float, float]]:
    """
    Jump-Cuts innerhalb eines Gespraechsblocks: Zwischen zwei Transkript-Segmenten wird
    die Pause herausgeschnitten, wenn sie >= conversation_cut_gap_sec ist UND dort weder ein
    YOLO-Event noch ein lauter Moment (Lachen/Schreien ohne Text) liegt. Um jedes Sprech-Stueck
    bleibt conversation_pad_sec erhalten.
    """
    use_audio = not cfg.ignore_audio and rms is not None and len(rms) > 0
    loud_threshold = float(np.percentile(rms, cfg.conversation_loud_gap_percentile)) if use_audio else 0.0
    triggers = sorted(trigger_times)

    def gap_has_activity(a: float, b: float) -> bool:
        if any(a <= t <= b for t in triggers):
            return True
        return use_audio and _loud_ratio(rms, times, a, b, loud_threshold) >= cfg.conversation_loud_gap_ratio

    pieces: list[list] = []  # [start, end, speech_sec]
    # Wort-Zeitstempel sind genauer als Segmentgrenzen; ohne Woerter (alter Cache) wird das Segment genommen
    units = [(a, b) for seg in block["segments"] for a, b in (getattr(seg, "words", None) or [(seg.start, seg.end)])]
    for unit_start, unit_end in units:
        if pieces:
            gap = unit_start - pieces[-1][1]
            if gap < cfg.conversation_cut_gap_sec or gap_has_activity(pieces[-1][1], unit_start):
                pieces[-1][1] = max(pieces[-1][1], unit_end)
                pieces[-1][2] += unit_end - unit_start
                continue
        pieces.append([unit_start, unit_end, unit_end - unit_start])

    spans: list[tuple[float, float]] = []
    pad = cfg.conversation_pad_sec
    for start, end, speech in pieces:
        if speech < _MIN_SPAN_SPEECH_SEC and len(pieces) > 1:
            continue
        s, e = max(0.0, start - pad), min(video_duration, end + pad)
        if spans and s <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else:
            spans.append((s, e))
    return spans or [(max(0.0, block["start"] - pad), min(video_duration, block["end"] + pad))]
