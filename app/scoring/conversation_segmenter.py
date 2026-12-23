"""
Gespraechsmodus: interessante Gespraechs-Abschnitte aus dem Transkript finden
und per Jump-Cut auf die gesprochenen Stellen straffen.

Ablauf (alle Schnittpunkte kommen deterministisch aus den Whisper-Zeitstempeln,
das LLM gibt jedem Block Titel, Scores und einen Vorschlag - ueber Rein/Raus entscheidet
der Nutzer in einem Auswahl-Dialog, ohne Dialog gilt der Vorschlag):

  1. build_conversation_blocks:   Transkript -> Themenbloecke (lange Sprechpause
                                  = neuer Block, zu lange Bloecke werden an der
                                  groessten internen Pause geteilt)
  2. score_conversation_blocks:   LLM benennt und bewertet jeden Block (Humor, Streit/Drama,
                                  Fakt/Geschichte, Emotion) und schlaegt vor
  3. build_review_items /
     apply_selection:             Themen + Saetze zur Auswahl; uebernommen werden die
                                  gewaehlten Saetze
  4. shape_selected_spans:        Innerhalb der gewaehlten Saetze werden Sprechpausen
                                  herausgeschnitten (Jump-Cut), ausser dort passiert etwas
                                  (YOLO-Event / lauter Moment).
"""

import bisect
import hashlib
import json
import time
from pathlib import Path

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
        if "sentences_total" in row and row["kept"]:
            tag += f" {row['sentences_selected']}/{row['sentences_total']} Saetze"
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


# ----------------------------------------------------------------------
# Caches: LLM-Bewertung und gespeicherte Auswahl pro Video
# ----------------------------------------------------------------------

_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "cache" / "conversation"
_CACHE_FORMAT = "v1"


def _sha1(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()


def blocks_fingerprint(blocks: list[dict]) -> str:
    """Identifiziert die Themenbloecke (Zeitgrenzen, Satzanzahl, Text). Aendert sich das Transkript oder
    die Blockbildung, passen gespeicherte Bewertungen/Auswahlen nicht mehr und werden nicht verwendet."""
    return _sha1(*[
        f"{round(b['start'], 2)}-{round(b['end'], 2)}-{len(b['segments'])}-"
        + _sha1(*[s.text for s in b["segments"]])
        for b in blocks
    ])


def _video_identity(video_path: str) -> str | None:
    try:
        video_file = Path(video_path).resolve()
        stat = video_file.stat()
    except OSError:
        return None
    return f"{video_file}|{stat.st_size}|{stat.st_mtime}"


def _score_cache_file(video_path: str, cfg, game_name, game_context, blocks: list[dict]) -> Path | None:
    identity = _video_identity(video_path)
    if identity is None:
        return None
    key = _sha1(identity, blocks_fingerprint(blocks), cfg.llm_provider, cfg.llm_model, game_name or "",
                json.dumps(game_context or {}, sort_keys=True, ensure_ascii=False), str(bool(cfg.ignore_audio)),
                _sha1(_CONVERSATION_PROMPT), _CACHE_FORMAT)
    return _CACHE_DIR / "scores" / f"{key}.json"


def _load_score_cache(cache_file: Path | None, expected: int) -> list[dict] | None:
    if cache_file is None or not cache_file.is_file():
        return None
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if len(data) != expected:
            return None
        return [{"score": float(d["score"]), "humor_score": float(d["humor_score"]),
                 "interest_score": float(d["interest_score"]), "reason": str(d["reason"]),
                 "title": str(d.get("title", ""))} for d in data]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_score_cache(cache_file: Path, results: list[dict]) -> None:
    keys = ("score", "humor_score", "interest_score", "reason", "title")
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps([{k: r.get(k, "") for k in keys} for r in results], ensure_ascii=False),
                              encoding="utf-8")
    except OSError as e:
        print(f"[Gespraech] LLM-Cache konnte nicht gespeichert werden: {e}")


def _selection_cache_file(video_path: str, blocks: list[dict]) -> Path | None:
    identity = _video_identity(video_path)
    if identity is None:
        return None
    return _CACHE_DIR / "selections" / f"{_sha1(identity, blocks_fingerprint(blocks), _CACHE_FORMAT)}.json"


def load_saved_selection(video_path: str, blocks: list[dict]) -> dict | None:
    """Zuletzt bestaetigte Auswahl fuer genau diese Themenbloecke dieses Videos:
    {"saved_at": "TT.MM.JJJJ HH:MM", "selection": {Themen-Index: [Satz-Indizes]}} oder None."""
    cache_file = _selection_cache_file(video_path, blocks)
    if cache_file is None or not cache_file.is_file():
        return None
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        selection = {int(k): [int(i) for i in v] for k, v in data["selection"].items()}
        if any(k < 0 or k >= len(blocks) for k in selection):
            return None
        return {"saved_at": str(data.get("saved_at", "")), "selection": selection}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def save_selection(video_path: str, blocks: list[dict], selection: dict) -> None:
    cache_file = _selection_cache_file(video_path, blocks)
    if cache_file is None:
        return
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({
            "saved_at": time.strftime("%d.%m.%Y %H:%M"),
            "selection": {str(k): list(v) for k, v in selection.items()},
        }), encoding="utf-8")
    except OSError as e:
        print(f"[Gespraech] Auswahl konnte nicht gespeichert werden: {e}")


def score_conversation_blocks(blocks: list[dict], rms, times, cfg, game_name=None, game_context=None,
                              video_path: str | None = None, progress_callback=None):
    """Bewertet Bloecke per LLM (Titel, Scores, Begruendung). Gibt (ALLE bewerteten Bloecke, Log-Zeilen)
    zurueck. Ab conversation_interest_threshold gilt ein Block als "suggested" (Vorschlag); ob er
    wirklich rein kommt, entscheidet entweder der Nutzer (Auswahl-Dialog) oder - ohne Dialog -
    automatisch dieser Vorschlag.

    video_path: aktiviert den Cache der LLM-Antworten (pro Video, Bloecke, Modell, Spiel-Kontext). So kostet ein
    erneuter Lauf mit z.B. anderen Puffern keine LLM-Zeit; die Vorschlags-Schwelle wird immer frisch angewendet.

    Faellt das LLM aus, ist kein Block ein Vorschlag (Fail-Closed): bei langen Aufnahmen wuerde
    "alles Gesprochene behalten" das Highlight-Video fluten.
    """
    if not blocks:
        return [], []

    loud_threshold = float(np.percentile(rms, 75.0)) if rms is not None and len(rms) else 0.0
    payloads = [_build_block_payload(b, rms, times, loud_threshold, cfg, game_name, game_context) for b in blocks]

    cache_file = _score_cache_file(video_path, cfg, game_name, game_context, blocks) if video_path else None
    results = _load_score_cache(cache_file, len(blocks)) if cache_file else None
    if results is not None:
        print(f"\n[Gespraech] LLM-Bewertung aus Cache geladen ({len(results)} Bloecke, kein LLM-Aufruf noetig).")
    else:
        print(f"\n[Gespraech] Bewerte {len(payloads)} Gespraechs-Bloecke per LLM ({cfg.llm_provider}/{cfg.llm_model}) ...")

        def report(done: int, total: int) -> None:
            print(f"[Gespraech] LLM-Bewertung {done}/{total} Bloecke")
            if progress_callback is not None:
                progress_callback("Gespräche bewerten", done / total * 100)

        if progress_callback is not None:
            progress_callback("Gespräche bewerten", 0.0)
        results = score_windows(
            payloads,
            llm_model=cfg.llm_model,
            batch_size=cfg.llm_batch_size,
            provider=cfg.llm_provider,
            ollama_base_url=cfg.ollama_base_url,
            system_prompt=_CONVERSATION_PROMPT,
            fallback_score=0.0,
            progress_callback=report,
        )
        if cache_file and not any(r.get("fallback") for r in results):
            _save_score_cache(cache_file, results)

    scored_blocks = []
    rows = []
    for block, r in zip(blocks, results):
        scored = dict(block)
        scored["score"] = r["score"]
        scored["humor_score"] = r["humor_score"]
        scored["interest_score"] = r["interest_score"]
        scored["reason"] = r["reason"]
        scored["title"] = r.get("title") or "(ohne Titel)"
        scored["suggested"] = r["score"] >= cfg.conversation_interest_threshold
        rows.append({
            "start": block["start"], "end": block["end"], "title": scored["title"],
            "score": r["score"], "humor_score": r["humor_score"], "interest_score": r["interest_score"],
            "reason": r["reason"], "kept": scored["suggested"],
        })
        print(f"  [Gespraech] {'VORSCHLAG' if scored['suggested'] else 'kein Vorschlag'} score={r['score']:.0f} "
              f"(humor={r['humor_score']:.0f}, interesse={r['interest_score']:.0f}) "
              f"{block['start']:.1f}s -> {block['end']:.1f}s - {scored['title']} - {r['reason']}")
        scored_blocks.append(scored)

    suggested = sum(1 for b in scored_blocks if b["suggested"])
    print(f"[Gespraech] {suggested}/{len(blocks)} Bloecke als Vorschlag (Score >= {cfg.conversation_interest_threshold}).")
    return scored_blocks, rows


def group_events(detections: dict, gap_sec: float) -> list[tuple[float, str]]:
    """Fasst YOLO-Einzeltreffer zu Ereignissen zusammen: Treffer derselben Klasse mit <= gap_sec Abstand
    zaehlen als EIN Ereignis (Zeitpunkt = erster Treffer). detections: {Zeit: {Klassennamen}}."""
    per_class: dict[str, list[float]] = {}
    for t, names in detections.items():
        for name in names:
            per_class.setdefault(name, []).append(t)

    events: list[tuple[float, str]] = []
    for name, times in per_class.items():
        last = None
        for t in sorted(times):
            if last is None or t - last > gap_sec:
                events.append((t, name))
            last = t
    return sorted(events)


def build_review_items(blocks: list[dict], video_name: str, events: list | None = None,
                       action_windows: list | None = None, saved: dict | None = None,
                       threshold: float | None = None) -> dict:
    """Auswahl-Daten fuer die Oberflaeche (JSON-tauglich): Themen mit ihren Saetzen.
    Ein "Satz" ist ein Whisper-Segment; seine id ist der Index im Block.

    events: Ergebnis von group_events (YOLO-Ereignisse). Pro Satz werden die Ereignisse im Zeitbereich
    mitgegeben; "covered" = liegt in einem Gameplay-Fenster (action_windows), faellt also auch dann nicht
    weg, wenn der Satz abgewaehlt wird.
    saved: Ergebnis von load_saved_selection (zuletzt bestaetigte Auswahl) - wird im Dialog vorausgewaehlt.
    threshold: Vorschlags-Schwelle (fuer "Themen unter der Schwelle ausblenden")."""
    events = events or []
    event_times = [t for t, _ in events]
    windows = [(w["start"], w["end"]) for w in (action_windows or [])]

    def events_in(start: float, end: float) -> list[dict]:
        lo = bisect.bisect_left(event_times, start)
        hi = bisect.bisect_right(event_times, end)
        return [
            {"t": round(t, 2), "c": name, "covered": any(a <= t <= b for a, b in windows)}
            for t, name in events[lo:hi]
        ]

    topics = []
    for t_idx, block in enumerate(blocks):
        sentences = []
        for s_idx, seg in enumerate(block["segments"]):
            sentences.append({"id": s_idx, "start": round(seg.start, 2), "end": round(seg.end, 2),
                              "text": seg.text, "events": events_in(seg.start, seg.end)})
        topics.append({
            "id": t_idx,
            "title": block["title"],
            "start": round(block["start"], 2),
            "end": round(block["end"], 2),
            "score": round(block["score"]),
            "humor": round(block["humor_score"]),
            "interest": round(block["interest_score"]),
            "reason": block["reason"],
            "suggested": block["suggested"],
            "sentences": sentences,
        })
    return {
        "video": video_name,
        "has_events": bool(events),
        "threshold": threshold,
        "saved": {"saved_at": saved["saved_at"],
                  "selection": {str(k): v for k, v in saved["selection"].items()}} if saved else None,
        "topics": topics,
    }


def apply_selection(blocks: list[dict], selection: dict | None, rows: list[dict]) -> list[dict]:
    """Legt je Block die gewaehlten Saetze fest ("selected" = sortierte Segment-Indizes) und gibt nur
    Bloecke mit mindestens einem gewaehlten Satz zurueck. selection: {Block-Index: [Satz-Indizes]};
    None = kein Dialog, dann gilt der LLM-Vorschlag (alle Saetze der vorgeschlagenen Bloecke).
    Aktualisiert die Log-Zeilen (kept + Satzanzahl) passend zur Auswahl."""
    result = []
    for t_idx, (block, row) in enumerate(zip(blocks, rows)):
        total = len(block["segments"])
        if selection is None:
            chosen = list(range(total)) if block["suggested"] else []
        else:
            chosen = sorted({i for i in selection.get(t_idx, []) if 0 <= i < total})
        row["kept"] = bool(chosen)
        row["sentences_total"] = total
        row["sentences_selected"] = len(chosen)
        if chosen:
            result.append({**block, "selected": chosen})

    chosen_sentences = sum(len(b["selected"]) for b in result)
    print(f"[Gespraech] Auswahl: {len(result)}/{len(blocks)} Themen, {chosen_sentences} Saetze uebernommen.")
    return result


def shape_selected_spans(block: dict, rms, times, trigger_times, cfg, video_duration: float) -> list[tuple[float, float]]:
    """Jump-Cuts nur ueber die gewaehlten Saetze. Zusammenhaengende Folgen gewaehlter Saetze werden
    einzeln geformt: abgewaehlte Saetze dazwischen bleiben draussen, auch wenn in ihrer Luecke
    ein YOLO-Event liegt (das wuerde sonst die Pause "kleben" und den Satz mit hineinziehen)."""
    chosen = block["selected"]
    runs: list[list[int]] = []
    for idx in chosen:
        if runs and idx == runs[-1][-1] + 1:
            runs[-1].append(idx)
        else:
            runs.append([idx])

    spans: list[tuple[float, float]] = []
    for run in runs:
        segs = [block["segments"][i] for i in run]
        sub = {"start": segs[0].start, "end": segs[-1].end, "segments": segs}
        for s, e in shape_block_spans(sub, rms, times, trigger_times, cfg, video_duration):
            if spans and s <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], e))
            else:
                spans.append((s, e))
    return spans


def estimate_selection(blocks: list[dict], selection: dict, rms, times, trigger_times, cfg,
                       video_duration: float) -> dict:
    """Laenge der Gespraechs-Clips NACH den Jump-Cuts fuer eine (evtl. noch unfertige) Auswahl -
    dieselbe Berechnung wie im Export, aber ohne Ausgabe. Fuer die Live-Anzeige im Auswahl-Dialog."""
    seconds, clips = 0.0, 0
    for t_idx, block in enumerate(blocks):
        total = len(block["segments"])
        chosen = sorted({i for i in selection.get(t_idx, []) if 0 <= i < total})
        if not chosen:
            continue
        spans = shape_selected_spans({**block, "selected": chosen}, rms, times, trigger_times, cfg, video_duration)
        seconds += sum(e - s for s, e in spans)
        clips += len(spans)
    return {"seconds": round(seconds, 1), "clips": clips}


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
