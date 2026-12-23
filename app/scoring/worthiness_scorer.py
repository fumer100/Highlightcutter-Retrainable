"""
LLM-basiertes Wertigkeits-Scoring fuer Highlight-Kandidaten-Fenster.

Bewertet strukturierte Fenster-Beschreibungen (YOLO-Events, Audio-Kennzahlen,
Transkript-Ausschnitt, Spiel-Glossar) per LLM und liefert pro Fenster:
  - score:          Gesamt-Wertigkeit (0-100) -> entscheidet rein/raus
  - humor_score:    wie lustig/unterhaltsam (0-100, aus Transkript/Kontext)
  - interest_score: wie spielerisch relevant/spannend (0-100)
  - reason:         kurze Begruendung (Deutsch)

Design-Prinzip: Das LLM entscheidet NUR ueber Wertigkeit, NICHT ueber
Zeitgrenzen - die kommen weiterhin aus der deterministischen Cluster-Logik.

Laeuft standardmaessig komplett LOKAL ueber Ollama (http://localhost:11434),
kein API-Key, keine Internetverbindung, keine Daten verlassen den Rechner.
Cloud-APIs (z.B. OpenAI) sind optional ueber llm_provider="openai" weiterhin
nutzbar, aber nicht der Standard.

Fail-open: Wenn der lokale Ollama-Server nicht laeuft oder die Anfrage
fehlschlaegt, werden neutrale/hohe Scores zurueckgegeben (lieber ein Clip zu
viel als ein guter Moment verloren) und das im Log klar markiert.
"""

import json
import os
import urllib.request

_FALLBACK_SCORE = 100.0
_FALLBACK_REASON = "LLM-Scoring nicht verfuegbar (Ollama nicht erreichbar/Fehler) - Fenster sicherheitshalber behalten."
_DEFAULT_OLLAMA_URL = "http://localhost:11434/v1"

_SYSTEM_PROMPT = """Du bewertest Ausschnitte aus Gaming-Highlight-Videos fuer einen \
automatischen Video-Cutter. Du bekommst pro Fenster strukturierte Fakten \
(Spiel, erkannte Spiel-Events/Trigger, Lautstaerke-Kennzahlen, ein \
Transkript-Ausschnitt der gesprochenen Kommentare). Du bekommst NIE das \
Video oder Audio selbst.

Bewerte pro Fenster:
- score (0-100): Gesamt-Wertigkeit als Highlight. 0 = komplett irrelevant/langweilig, \
100 = eindeutig ein starkes Highlight.
- humor_score (0-100): wie lustig/unterhaltsam (aus dem Transkript, z.B. Lachen, \
witzige Kommentare, Ueberraschung). 0 falls kein Transkript vorhanden.
- interest_score (0-100): wie spielerisch relevant/spannend (basierend auf den \
Spiel-Events, nicht auf Humor).
- reason: EIN kurzer deutscher Satz als Begruendung.

Antworte NUR mit JSON in exakt diesem Format, ohne zusaetzlichen Text:
{"results": [{"index": 0, "score": 0-100, "humor_score": 0-100, "interest_score": 0-100, "reason": "..."}]}

Die Liste "results" muss GENAU so viele Eintraege haben wie Fenster im Input, \
in der gleichen Reihenfolge (index = Position im Input, beginnend bei 0)."""


def _chunked(items: list, size: int):
    for i in range(0, len(items), size):
        yield i, items[i:i + size]


# Ollama nutzt je nach VRAM nur 4096 Token Kontext (16 GB -> 4096). Passen Prompt UND Antwort nicht hinein,
# verwirft Ollama mitten in der Antwort die Haelfte des Kontexts (inkl. der Anweisung) - das Modell
# liefert dann kein brauchbares "results". Deshalb wird ein Batch auch nach Textmenge begrenzt
# (~6000 Zeichen Nutzdaten + Prompt ~ 2300 Token, dazu ~120 Token Antwort je Eintrag).
_MAX_BATCH_CHARS = 6000


def _chunk_by_budget(items: list, max_items: int, max_chars: int = _MAX_BATCH_CHARS):
    """Wie _chunked, schliesst aber zusaetzlich einen Batch ab, wenn die Nutzdaten max_chars ueberschreiten
    (mindestens 1 Eintrag pro Batch). Liefert (Offset, Batch)."""
    start, size, chars = 0, 0, 0
    for i, item in enumerate(items):
        item_chars = len(json.dumps(item, ensure_ascii=False))
        if size and (size >= max_items or chars + item_chars > max_chars):
            yield start, items[start:i]
            start, size, chars = i, 0, 0
        size += 1
        chars += item_chars
    if size:
        yield start, items[start:]


def _fallback_results(count: int, score: float = _FALLBACK_SCORE) -> list[dict]:
    reason = _FALLBACK_REASON if score >= 50 else "LLM-Scoring nicht verfuegbar (Ollama nicht erreichbar/Fehler) - Eintrag verworfen."
    return [
        {"score": score, "humor_score": 0.0, "interest_score": 0.0, "reason": reason, "fallback": True}
        for _ in range(count)
    ]


def _normalize_base_url(base_url: str) -> str:
    """Ollamas OpenAI-kompatible Schnittstelle liegt unter /v1; ohne den Suffix liefert der Server 404."""
    base_url = (base_url or _DEFAULT_OLLAMA_URL).strip().rstrip("/")
    return base_url if base_url.endswith("/v1") else base_url + "/v1"


def _ollama_reachable(base_url: str) -> bool:
    host_url = base_url.rsplit("/v1", 1)[0]
    try:
        urllib.request.urlopen(host_url, timeout=2)
        return True
    except Exception:
        return False


def _extract_json(text: str) -> dict:
    """Robust gegen lokale Modelle, die trotz JSON-Modus z.B. Markdown-Codefences
    drumherum bauen (```json ... ```)."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)


def _call_llm(client, model: str, payloads: list[dict], system_prompt: str = _SYSTEM_PROMPT,
              fallback_score: float = _FALLBACK_SCORE) -> list[dict]:
    user_content = json.dumps({"windows": payloads}, ensure_ascii=False)

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )

    data = _extract_json(response.choices[0].message.content)
    raw_results = data.get("results", [])

    def _parse_entry(entry: dict) -> dict:
        return {
            "score": float(entry.get("score", fallback_score)),
            "humor_score": float(entry.get("humor_score", 0.0)),
            "interest_score": float(entry.get("interest_score", 0.0)),
            "reason": str(entry.get("reason", "")).strip() or "(keine Begruendung)",
            "title": str(entry.get("title", "")).strip(),
        }

    # Lokale Modelle (z.B. llama3.1:8b) halten das "index"-Feld bei groesseren
    # Batches nicht immer zuverlaessig ein (fehlt, doppelt, falsch gezaehlt).
    # Deshalb: erst per Index zuordnen, alles andere danach der Reihe nach
    # (Antwort-Reihenfolge) auf die verbleibenden Luecken verteilen, statt
    # bei jedem kaputten Index sofort in den Fallback zu fallen.
    by_index: dict[int, dict] = {}
    unindexed: list[dict] = []

    for entry in raw_results:
        if not isinstance(entry, dict):
            continue
        try:
            parsed = _parse_entry(entry)
        except (TypeError, ValueError):
            continue

        idx = entry.get("index")
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            idx = None

        if idx is not None and 0 <= idx < len(payloads) and idx not in by_index:
            by_index[idx] = parsed
        else:
            unindexed.append(parsed)

    unindexed_iter = iter(unindexed)
    results = []
    for i in range(len(payloads)):
        if i in by_index:
            results.append(by_index[i])
            continue
        fallback_entry = next(unindexed_iter, None)
        if fallback_entry is not None:
            results.append(fallback_entry)
        else:
            results.append({
                "score": fallback_score,
                "humor_score": 0.0,
                "interest_score": 0.0,
                "reason": "LLM-Antwort fuer dieses Fenster fehlte/ungueltig - Fallback.",
                "missing": True,
            })
    return results


def score_windows(
    payloads: list[dict],
    llm_model: str,
    batch_size: int = 10,
    provider: str = "ollama",
    ollama_base_url: str = _DEFAULT_OLLAMA_URL,
    system_prompt: str = _SYSTEM_PROMPT,
    fallback_score: float = _FALLBACK_SCORE,
    progress_callback=None,
) -> list[dict]:
    """
    payloads: Liste strukturierter Fenster-Beschreibungen (siehe
    highlight_cutter_pointbased._build_scoring_payload).

    provider: "ollama" (Standard, komplett lokal, kein API-Key noetig) oder
    "openai" (Cloud, benoetigt OPENAI_API_KEY als Umgebungsvariable).

    system_prompt/fallback_score: erlauben anderen Bewertern (z.B. Gespraechs-
    modus) dasselbe Transport-/JSON-Muster zu nutzen. fallback_score ist der
    Score, wenn das LLM nicht verfuegbar ist (100 = behalten/Fail-Open,
    0 = verwerfen).

    Rueckgabe: Liste GLEICHER Laenge/Reihenfolge mit
    {"score", "humor_score", "interest_score", "reason"}.
    """
    if not payloads:
        return []

    try:
        from openai import OpenAI
    except ImportError:
        print("[Scoring] Paket 'openai' nicht installiert - LLM-Scoring uebersprungen.")
        return _fallback_results(len(payloads), fallback_score)

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("[Scoring] Kein OPENAI_API_KEY gesetzt - LLM-Scoring uebersprungen (Fallback-Score "
                  f"{fallback_score:.0f}).")
            return _fallback_results(len(payloads), fallback_score)
        client = OpenAI(api_key=api_key)
    else:
        ollama_base_url = _normalize_base_url(ollama_base_url)
        if not _ollama_reachable(ollama_base_url):
            print(f"[Scoring] Ollama-Server unter {ollama_base_url} nicht erreichbar "
                  f"(ist 'ollama serve' / die Ollama-App gestartet?) - Fallback-Score {fallback_score:.0f}.")
            return _fallback_results(len(payloads), fallback_score)
        # Ollamas OpenAI-kompatible Schnittstelle ignoriert den API-Key inhaltlich,
        # verlangt aber einen nicht-leeren String.
        client = OpenAI(base_url=ollama_base_url, api_key="ollama-local")

    results: list[dict] = [None] * len(payloads)

    for offset, chunk in _chunk_by_budget(payloads, max(1, batch_size)):
        try:
            chunk_results = _call_llm(client, llm_model, chunk, system_prompt, fallback_score)
        except Exception as e:
            print(f"[Scoring] LLM-Aufruf fehlgeschlagen ({e}) - Fallback fuer dieses Batch.")
            chunk_results = _fallback_results(len(chunk), fallback_score)

        # Fehlende/ungueltige Einzelergebnisse einmal einzeln nachfragen (kleiner Prompt, passt sicher in den Kontext)
        for i, r in enumerate(chunk_results):
            if len(chunk) > 1 and r.get("missing"):
                try:
                    retry = _call_llm(client, llm_model, [chunk[i]], system_prompt, fallback_score)[0]
                    if not retry.get("missing"):
                        print(f"[Scoring] Eintrag {offset + i + 1} im zweiten Versuch (einzeln) bewertet.")
                        chunk_results[i] = retry
                except Exception as e:
                    print(f"[Scoring] Einzel-Nachfrage fuer Eintrag {offset + i + 1} fehlgeschlagen ({e}).")

        for i, r in enumerate(chunk_results):
            # "fallback" = kein echtes LLM-Ergebnis (nicht cachen!)
            if r.pop("missing", False):
                r["fallback"] = True
            results[offset + i] = r

        if progress_callback is not None:
            progress_callback(offset + len(chunk), len(payloads))

    return results
