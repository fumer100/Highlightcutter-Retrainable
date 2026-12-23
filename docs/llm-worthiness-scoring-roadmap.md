# Roadmap: LLM-Wertigkeitsscore & Gesprächsinhaltsanalyse (Conversation Mode)

Ziel (Teil A, **bereits umgesetzt**): Die aktuelle Audio-Lautstärke-basierte
Entscheidung ("ist dieser Moment laut genug / groß genug, um ins Highlight zu
kommen?") durch eine LLM-gestützte Bewertung ergänzen, die YOLO-Events
(Hitmarker, Kills, spielspezifische Trigger), Cluster-Eigenschaften, Audio und
optional ein Transkript als **Kontext** nutzt, um einen **Wertigkeitsscore**
(0–100) pro Kandidaten-Clip zu vergeben. Ein konfigurierbarer
**Mindest-Wertigkeitsscore** entscheidet, ob der Clip ins finale Video
übernommen wird.

> **Status:** Teil A (`scoring_mode = "legacy" | "llm"`, lokales LLM via
> Ollama, Speech-to-Text via faster-whisper) ist implementiert, siehe
> `app/scoring/worthiness_scorer.py`, `app/scoring/transcriber.py` und
> `highlight_cutter_pointbased.py` (Phase E). Teil B (siehe unten,
> **"Gesprächsmodus"**) ist eine Erweiterung davon und noch nicht
> implementiert - sie entstand aus der berechtigten Kritik, dass Teil A die
> Clip-**Zeitgrenzen** weiterhin nur aus Lautstärke/YOLO ableitet und ein
> durchgehend gutes, aber leises Gespräch dadurch zerschnitten oder verpasst
> werden kann.

Dieses Dokument ist die Entscheidungs- und Umsetzungsgrundlage, nicht der Code
selbst. Es zeigt: was heute schon da ist, wo der neue Schritt technisch andockt,
welche Entscheidungen du treffen musst, und einen Phasenplan bis zur
produktiven Nutzung.

---

## 1. Ist-Zustand (was heute die Entscheidung trifft)

Datei: `app/cutter/highlight_cutter_pointbased.py`

Der aktuelle Ablauf ist bereits mehrstufig:

```
Phase A  Punkte sammeln       -> Audio-Peaks (RMS-Percentile) + YOLO-Events
Phase B  Clustering            -> zeitlich nahe Punkte -> Cluster
Phase C  Fenster pro Cluster   -> Pre-/Post-Buffer, u.a. lautstärke-abhängig
Phase D  Merge                 -> überlappende Fenster verschmelzen
Stufe 2  Interne Lücken raus   -> stille Abschnitte im Clip rausschneiden
Stufe 3  Mikro-Trimming        -> Schnittkanten auf leise Stelle snappen
```

Die **Lautstärke** wirkt aktuell an drei Stellen:
1. `loud_threshold_percentile` / `loud_growth_per_sec` / `loud_growth_max_sec`
   → verlängert das Post-Buffer-Fenster, wenn im Cluster-Fenster viel "laut"
   ist (Phase C).
2. `min_cluster_confidence_enabled` / `discard_isolated_audio_points` →
   isolierte **reine Audio**-Einzelpunkte werden als Rauschen verworfen
   (Noise-Filter, Phase C).
3. `internal_silence_threshold_percentile` / `micro_trim_silence_percentile`
   → Lücken-Entfernung und Mikro-Trimming (Stufe 2/3, **bleiben unverändert**,
   das ist reines Audio-Schnitt-Feintuning, keine "ist das relevant"-Frage).

**Wichtig für die Migration:** Nur Punkt 1 und 2 sind eigentlich
"Relevanz-Entscheidungen" (lohnt sich der Moment?). Punkt 3 ist reines
Audio-Schnitthandwerk und sollte **erhalten bleiben**, unabhängig vom neuen
Scoring. Das ist die erste wichtige Trennung, die du im Kopf behalten musst:

> **Scoring entscheidet WAS reinkommt. Stufe 2/3 entscheiden WIE sauber
> geschnitten wird.** Beides bleibt getrennt.

---

## 2. Zielbild

Nach Phase D (fertig gemergte Fenster = Kandidaten-Clips) kommt ein neuer
Schritt:

```
Phase D  Merge
   |
   v
Phase E  Wertigkeits-Scoring (NEU)
   - pro finalem Fenster: strukturierte Beschreibung bauen
     (YOLO-Events im Fenster, Cluster-Größe/-Dichte, Audio-Kennzahlen,
      Spiel-Kontext/Glossar)
   - LLM (oder lokal trainierter Scorer) bewertet: Score 0-100 + Begründung
   - Fenster mit Score < min_worthiness_score werden verworfen
   |
   v
Stufe 2  Interne Lücken raus   (unverändert)
Stufe 3  Mikro-Trimming         (unverändert)
```

Die **Zeitgrenzen** (Start/Ende) der Fenster kommen weiterhin aus der
bestehenden deterministischen Logik (Audio+YOLO-Punkte, Cluster, Buffer).
Das LLM entscheidet **nur** über "rein oder raus" (und optional später über
einen Bonus/Malus auf die Post-Buffer-Länge, siehe Abschnitt 7).

### Warum nicht das LLM auch die Zeitgrenzen bestimmen lassen?

Bewusst **nicht empfohlen** für v1:
- LLMs sind schlecht darin, aus einer Text-Beschreibung präzise
  Sekunden-Zeitstempel zu "erfinden", ohne die Rohdaten (Audio-Kurve,
  Frame-für-Frame-Bild) wirklich zu sehen.
- Ein Fehler hier bedeutet abgeschnittene/falsch getrimmte Clips - viel
  riskanter als ein falsch bewerteter, aber korrekt geschnittener Clip.
- Die bestehende Timing-Logik ist bereits fein einstellbar (Buffer,
  Merge-Gap, Mikro-Trim) und funktioniert nachweislich gut.

→ **Trennung von Concern**: Timing = deterministischer Algorithmus (bleibt),
Relevanz/Wertigkeit = LLM (neu).

---

## 3. Kernentscheidungen, die DU treffen musst

### 3.1 Wo läuft das LLM?

| Option | Vorteile | Nachteile |
|---|---|---|
| **Cloud-API** (OpenAI, Anthropic, Gemini, ...) | Beste Qualität, kein lokales Setup, einfache Integration | Kosten pro Aufruf, Internet nötig, Daten verlassen den PC |
| **Lokales LLM** (Ollama, LM Studio, z.B. Llama 3.1 8B / Qwen2.5) | Kostenlos pro Aufruf, offline, volle Datenkontrolle | Braucht VRAM (läuft neben YOLO/Training!), Qualität schwankt, muss selbst gehostet werden |
| **Hybrid**: Cloud-LLM nur zum Bootstrap/Labeln, danach lokal trainierter Scorer für den Produktivbetrieb | Günstig & schnell im Dauerbetrieb, kein API-Zwang zur Laufzeit | Mehr Aufwand: eigenes Trainings-/Feature-Pipeline nötig (siehe 3.5) |

**Empfehlung:** Mit Cloud-API starten (schnell validierbar, kein VRAM-Konflikt
mit YOLO/Training auf deiner GPU), und **Hybrid als Zielbild** für den
Dauerbetrieb vormerken (siehe Abschnitt 7).

> ✅ **Entschieden & umgesetzt:** Standard ist inzwischen komplett **lokal
> über Ollama** (`llm_provider = "ollama"`, kein API-Key, keine Daten
> verlassen den Rechner), Cloud (`"openai"`) bleibt optional. Fail-open:
> wenn Ollama nicht erreichbar ist, werden Fenster sicherheitshalber
> behalten statt verworfen (siehe `worthiness_scorer.py`).

**Zu entscheiden:** Welcher Anbieter/Modell? Budget pro Monat? Ist Cloud
grundsätzlich ok (Datenschutz: es werden nur Metadaten/Zahlen geschickt, keine
Videos/Bilder - siehe 3.3)?

### 3.2 Was genau bekommt das LLM als Input?

Empfehlung: **rein textuell/strukturiert**, kein Bild/Video/Audio an das LLM
schicken (schnell, günstig, deterministisch genug). Beispiel-Payload pro
Kandidaten-Fenster:

```json
{
  "game": "THE FINALS",
  "window_duration_sec": 12.4,
  "cluster_size": 4,
  "cluster_density_sec": 0.6,
  "events": [
    {"type": "hitmarker", "t": 2.1},
    {"type": "hitmarker", "t": 2.4},
    {"type": "event", "t": 3.0},
    {"type": "hitmarker", "t": 9.8}
  ],
  "audio": {
    "loud_ratio_in_window": 0.42,
    "peak_count": 6
  },
  "context_before": "3.2s Stille davor, kein Trigger in den letzten 8s",
  "context_after": "Naechster Cluster erst in 14s"
}
```

**Zu entscheiden:**
- Reicht das (Events + Audio-Kennzahlen + Spielname), oder soll später auch
  Kontext wie Sprachchat/Kommentar-Transkript (Whisper Speech-to-Text) oder
  OCR vom Scoreboard mit rein? → **nicht für v1**, aber als Erweiterungspunkt
  im Schema vormerken (siehe Abschnitt 8).
- Wie viel "Nachbarschafts-Kontext" (vorherige/nächste Cluster) soll das LLM
  sehen, um z.B. "das war Teil einer laengeren Serie" zu erkennen?

### 3.3 Datenschutz / Sicherheit

- Es werden **keine Bilder, kein Ton, keine Dateipfade/Dateinamen** an ein
  Cloud-LLM geschickt - nur abstrakte Zahlen/Klassennamen. Vor dem Versand
  Dateinamen/Pfade explizit rausfiltern (auch aus Log-Ausgaben, die versehentlich
  mitgeschickt werden könnten).
- API-Keys **nur** über Umgebungsvariable oder lokale, von Git ausgeschlossene
  Config-Datei - niemals im Code oder in `games.json` einchecken.
- Rate-Limits/Kosten-Obergrenze einbauen (z.B. max. X Aufrufe/Video), damit ein
  Bug nicht versehentlich ein großes API-Kontingent verbrennt.

### 3.4 Score-Skala & Schwellenwert

**Zu entscheiden:**
- Skala: `0-100` (empfohlen, intuitiv für einen Slider in den Einstellungen)
  vs. `0.0-1.0` vs. Kategorien ("niedrig/mittel/hoch").
- Schwelle **absolut** (z.B. "alles unter 55 raus", einfach, vorhersehbar)
  vs. **relativ/percentile** (z.B. "die besten 60% aller Cluster in diesem
  Video", passt sich an die "Energie" des jeweiligen Videos an, aber weniger
  vorhersehbar). **Empfehlung: absolut für v1**, percentile als spätere
  Option (`scoring_mode: "absolute" | "percentile"`).
- Soll der Score zusätzlich (wie frueher die Lautstaerke) die
  Post-Buffer-Laenge beeinflussen ("Bonus-Sekunden bei sehr hohem Score"),
  oder **nur** ein reiner Ja/Nein-Filter sein? **Empfehlung:** in v1 nur
  Filter (einfacher, robuster), Bonus-Buffer erst in v2 wenn das Scoring sich
  bewaehrt hat.

### 3.5 Bootstrap vs. Dauerbetrieb (wichtig für "produktiv einsetzbar")

Das Projekt hat bereits eine Active-Learning-Infrastruktur für YOLO
(`DatasetManager`, `AutoAnnotator`, `ReviewWindow`/Web-Review-Tool, `Trainer`).
Dasselbe Muster funktioniert für das Scoring:

1. **Bootstrap-Phase**: Cloud-LLM bewertet jedes Fenster live waehrend der
   Verarbeitung, Ergebnis (Score + Begründung) wird zusammen mit dem Clip in
   der Review-Oberflaeche angezeigt. Du bestaetigst/korrigierst den Score
   manuell (wie heute Accept/Reject bei YOLO-Labels).
2. **Trainings-Datensatz** entsteht daraus: Feature-Vektor (Events, Cluster-Infos,
   Audio-Kennzahlen, Spiel) -> von dir bestaetigter/korrigierter Score.
3. **Lokaler Scorer** (z.B. Gradient Boosting / kleines MLP auf den
   strukturierten Features, **kein** Sprachmodell noetig) wird periodisch
   nachtrainiert - genau wie `Trainer.train()` heute das YOLO-Modell
   nachtrainiert.
4. **Produktivbetrieb**: lokaler Scorer läuft ohne API-Kosten/Latenz/Internet.
   Cloud-LLM bleibt im Hintergrund verfuegbar für neue Spiele/Edge-Cases
   (Cold-Start fuer ein neues Spiel, wo noch keine Trainingsdaten existieren).

**Zu entscheiden:** Willst du gleich in Schritt 4 investieren, oder erstmal
dauerhaft mit Cloud-LLM im Hot-Path leben (einfacher, aber laufende Kosten +
Internetabhaengigkeit pro Videoverarbeitung)? Für "professionell und
produktiv einsetzbar" ist **Schritt 4 langfristig klar zu empfehlen**, aber
Schritt 1-3 liefern schon einen nutzbaren Zwischenstand.

### 3.6 Pro-Spiel-Kontext (Glossar)

Jedes Spiel hat unterschiedliche YOLO-Klassen (`config/games.json` ->
`classes`). Das LLM braucht pro Spiel eine kurze Erklaerung, was diese
Klassen bedeuten und wie wichtig sie sind (z.B. "hitmarker" bei The Finals ist
haeufig aber schwach, "event" ist selten aber stark; bei Battlefield 6 ist
"Kill/Assist" das einzige Signal).

**Zu entscheiden:** Erweiterung von `games.json` um ein Feld wie:
```json
"llm_context": {
  "event": "Seltenes, starkes Signal - meist ein besonderer Kill oder Teamwipe.",
  "hitmarker": "Haeufiges, schwaches Signal - normaler Treffer im Kampf."
}
```
Diese Texte musst DU pro Spiel formulieren (Fachwissen ueber das Spiel noetig)
- das kann kein Modell fuer dich erraten.

### 3.7 Fehlerverhalten / Fallback

**Zu entscheiden, aber Empfehlung ist klar:** Wenn die LLM-Anfrage fehlschlaegt
(Timeout, Rate-Limit, ungueltiges JSON), **nicht** den ganzen Lauf abbrechen,
sondern:
- Fenster mit einem neutralen Default-Score behandeln (z.B. "alte Heuristik
  als Fallback fuer dieses eine Fenster"), UND
- deutlich im Log/Timeline-Report markieren, dass hier ein Fallback griff.

---

## 4. Wo im Code das andockt (technischer Fahrplan)

Kein Code in diesem Dokument - nur die Ansatzpunkte, damit die Umsetzung
zielgerichtet ist:

1. **`app/cutter/highlight_cutter_pointbased.py`**
   - Neue Funktion `score_windows(merged_windows, rms, times, yolo_event_times, cfg, game_context)`
     zwischen Phase D und Stufe 2 einhaengen (in `process_video`).
   - `Config` um Felder erweitern: `enable_llm_scoring`, `min_worthiness_score`,
     `llm_provider`, `llm_model`, `llm_batch_size`, `scoring_mode`.
   - Die bisherigen Noise-Filter-Felder (`discard_isolated_audio_points`,
     `min_cluster_confidence_enabled`) bleiben als **Fallback/Legacy-Modus**
     erhalten (Abwaertskompatibilitaet, siehe 6).

2. **Neues Modul, z.B. `app/scoring/worthiness_scorer.py`**
   - Baut die strukturierte Payload pro Fenster.
   - Kapselt den LLM-Client (austauschbar: Cloud-API-Client vs. lokaler
     Scorer) hinter einem gemeinsamen Interface, z.B.
     `score(window_features: dict) -> {"score": float, "reason": str}`.
   - Batching mehrerer Fenster in einen Request (Kosten/Latenz sparen).
   - Caching: Ergebnis pro Video/Fenster in einer Datei neben der Ausgabe
     speichern (wie schon `_metadata.json`), damit ein erneuter Lauf nicht
     nochmal bezahlt/gewartet werden muss.

3. **`config/games.py` / `config/games.json`**
   - Neues Feld `llm_context` (Klassen-Glossar) pro Spiel, analog zu `classes`.
   - Validierung dafuer in `_validate_game_entry` ergaenzen.

4. **`app/webui/server.py` + `frontend/`**
   - Neue Settings-Schema-Eintraege: Scoring an/aus, Mindest-Score-Slider,
     Anbieter/Modell-Auswahl.
   - Timeline/Log-Ausgabe (`_final_timeline.txt`, `intro_metadata`) um
     `worthiness_score` + `reason` pro Clip erweitern - **wichtig fuer
     Nachvollziehbarkeit** (professionelle Anforderung: du willst sehen,
     *warum* ein Clip drin oder draussen ist).
   - Review-Tool optional erweitern: Score + Begruendung neben dem Bild
     anzeigen, mit der Moeglichkeit den Score manuell zu korrigieren (das ist
     die Datenquelle fuer Schritt 3.5).

5. **Neuer, optionaler Trainings-Baustein** (erst wenn 3.5/Schritt 3-4 ansteht)
   - Analog zu `app/training/trainer.py`, aber fuer den lokalen Scorer statt
     YOLO. Eigenes leichtgewichtiges Modell (kein Deep Learning noetig -
     Gradient Boosting reicht fuer strukturierte Tabellen-Features meist aus).

---

## 5. Phasenplan (Meilensteine)

| Phase | Inhalt | Ergebnis | Status |
|---|---|---|---|
| **M0** | Entscheidungen aus Abschnitt 3 treffen (Anbieter, Skala, Schwelle, Payload-Schema, Spiel-Glossar-Texte schreiben) | Klarer Rahmen, keine Code-Aenderung noetig | ✅ erledigt |
| **M1** | `WorthinessScorer`-Modul bauen (Payload-Bau + LLM-Client + JSON-Schema-Validierung + Retry/Fallback) | Isoliert testbar, noch nicht in die Pipeline eingehaengt | ✅ erledigt |
| **M2** | In `process_video` einhaengen, `Config`-Felder + Web-UI-Settings ergaenzen | Scoring laeuft, filtert Fenster, aber noch ohne Review-Integration | ✅ erledigt |
| **M3** | Score + Begruendung in Timeline/Metadata-Dateien ausgeben | Nachvollziehbarkeit/Transparenz gegeben | ✅ erledigt |
| **M4** | Shadow-Mode: Scoring **parallel** zur alten Heuristik laufen lassen, beide Ergebnisse loggen/vergleichen, OHNE dass Shadow-Ergebnis den Schnitt beeinflusst | Belastbare Datenbasis, um Schwellenwert realistisch zu kalibrieren, bevor "scharf" geschaltet wird | offen |
| **M5** | Umschalten: Scoring bestimmt tatsaechlich, was reinkommt (alte Heuristik nur noch als Fallback bei Fehlern) | Produktiv nutzbar | ✅ erledigt (`scoring_mode="llm"`) |
| **M6** | Review-Tool: Score anzeigen + manuell korrigierbar machen, Korrekturen persistieren | Datengrundlage fuer M7 | offen |
| **M7** (optional, langfristig) | Lokalen Scorer aus gesammelten Korrekturen trainieren, LLM nur noch als Fallback/Cold-Start fuer neue Spiele | Kein laufender API-Zwang mehr im Alltag | offen |

**Siehe auch Teil B (Abschnitt 9ff.) fuer die neue, von dir gewuenschte
Gespraechsinhaltsanalyse** - sie ist eine Erweiterung von M5, kein Ersatz.

---

## 6. Migrations-/Kompatibilitaetsstrategie

- Neuer `Config`-Schalter `scoring_mode: "legacy" | "llm" | "hybrid"`
  (Default zunaechst `"legacy"`, damit bestehende Videos/Workflows nicht
  ueberrascht werden).
- Alte Felder (`loud_threshold_percentile` etc.) bleiben bestehen und wirken
  weiterhin auf die **Fenstergroesse** (Timing), unabhaengig vom
  `scoring_mode` - sie sind ja fuer etwas anderes zustaendig (siehe Abschnitt 1/2).
- Reines Rollback: `scoring_mode = "legacy"` schaltet auf 100% altes Verhalten
  zurueck, ohne Codeaenderung.

---

## 7. Erweiterungsideen fuer spaeter (bewusst nicht v1)

- **Bonus-Buffer durch hohen Score** (analog zur heutigen Lautstaerke-Logik):
  sehr hoch bewertete Cluster bekommen mehr Post-Buffer. Erst sinnvoll, wenn
  Score zuverlaessig kalibriert ist (nach M4/M5).
- ~~**Multimodaler Kontext**: Whisper-Transkript von Sprachchat/Kommentar als
  zusaetzliches Signal~~ → **umgesetzt** (Transkript-Ausschnitt ist Teil der
  Scoring-Payload), aber nur als Zusatzkontext fuer bereits fertige
  Lautstaerke/YOLO-Fenster. Die weitergehende Idee - Transkript/Gespraech als
  **primaere Quelle fuer die Clip-Grenzen selbst** - ist jetzt eigenstaendig in
  **Teil B (Abschnitt 9ff., "Gespraechsmodus")** ausgearbeitet.
- **Scoreboard-/HUD-OCR**: zusaetzliche Spielzustands-Infos (z.B. Rundenstand,
  verbleibende Zeit) als Kontextsignal - kann "clutch"-Momente erkennbar machen.
- **Percentile-/relative Schwelle** pro Video statt absoluter Schwelle.
- **Multi-Spiel-Glossar-Editor** direkt im "Spiel hinzufuegen"-Formular der
  Web-UI (statt manuellem JSON-Edit).

---

## 8. Offene Fragen, die ich von dir brauche, bevor Code entsteht

1. Cloud-API oder lokales LLM? Falls Cloud: welcher Anbieter (Budget-Rahmen)?
2. Score-Skala: 0-100 ok? Absolute Schwelle ok, oder direkt percentile?
3. Soll Scoring in v1 **nur filtern** oder auch die Puffer-Laenge beeinflussen?
4. Willst du Shadow-Mode (M4) wirklich vor dem Scharfschalten, oder direkt
   "scharf" testen (schneller, aber riskanter fuer die ersten Videos)?
5. Pro Spiel: kannst du mir (oder dem LLM-Setup) kurze Texte liefern, was
   jede YOLO-Klasse bedeutet und wie wichtig sie ungefaehr ist?
6. Zielst du von Anfang an auf M7 (lokaler Scorer, kein Dauer-API-Zwang), oder
   reicht dir vorerst Cloud-LLM im Dauerbetrieb?

Sobald diese Punkte geklaert sind, kann M1 (das eigentliche Scoring-Modul)
direkt losgehen.

> Diese Fragen (1-3, 5) sind durch die Implementierung inzwischen beantwortet
> (lokales Ollama-LLM, 0-100/absolut, nur Filter in v1, `llm_context` in
> `games.json`). Offen bleiben 4 (Shadow-Mode M4) und 6 (lokaler Scorer M7).

---

# Teil B: Gespraechsmodus (Conversation Mode) - Erweiterung

> **Ausgangspunkt (deine Kritik):** Teil A bewertet nur, OB ein bereits aus
> Lautstaerke/YOLO gebautes Fenster drinbleibt - es aendert NIE, WO das
> Fenster anfaengt/aufhoert. Bei einem spielerisch ruhigen, aber inhaltlich
> interessanten Gespraech (Diskussion, Story, Witz ohne Lautstaerke-Ausschlag)
> gibt es evtl. gar kein Fenster, das bewertet werden koennte - oder ein
> bestehendes Fenster endet mitten im Gespraech, weil die Cluster-Logik nichts
> von Gespraechsinhalt weiss. Du willst stattdessen: **die Gespraechsstruktur
> selbst** entscheiden lassen, ob ein Themenblock interessant ist, und dann
> den **ganzen zusammenhaengenden Abschnitt** behalten statt eines kurzen
> Lautstaerke-Fensters - mit dem Ziel eines "perfekt vorgeschnittenen Videos"
> mit hoher Zuschauer-Retention.

## 9. Entscheidung: zuschaltbarer, zusaetzlicher Modus (kein Ersatz)

Laut deiner Vorgabe:
- **Kein Ersatz** fuer Teil A/die bestehende YOLO-Logik, sondern ein
  **zuschaltbarer Modus** (Checkbox in der Web-UI), z.B. `enable_conversation_mode`.
- **Nicht nur** Gespraechsanalyse: YOLO-Events muessen weiterhin greifen, auch
  wenn gerade "leise" gesprochen wird (z.B. ein Kill waehrend eines ruhigen
  Gespraechs darf nicht verloren gehen).
- **Nicht** fuer den Mehrpersonen-/Coop-Multicam-Cutter - ausschliesslich fuer
  die Solo-Pipeline in `highlight_cutter_pointbased.py`.

Daraus folgt eine **additive Architektur**: Die bestehenden Phasen A-D
(YOLO-/Audio-Punkte -> Cluster -> Fenster -> Merge) bleiben **unveraendert**
und liefern weiterhin "Action-Fenster". Parallel dazu erzeugt eine neue,
eigenstaendige Pipeline-Stufe "Gespraechs-Fenster" aus dem Transkript. Beide
Fenster-Listen werden vor Stufe 2 (interne Luecken) zusammengefuehrt:

```
Phase A-D (unveraendert)                    NEU, parallel:
YOLO-/Audio-Punkte -> Cluster               Transkript (faster-whisper,
  -> Fenster -> Merge                       bereits vorhanden ueber
  => "Action-Fenster"                       enable_speech_to_text)
                                                |
                                                v
                                       Phase G1: Pausen-Kandidaten
                                       (Luecken zwischen Transkript-
                                        Segmenten >= conversation_pause_sec)
                                                |
                                                v
                                       Phase G2: Fortsetzungs-Entscheidung
                                       je Pausen-Kandidat (LLM, batched):
                                       CONTINUE (gleiches/verwandtes Thema,
                                       Segment waechst weiter) vs. CUT
                                       (Thema zuende, naechstes beginnt neu)
                                                |
                                                v
                                       Phase G3: Interessant-Klassifikation
                                       je fertigem Gespraechs-Segment (LLM):
                                       Humor/Lachen, Streit/Diskussion/Drama,
                                       interessanter Fakt/Geschichte,
                                       stimmlicher Emotions-/Lautstaerke-
                                       Ausschlag; Fuellstoff-Segmente raus
                                                |
                                                v
                                       => "Gespraechs-Fenster"
                                          (nur als interessant eingestufte
                                           Segmente, Flag point_types=
                                           ["conversation"])

                    Action-Fenster + Gespraechs-Fenster
                              |
                              v
                 bestehende Phase D (merge_windows) - unveraendert,
                 fasst ueberlappende/benachbarte Fenster zusammen
                              |
                              v
                 Stufe 2 (interne Luecken) / Stufe 3 (Mikro-Trim)
                 - mit Sonderregel fuer `origin=conversation` (siehe 11.4)
```

## 10. Warum das NICHT gegen das Timing-Prinzip aus Teil A verstoesst

Teil A (Abschnitt 2) begruendet bewusst, dass das LLM **keine** Zeitstempel
erfinden soll, weil es dabei unzuverlaessig ist. Der Gespraechsmodus haelt
sich daran, auch wenn er LLM-gesteuerte Grenzen einfuehrt:

- Alle moeglichen Schnittpunkte (Pausen-Kandidaten) kommen **deterministisch**
  aus den Timestamps, die faster-whisper sowieso liefert (Luecke zwischen
  `segment[i].end` und `segment[i+1].start`). Das LLM bekommt diese Zeiten nur
  als Kontext, es **erfindet keine neuen**.
- Das LLM trifft an jedem Kandidaten nur eine **Klassifikationsentscheidung**
  (CONTINUE/CUT, bzw. interessant/Fuellstoff) - keine Zahl, die es erfinden
  koennte, sondern eine Auswahl zwischen vorgegebenen, bereits vorhandenen
  Zeitpunkten.
- Es wird **nie innerhalb** eines Whisper-Segments geschnitten, nur
  **zwischen** Segmenten - ein Gedanke/Satz wird also nie mitten drin
  abgeschnitten.

## 11. Risiken/Widersprueche in deinem Ansatz + Vorschlaege

Du hast explizit nach Problemen gefragt - hier sind die, die mir auffallen,
inklusive Loesungsvorschlag. Keiner davon macht die Grundidee kaputt, sie
praezisieren nur die Umsetzung.

### 11.1 Feste Pausenlaenge ist kein zuverlaessiges Schnittkriterium

**Problem:** Eine starre Pausenschwelle (z.B. "2s Stille = Thema zuende")
trifft sowohl "Thema wirklich zuende" als auch "bewusste Pause vor der
Pointe" oder "kurzes Nachdenken mitten im Satz" - akustisch nicht
unterscheidbar.

**Loesung:** Pausenlaenge nur zur **Kandidaten-Generierung** nutzen (billig,
deterministisch, filtert nur die Mini-Atempausen raus). Die eigentliche
CONTINUE/CUT-Entscheidung immer per LLM mit Text davor **und** danach treffen
- nie allein anhand der Pausendauer. Das deckt sich mit deiner eigenen
Formulierung ("nur wenn es wirklich mit dem Thema weitergeht") - ich mache es
hier nur explizit zur Architekturregel, damit es im Code nicht versehentlich
doch zur reinen Zeit-Schwelle verkommt.

### 11.2 Kandidaten-Flut bei langen Aufnahmen (Kosten/Latenz)

**Problem:** Ein mehrstuendiger Stream kann hunderte Pausen-Kandidaten haben -
zu viele fuer sinnvolle LLM-Batches, und Themenkontinuitaet ueber
Chunk-Grenzen hinweg geht leicht verloren.

**Loesung:** Batching analog zum bereits etablierten `llm_batch_size`-Muster
in `worthiness_scorer.py`, aber mit **ueberlappendem Kontext** (die letzten
1-2 Saetze des vorherigen Chunks werden im naechsten Chunk mitgeschickt),
damit ein Thema, das ueber eine Chunk-Grenze hinweg weiterlaeuft, nicht
faelschlich als "zuende" gilt.

### 11.3 "Interessant" vs. "nur Fuellwoerter" ist genau die schwierige Frage

Das ist dein eigener offener Punkt - hier mein Vorschlag, ein zweistufiges
Vorgehen:

1. **Schnelle, deterministische Vorfilterung** mit einer kleinen
   Fuellwort-/Partikel-Liste (“ähm”, “halt”, “ne”, “ja genau”, “sozusagen”,
   “mhm”, “okay”), aber **nur um reine Bestaetigungs-Mini-Segmente zu
   markieren** - NICHT um sie automatisch zu loeschen. Sie bleiben als
   Kontext fuer die LLM-Anfrage erhalten, damit der Gespraechsfluss nicht
   zerrissen wird (ein Fuellwort kann Teil eines witzigen Satzes sein, z.B.
   “ja ne, is klar” direkt vor einem Lacher).
2. **Finale Entscheidung immer per LLM**, mit den von dir gewaehlten
   Kriterien (Humor/Lachen, Streit/Diskussion/Drama, interessanter
   Fakt/Geschichte, stimmlicher Emotions-/Lautstaerke-Ausschlag) UND einer
   "ist das ueberwiegend Fuellstoff ohne eigenen Inhalt"-Einschaetzung. Reine
   Wortlisten koennen diese Unterscheidung nicht zuverlaessig treffen, ein
   LLM mit Kontext schon eher.

### 11.4 Stufe 2 (interne Luecken-Entfernung) widerspricht dem Gespraechsmodus

**Problem:** `remove_internal_gaps` (Stufe 2) ist fuer Action-Clips gebaut und
entfernt Stille aggressiv. Bei einem Gespraechs-Fenster, das gerade bewusst
ueber eine Pause hinweg als "ein zusammenhaengendes Thema" erkannt wurde,
wuerde Stufe 2 genau diese Pause wieder rausschneiden - das wirkt dann wie ein
harter Jump-Cut mitten im Gespraech und widerspricht dem Ziel "perfekt
vorgeschnitten".

**Loesung:** Gespraechs-Fenster bekommen ein eigenes Flag (analog zu
`point_types` heute schon "yolo"/"audio" unterscheidet, hier zusaetzlich
`"conversation"`), und Stufe 2/3 wenden fuer diesen Ursprung einen deutlich
lockereren Schwellenwert an oder lassen diese Fenster ganz unangetastet -
ihre Grenzen kommen ja bereits aus einer bewussten Gespraechsanalyse, nicht
aus roher Lautstaerke.

### 11.5 Retention vs. Vollstaendigkeit ist ein echter Zielkonflikt

**Problem:** Maximale Retention will keine toten Strecken, aber ein
abgeschnittener Gedanke wirkt unprofessionell und widerspricht "perfekt
vorgeschnitten".

**Empfehlung:** Im Zweifel lieber einen Fuellsatz zu viel behalten (wenn er
noetig ist, damit der naechste interessante Satz noch Sinn ergibt), als einen
Gedanken mitten im Satz zu kappen. Harte Regel: nie innerhalb eines
Whisper-Segments schneiden (siehe 10) - das ist bereits durch die
Kandidaten-Konstruktion sichergestellt, nicht nur eine Empfehlung.

### 11.6 Kurze Lacher/Witze tauchen im Transkript evtl. gar nicht auf

**Problem:** faster-whisper transkribiert gesprochene Worte, aber reines
Lachen ohne Worte wird oft gar nicht oder nur unzuverlaessig erfasst. Ein
kurzer, lauter Lacher ohne Text drumherum koennte im Transkript unsichtbar
sein und durchs Raster fallen, obwohl er im Audio eindeutig ist.

**Loesung (v1, pragmatisch):** Lautstaerke-Kennzahlen (RMS) **im und direkt
nach** einem Gespraechs-Segment als zusaetzliches Signal in Phase G3
mitgeben - genau das meintest du ja mit deinem Kriterium "Lautstaerke-/
Emotions-Ausschlag in der Stimme", analog zu `loud_ratio_in_window`, das
heute schon fuer die Teil-A-Payload berechnet wird. Ein Lautstaerke-Spike
ohne viel Text wird so trotzdem als "interessant" erkannt, auch wenn das
Transkript dafuer leer/duenn ist. Eine dedizierte
Lachen-Erkennung (Audio-Klassifikator statt RMS-Proxy) waere eine spaetere
Verbesserung, kein v1-Scope.

### 11.7 Keine Mehrpersonen-Unterstuetzung (bewusst, laut deiner Antwort)

Zur Abgrenzung dokumentiert: Dieser Gespraechsmodus ist fuer **einen**
Sprecher/Kommentator in der Solo-Pipeline gedacht, nicht fuer den
Coop-Multicam-Cutter (`coop-multicam-cutter-roadmap.md`). Sollten spaeter
doch Mehrpersonen-Gespraeche relevant werden, braucht es zusaetzlich
Sprecher-Diarisierung (z.B. `pyannote`) - bewusst nicht Teil dieser Roadmap.

## 12. Kriterien fuer "interessantes Gespraech" (Phase G3)

Deine Auswahl, als Scoring-Dimensionen (analog zu `humor_score`/
`interest_score` in Teil A):

- **Humor/Lachen** - witzige Kommentare, Lachen (auch via RMS-Proxy, siehe 11.6)
- **Streit/Diskussion/Drama** - Meinungsverschiedenheit, hitzige Debatte
- **Interessanter Fakt/Geschichte erzaehlt** - Anekdote, ueberraschende Info
- **Lautstaerke-/Emotions-Ausschlag in der Stimme** - ploetzliche Erregung,
  Aufregung, Schreien, etc.

Bewusst **nicht** mit aufgenommen (laut deiner Auswahl): "Ueberraschung/
Reaktion auf Spielereignis" - das deckt bereits Teil A/YOLO ab, hier ginge es
sonst um doppelte Zustaendigkeit.

## 13. Config- & Web-UI-Aenderungen

Neue Felder (Vorschlag), analog zur bestehenden Settings-Tabelle in
`app/webui/server.py`:

| Feld | Typ | Beschreibung |
|---|---|---|
| `enable_conversation_mode` | bool | Checkbox "Gespraechsmodus (Beta)" - nur sinnvoll/aktivierbar mit `enable_speech_to_text=true` |
| `conversation_pause_sec` | float | Mindestpause zwischen Transkript-Segmenten, um als Schnitt-**Kandidat** zu zaehlen (Startwert z.B. 1.0-1.5s) |
| `conversation_interest_threshold` | float (0-100) | Mindest-Score aus Phase G3, ab dem ein Gespraechs-Segment behalten wird |
| `conversation_context_sentences` | int | Wie viele Saetze vor/nach als Kontext in die G1/G3-LLM-Anfrage gehen (Startwert z.B. 2) |

Wiederverwendet: `llm_provider`, `llm_model`, `ollama_base_url`,
`llm_batch_size`, `whisper_model_size`, `whisper_language`,
`enable_speech_to_text` (wird bei aktivem Gespraechsmodus effektiv Pflicht -
Validierung ergaenzen).

## 14. Technischer Fahrplan (Codeanker)

1. **Neues Modul `app/scoring/conversation_segmenter.py`**
   - `find_pause_candidates(transcript_segments, min_pause_sec)` - rein
     deterministisch aus den Whisper-Timestamps.
   - `classify_continuations(transcript_segments, candidates, cfg)` -
     LLM-Aufruf, batched analog zu `worthiness_scorer.score_windows`
     (gleiches JSON-Vertrags-/Fallback-Muster, fail-open).
   - `build_conversation_segments(...)` - rein deterministisches Mergen
     anhand der CONTINUE/CUT-Ergebnisse.
   - `score_conversation_segments(...)` - Phase G3, liefert `score`,
     `humor_score`, `interest_score`/-aequivalente plus `reason` pro Segment.
2. **`highlight_cutter_pointbased.py`**
   - Neue Stufe zwischen Phase D und der bestehenden Phase E: Gespraechs-
     Fenster erzeugen, mit `point_types=["conversation"]` markieren, dann
     zusammen mit den Action-Fenstern durch das bestehende `merge_windows()`
     schicken.
   - `Config` um die Felder aus Abschnitt 13 erweitern.
   - `remove_internal_gaps`/Mikro-Trim pruefen das Flag, um
     `conversation`-Fenster von aggressiver Stille-Entfernung auszunehmen
     (siehe 11.4).
3. **`app/webui/server.py` + `frontend/`**
   - Checkbox + die 3 neuen Felder in der Settings-Liste ergaenzen.
4. **`_final_timeline.txt` / `_metadata.json`**
   - `conversation_score`/`reason` pro Clip ausgeben, gleiches
     Transparenz-Prinzip wie `llm_worthiness_score` heute.

## 15. Phasenplan Teil B

| Phase | Inhalt | Ergebnis |
|---|---|---|
| **C0** | Entscheidungen Abschnitt 13 final festzurren (Startwerte grob schaetzen, spaeter per C5 kalibrieren) | Rahmen steht |
| **C1** | `conversation_segmenter.py`: Pausen-Kandidaten + Fortsetzungs-Entscheidung (G1), isoliert getestet auf echten Transkripten, nur Logging, kein Schnitt | Du kannst pruefen, ob Segmentgrenzen "richtig" wirken |
| **C2** | Interessant-/Fuellstoff-Klassifikation (G3) dazu | Score pro Segment sichtbar |
| **C3** | Einhaengen in `process_video` (additiv zu Action-Fenstern), Checkbox + Felder in Web-UI | Gespraechsmodus end-to-end nutzbar |
| **C4** | Sonderbehandlung Stufe 2/3 fuer `conversation`-Fenster (11.4) | Kein Zerhacken natuerlicher Gespraechspausen mehr |
| **C5** | Ein paar echte Videos mit/ohne Gespraechsmodus vergleichen, `conversation_pause_sec`/`conversation_interest_threshold` nachjustieren | Kalibrierte Defaults |

## 16. Offene Fragen fuer Teil B

1. Startwert `conversation_pause_sec`: 1.0-1.5s als erster Versuch ok, oder
   hast du aus deinen Aufnahmen ein Gefuehl fuer typische
   "Themenwechsel-Pausen"?
2. `conversation_interest_threshold`: eher grosszuegig starten (mehr behalten,
   dann manuell kuerzen) oder streng (Risiko: leise, aber interessante
   Gespraeche fallen raus)?
3. Soll der Gespraechsmodus nur mit `scoring_mode="llm"` kombinierbar sein
   (inhaltlich naheliegend, da beides ein LLM+Transkript braucht), oder auch
   mit `scoring_mode="legacy"` (Action-Fenster rein nach Lautstaerke,
   Gespraechs-Fenster zusaetzlich per LLM)?
4. Soll im Export sichtbar sein, WARUM ein Clip drin ist (Action vs.
   Gespraech), z.B. als eigene Kategorie in `_final_timeline.txt` - vermutlich
   ja, analog zu `llm_score_reason` heute?

Sobald diese Punkte geklaert sind, kann C1 direkt losgehen.

## 17. Umsetzungsstand Teil B (v1, Checkbox "Gespraechsmodus (Beta)")

Umgesetzt in `app/scoring/conversation_segmenter.py` + `_analyze_segments`:

- **Bloecke:** lange Sprechpause (`conversation_topic_gap_sec`) = neuer Block, zu lange Bloecke
  werden an der groessten Pause geteilt. Die CONTINUE/CUT-Entscheidung (G2) per LLM ist
  bewusst noch NICHT drin - das LLM bewertet nur, ob ein Block interessant ist (G3).
- **Abweichung von 11.4:** Gespraechs-Bloecke werden NICHT unangetastet gelassen, sondern per
  Jump-Cut auf die gesprochenen Stellen gestrafft (`conversation_cut_gap_sec`,
  `conversation_pad_sec`). Pausen mit YOLO-Event oder lautem Moment (Lachen ohne Text,
  `conversation_loud_gap_*`) bleiben erhalten.
- **Zusammenspiel mit Action:** Action-Fenster (Pre-/Post-Buffer wie bisher) und Gespraechs-
  Segmente werden auf einer Zeitachse vereinigt (`merge_segment_records`); direkt angrenzendes
  Reden verschmilzt mit dem Gunfight, Jump-Cuts innerhalb des Gespraechs bleiben bestehen.
- **Fail-Closed:** Ist das LLM nicht erreichbar, gibt es keine Vorschlaege (statt alles
  Gesprochene vorzuwaehlen). Action-Fenster verhalten sich unveraendert (Fail-Open).
- Funktioniert auch mit `scoring_mode="legacy"`; das Transkript wird pro Video gecacht (`cache/transcripts`).
- Export: `point_types` enthaelt `conversation`, `_metadata.json` hat `conversation_score`/`conversation_reason`.
- **Auswahl-Dialog statt Auto-Entscheidung (`conversation_review`, Standard an):** Das LLM entscheidet
  nicht mehr ueber Rein/Raus, sondern liefert nur Titel, Scores und einen Vorschlag
  (`conversation_interest_threshold`). Vor der finalen Timeline pausiert die Analyse; die Web-UI zeigt
  Themen mit ihren Saetzen (Whisper-Segmente), du waehlst Themen oder einzelne Saetze
  (`POST /api/conversation_review`). Jump-Cuts laufen nur ueber die gewaehlten Saetze
  (`shape_selected_spans`); abgewaehlte Saetze bleiben auch dann draussen, wenn in ihrer Luecke ein
  YOLO-Event liegt. Mit `conversation_review=False` (oder ohne UI, z.B. CLI) gilt der Vorschlag automatisch.
  Bei mehreren Videos erscheint der Dialog pro Video, sobald dessen Analyse soweit ist.
  `_gespraeche.txt` zeigt die tatsaechliche Auswahl (`BEHALTEN 8/12 Saetze`).
- **Caches (`cache/conversation/`):** Die LLM-Bewertung wird pro Video + Themenbloecke + Modell + Spiel-Kontext
  gecacht (ein Neulauf mit anderen Puffern kostet keine LLM-Zeit; die Vorschlags-Schwelle wird frisch angewendet;
  Fallback-Ergebnisse werden nie gecacht). Die bestaetigte Auswahl wird pro Video + Themenbloecke gespeichert und
  im Dialog vorausgewaehlt (`Gespeicherte Auswahl`); mit `conversation_auto_reuse` entfaellt der Dialog dann.
  Aendern sich Transkript oder Blockbildung, passen Caches nicht mehr und werden ignoriert.
- **Dialog:** Sortierung nach Zeit/Score und "Themen unter der Vorschlags-Schwelle ausblenden" (angehakte Themen
  bleiben sichtbar).
- **Whisper:** `whisper_audio_track` (global; N-te Audiospur per ffmpeg als 16-kHz-WAV, z.B. Mikrofon auf eigener
  OBS-Spur) und `whisper_initial_prompt` (Fachbegriffe/Insider pro Spiel). Beide sind Teil des Transkript-Caches.
- **Globale Einstellungen** (LLM, Whisper-Modell/-Spur, Encoding) werden in `config/global_settings.json` gespeichert
  und ueberleben Neustarts; "Zuruecksetzen" betrifft nur die Einstellungen des aktuellen Spiels.
- **UX-Paket Auswahl-Dialog:** Vorhoeren per ▶ (ffmpeg-WAV-Ausschnitt, alle Tonspuren gemischt, nur fuer das Video der
  offenen Auswahl), Tastatur (↑↓, Leertaste, →←, P, /, Strg+Z, Strg+Enter), Shift+Klick-Bereich, Textsuche,
  Rueckgaengig, Live-Laenge nach Jump-Cuts (`/api/conversation_estimate`, gleiche Logik wie der Export),
  Ton + Tab-Blinken bei wartendem Dialog im Hintergrund-Tab.
- **Mehrere Videos (FCPXML-Export):** Die Analyse des naechsten Videos startet, sobald das vorherige an der Auswahl
  wartet (`Core._pipelined_results`); die Dialoge kommen strikt in Videoreihenfolge ("Video 2 von 3"). Das Log
  jeder Analyse wird thread-sicher erfasst. Gilt nicht fuer "ML Pipeline + FCPXML".
- **Timeline:** Themen-Titel stehen im Clip-Namen (`Clip 003 - Titel`) und als Marker am Themenanfang.
- **"Gespraechs-Auswahl bearbeiten":** wiederholt den letzten FCPXML-Export mit offenem Dialog (Caches -> schnell).
- **Einstellungen:** eigene Gruppe "Gespraechsmodus" (Felder nur bei aktivem Modus), Jump-Cut-Stile straff/normal/locker,
  Fortschritt der LLM-Bewertung mit Restzeit-Schaetzung.
