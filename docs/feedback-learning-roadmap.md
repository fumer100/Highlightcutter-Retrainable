# Roadmap: Feedback-Lernen aus Resolve-Rückimporten

Ziel: Das Tool lernt aus dem, was du in DaVinci Resolve am automatischen Rohschnitt änderst (Nachlauf verlängern,
Kills rauswerfen, Momente ergänzen), und kann diese Muster später **optional** beim Export berücksichtigen.
Dein bisheriger Workflow bleibt unverändert: ohne Import passiert nichts anderes als bisher.

> Wichtig: Das Tool lernt **nicht deinen Humor**. Es lernt messbare Muster hinter deinen Entscheidungen
> (z. B. „nach dem Kill wird noch gesprochen -> Nachlauf ~4 s“). Die Entscheidung, was ins Video kommt, bleibt bei dir.

## 1. Stand

| Phase | Inhalt | Status |
|---|---|---|
| 1 | Run-Snapshot beim Export, Resolve-Rückimport, Matching, Bericht, Ablage pro Spiel | ✅ umgesetzt |
| 2 | Lernprofil pro Spiel (Nachlauf/Vorlauf, Löschkandidaten) aus den gesammelten Diffs | geplant |
| 3 | Export-Schalter **Statisch \| Gelernt** (Standard: Statisch) | geplant |
| 4 | Vorschlags-Spur für übersehene Momente, Rückfluss ins YOLO-Training | Idee |

Phase 1 sammelt nur Daten und zeigt dir einen Bericht. Es ändert **keine** Cutter-Einstellungen und keinen Export.

## 2. Workflow (Phase 1)

1. Wie gewohnt eine FCPXML exportieren. Dabei wird automatisch ein **Run-Snapshot** gespeichert
   (nur wenn ein Spiel ausgewählt ist). Im Log erscheint `[Feedback] Run gespeichert: ...`.
2. In Resolve schneiden wie bisher.
3. Fertige Timeline aus Resolve als FCPXML exportieren (Datei > Exportieren > Timeline > FCPXML).
4. Im Web-UI: **📥 Fertige Timeline importieren** und die Datei wählen.
5. Das Tool ordnet sie automatisch dem passenden Run zu und zeigt den **Feedback-Bericht**
   (behalten, angepasst, gesplittet, verbunden, gelöscht, ergänzt, pro Clip mit Anfangs-/Ende-Abweichung).

Mehrfaches Importieren desselben Runs ist möglich (z. B. nach weiterem Feinschnitt). Zum Lernen zählt pro Run
der neueste Import, ältere bleiben als Historie erhalten.

## 3. Datenablage

Pro Spiel unter `feedback/<Spiel>/` im Projektordner:

```
feedback/<Spiel>/
  runs/   <run_id>.json                 # was das Tool vorgeschlagen hat (Snapshot)
  edits/  <run_id>__<Zeitstempel>.json  # Vergleich mit deiner fertigen Timeline (Diff)
```

**Run-Snapshot** (`app/learning/run_record.py`): `run_id`, Spiel, Zeitstempel, Timeline-Name, Pfad der FCPXML,
`cutter_mode` (aktuell immer `static`), Snapshot aller Cutter-Einstellungen (`cfg`) und pro Video: Pfad, Dateigröße,
Änderungsdatum, Dauer, FPS und alle Clips mit stabiler ID (`<run_id>:v<Video>:c<Nr>`), Start/Ende im Originalvideo,
Label, Merkmalen (Abschnitt 5) und Score-Metadaten.

**Diff** (`app/learning/matcher.py`): Status pro Clip, Zeitabweichungen, entfernte Lücken, Verbindungen,
ergänzte Bereiche und eine Zusammenfassung. Die Merkmale des Clips werden mitkopiert, damit ein Diff
für sich allein als Trainingsdatensatz taugt.

Die Ordner enthalten Videopfade und Zeiten, aber keine Videos. `feedback/` wird nicht von `.gitignore` erfasst;
willst du die Daten nicht versionieren, trage den Ordner dort ein.

## 4. Mapping: fertige Timeline <-> Run

Zugeordnet wird über die **Zeit im Originalvideo**, nicht über Clip-Namen (die ändert man in Resolve schnell).

1. **Parser** (`app/learning/resolve_import.py`): liest `asset-clip` (so schreibt dieses Tool) und `clip` mit
   `video`-Kind (so exportiert Resolve häufig), inklusive Timecode-Offset der Quelle. Ergebnis pro Timeline-Clip:
   Quelldatei + Start/Ende in Sekunden. Nicht ausgewertet (aber gezählt): Zeitlupe/Retiming, Compound-/Multicam-Clips,
   verbundene Spuren (`lane`), Titel/Übergänge. `.fcpxmld`-Bundles werden ebenfalls gelesen.
2. **Run wählen** (`app/learning/feedback.py`): der Run mit der größten Zeit-Überlappung zwischen deinen Clips und seinen
   Export-Clips; bei Gleichstand der neueste. Die API akzeptiert auch eine explizite `runId`.
3. **Video zuordnen**: gleicher Pfad, sonst gleicher Dateiname (Video wurde verschoben).
4. **Clips klassifizieren**. Toleranz 0,1 s (≈ 3 Frames, damit Frame-Rundung nicht als Änderung zählt):

| Status | Bedeutung | Gespeichert |
|---|---|---|
| `kept` | unverändert übernommen | - |
| `adjusted` | Anfang und/oder Ende verschoben | `start_delta`, `end_delta` in s (+ = später, − = früher) |
| `split` | in Stücke zerlegt, dazwischen Teile entfernt | `gaps_removed` |
| `merged` | mit Nachbarclip zu einem Stück verbunden | `merged_with` |
| `deleted` | nicht mehr in der Timeline | - |
| *ergänzt* | von dir hinzugefügter Bereich, den kein Export-Clip abdeckt | `added` (Start, Ende) |

Sonderfälle:
- **Zusätzlicher Inhalt in der Timeline** (Intro, Memes zwischen den Clips, Musik, Titel, Farbflächen, Übergänge):
  Alles, was nicht aus einem Video des Runs stammt, wird ignoriert und nur gezählt („N fremde Elemente ignoriert“).
  Das beeinflusst weder die Zuordnung noch den Status noch die Lerndaten. Das funktioniert, weil über die Zeit im
  **Originalvideo** verglichen wird: Verschiebt ein Intro oder Meme die Timeline-Positionen, ändert sich an der
  Quellzeit der Spielerclips nichts. Memes zählen auch nicht als „ergänzt“ (das gilt nur für Bereiche aus dem Run-Video).
- **Video nicht in der Timeline**: Seine Clips zählen **nicht** als gelöscht (sonst wäre jede Timeline eines anderen
  Videos „alles gelöscht“). Der Bericht nennt es unter „Nicht in der Timeline“.
- **Reiner Schnitt ohne Entfernen** (Blade ohne Lücke) bleibt ein Clip.
- **Ergänzt** zählen nur Bereiche ab 0,5 s, die keinen Export-Clip berühren. Eine Verlängerung eines Clips ist
  `adjusted`, nicht „ergänzt“.

## 5. Merkmale pro Clip

Berechnet in `app/learning/features.py`, gespeichert in `intro_metadata[i]["features"]` (also auch in `_metadata.json`)
und im Run-Snapshot. **`None` heißt „nicht gemessen“** (z. B. kein Transkript), nicht „0“.

| Merkmal | Bedeutung |
|---|---|
| `event_classes`, `event_count` | YOLO-Klassen/Anzahl der Erkennungen im Clip |
| `tail_event_classes` | Erkennungen in den 4 s **nach** dem Clip (Aktion geht weiter?) |
| `tail_speech_sec`, `clip_speech_sec` | Sprechzeit im Nachlauf bzw. im Clip (braucht Whisper, sonst `None`) |
| `tail_loud_ratio` | Anteil „lauter“ Samples im Nachlauf (braucht Audio, nicht bei „Audio ignorieren“) |
| `gap_prev_sec`, `gap_next_sec` | Abstand zum vorherigen/nächsten Clip |
| `position` | relative Position im Video (0-1) |
| `tail_window_sec` | tatsächlich ausgewertetes Nachlauf-Fenster |

Zusätzlich im Snapshot: `cluster_size`, `point_types`, `yolo_count`, `audio_count`, `score` und die LLM-Scores.
Hinweis: `tail_speech_sec` ist nur gefüllt, wenn das Transkript ohnehin berechnet wird (Gesprächsmodus oder LLM-Scoring).

## 6. Wie das Lernen später funktioniert (Phase 2)

Alles **pro Spiel** (und bei Event-Klassen pro Klasse), mit Zeitgewichtung (neuere Videos zählen mehr):

1. **Nachlauf/Vorlauf**: aus `end_delta`/`start_delta` der Clips mit Status `kept`/`adjusted`/`split`, getrennt nach
   „im Nachlauf wird gesprochen/laut“ und „Stille“. Ergebnis: ein Offset je Gruppe, begrenzt (z. B. ±4 s).
   Er greift nur bei genug Stichproben und stabilen Werten, sonst gilt der statische Wert.
2. **Löschkandidaten**: einfaches Modell (logistische Regression) aus den Merkmalen -> Wahrscheinlichkeit „würde ich löschen“.
   Wird nur als **Marker** gezeigt (z. B. gelb „wahrscheinlich raus (72 %)“), Clips bleiben in der Timeline.
3. **Übersehene Momente**: ergänzte Bereiche werden mit ihren Merkmalen gesammelt (Basis für Vorschläge/Review-Material).

Mindestdaten (Vorschlag): 8 importierte Videos und 100 Clips pro Spiel. Darunter bleibt „Gelernt“ gesperrt.

## 7. Export-Schalter Statisch | Gelernt (Phase 3)

- Im Export-Dialog: **Cutter-Modus: Statisch (wie bisher) | Gelernt**. Standard **Statisch** = exakt der heutige Code.
- „Gelernt“ legt Offsets **auf** die statischen Werte, ersetzt sie nicht, und ist pro Spiel erst ab den Mindestdaten wählbar.
- Der Run-Snapshot speichert den Modus. Im Modus „Gelernt“ werden zusätzlich `static_start`/`static_end` je Clip
  gespeichert, damit **immer gegen die statische Basis** gelernt wird. Sonst würde das Tool seine eigenen Vorschläge
  als „dein Geschmack“ lernen (Rückkopplung). Das Feld ist im Snapshot-Format bereits vorgesehen.
- Mit dem gespeicherten Modus lässt sich später vergleichen, ob „Gelernt“ weniger Korrekturen braucht
  (`unchanged_rate`, `kept_rate` im Bericht).

## 8. Grenzen

- Humor, der nur im Bild oder im Kontext steckt, ist nicht messbar und wird nicht gelernt.
- Ohne genug Daten (grob ab 15-20 bearbeiteten Videos) bringt das Lernen kaum etwas.
- Zeitlupe/Retiming und Compound-/Multicam-Clips in der fertigen Timeline werden ignoriert.
- Der COOP-Multicam-Export ist in Phase 1 nicht angebunden (nur Solo-/Kombi-Timelines).
- Der Import funktioniert nur für Exporte, die mit diesem Tool gemacht wurden (der Run-Snapshot fehlt sonst).
- Dein Geschmack ändert sich: deshalb Zeitgewichtung und jederzeit der Schalter zurück auf „Statisch“.

## 9. Wo das im Code andockt

| Teil | Datei |
|---|---|
| Clip-Merkmale berechnen | `app/learning/features.py`, aufgerufen in `_analyze_segments` (`highlight_cutter_pointbased.py`) |
| Run-Snapshot schreiben/lesen | `app/learning/run_record.py`, aufgerufen von `export_fcpxml_timeline` und `write_combined_fcpxml_timeline` über `_record_feedback_run` |
| Resolve-FCPXML lesen | `app/learning/resolve_import.py` |
| Diff (Matching/Status) | `app/learning/matcher.py` |
| Import, Run-Wahl, Ablage, Überblick | `app/learning/feedback.py` |
| Web-UI | `server.py` (`import_feedback`, `/api/feedback_import`, `/api/feedback_overview`, Dateidialog `fcpxml`), `frontend/index.html` + `app.js` (Button, Bericht) |
| Tests | `tests/test_feedback_learning.py` |

## 10. Offene Punkte

- Run im UI manuell wählen, falls die automatische Zuordnung danebenliegt (API kann es schon: `runId`).
- Anbindung des COOP-Multicam-Exports.
- Lernprofil (Phase 2) und Schalter (Phase 3) bauen, sobald genug Importe vorliegen.
- Mindestdaten und Begrenzung der Offsets nach den ersten echten Berichten festlegen.
