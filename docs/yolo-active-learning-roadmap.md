# Roadmap: Robustes, präzises YOLO-Training und professionelles Active Learning

Ziel: Das bestehende Active-Learning-Gerüst und das YOLO-Training so weiterentwickeln, dass die
Modelle langfristig **robust** (stabil über Videos, Patches, Maps, Auflösungen) und **sehr präzise**
(wenige False Positives, hohe Recall bei seltenen Klassen) werden.

Dieses Dokument ist die Review- und Entscheidungsgrundlage, nicht der Code selbst. Es enthält:
den Ist-Zustand, die Befunde aus den echten Daten, alle Änderungsvorschläge mit Priorität und
Aufwand sowie eine empfohlene Reihenfolge. Die einzelnen Punkte werden danach gemeinsam umgesetzt.

Stand der Analyse: 2026-12-02. Grundlage: Code unter `app/training`, `app/pseudo_label`,
`app/dataset`, `app/core`, `app/extractor`, `app/webui`, die `training_history.json` der Spiele,
`args.yaml`/`results.csv` der Läufe und die tatsächlichen Datensätze unter `datasets/`.

Legende: **P1** = größter Hebel, **P2** = wichtig, **P3** = Feinschliff.
Aufwand: **S** = klein, **M** = mittel, **L** = groß.

---

## 1. Ist-Zustand

```
Video -> YOLO-Scan (Events) -> Frames extrahieren (Duplikat-Filter) -> Vorlabeln (AutoAnnotator)
      -> Review (unsicher) / Auto-Train (sicher) / verwerfen (nichts erkannt)
      -> Dataset (train / val / golden, Split pro VIDEO)
      -> Training (Ultralytics, Start von current.pt oder Basisgewichten)
      -> Bewertung best.pt gegen current.pt auf Golden Set -> übernehmen oder ablehnen
```

| Baustein | Datei | Kurzbeschreibung |
|---|---|---|
| Trainer | `app/training/trainer.py` | `train()`, Dataset-YAML, Bewertung des Kandidaten, Modell-Update mit Backup |
| Evaluation | `app/training/evaluation.py`, `_eval_worker.py` | Golden-Vergleich im Subprozess, `decide()` mit Toleranzen |
| History | `app/training/training_history.py` | Dataset-Snapshot und Eval-Ergebnis pro Training |
| Active Learning | `app/training/active_learning.py` | **Nur ein Stub** (`run_weekly`), wird nirgends benutzt |
| Pseudo-Labels | `app/pseudo_label/auto_annotator.py` | Entscheidung auto / review / verworfen anhand der schwächsten Box |
| Auswahl | `app/core/pipeline_controller.py` | Review-Priorität (Unsicherheit + Seltenheit), Collect-Modus |
| Stufen | `app/core/adaptive_thresholds.py` | Schwellen wachsen mit der Zahl gelabelter Bilder |
| Splits | `app/dataset/dataset_manager.py`, `video_split.py` | Split pro Video, Golden/Val/Train |
| Extraktion | `app/extractor/frame_extractor.py`, `app/core/bootstrap.py` | Frames mit Duplikat-Filter |
| Orchestrierung | `app/webui/server.py` (`_ml_worker`, `_train_worker`) | Die echte Schleife; `app/core/pipeline.py` ist Legacy |

Trainings-Parameter (aus `args.yaml`): `yolo26n.pt`, `imgsz 640`, `epochs` 30 (Warm-Start) bzw. 60
(erstes Modell / von Grund auf), `patience 100`, `batch 16`, `seed 0`, `deterministic true`,
`optimizer auto`, `fliplr 0.5`, `scale 0.5`, `translate 0.1`, `mosaic 1.0`, `close_mosaic 10`,
`cache false`. Produktiv wird mit `yolo_confidence` 0,75 (global, nicht pro Klasse) gefiltert.

### Was schon gut ist

- Split pro Video (kein Frame-Leck zwischen train und val/golden) und ein nie trainiertes Golden Set.
- Gate "neu gegen alt" auf demselben festen Set, inklusive AP50 pro Klasse und Klassen-Drop-Check.
- Auto-Labels dürfen nur nach train, nie nach val oder golden.
- Review-Priorität kombiniert Unsicherheit und Seltenheit; adaptive Stufen steuern Schwellen.
- Eval im frischen Subprozess (Deadlock-Schutz), Backups, History mit Dataset-Snapshot.

---

## 2. Befunde aus den echten Daten

| # | Beobachtung | Quelle |
|---|---|---|
| F1 | The Finals hat nur **10 Videos** (6 train / 2 val / 2 golden) bei 1733 Bildern. Ein Video stellt 473 von 1145 Train-Bildern (41 %). | `datasets/The Finals/video_splits.json` |
| F2 | Die letzten **3 Trainings** haben identische Daten, Seed und Ergebnis (mAP50 0,647). Zwei Läufe waren verschwendet. | `models/THE FINALS/training_history.json` |
| F3 | Golden Set (Finals): nur 2 Videos, bei seltenen Klassen 3–8 Boxen (Getting Revived 3, Steal Finished 5, Cashout Finished 8). Die AP-Werte dort sind Rauschen (Steal Finished AP50 0,25). | History, `per_class_ap50` |
| F4 | Train-Seltenheit: Getting Revived Progress 6 Boxen, Cashout Finished 15, Steal Finished 16. | Dataset-Analyse |
| F5 | BF6 wird auf **12 val-Bildern** bewertet (kein Golden Set) → mAP50 0,807 ist praktisch wertlos. Wardogs: 50 Golden-Bilder; die Ablehnung 0,958 → 0,944 liegt im Rauschen. | History |
| F6 | 60 Epochen von Basisgewichten (0,647) schlagen Warm-Start mit 30 Epochen (0,61). | History |
| F7 | 262 von 1145 Train-Bildern (23 %) haben leere Labels. Unklar, wie viele davon "vergessen" statt "echt leer" sind. | Dataset-Analyse |
| F8 | `label_source` ist nur bei Auto-Labels gesetzt; aktuell gibt es 0 Auto-Labels im Finals-Train. `model_version` in den Metadaten ist nur "v1"/"collect"/"bootstrap". | Metadaten |
| F9 | 13 `backup_*.pt` bei Finals ohne Bezug zu Läufen oder Metriken. | `models/The Finals/` |

Auflösung: Die Frames sind **2560×1440**. Beim Training mit `imgsz 640` werden sie also um den
Faktor 4 verkleinert. Boxgrößen (The Finals, train + val + golden, Median):

| Klasse | Box @2560×1440 (B×H) | Box @640 (B×H) |
|---|---|---|
| Kill | 388×132 | 97×33 |
| Hitmarker | 146×126 | 36×31 |
| Ingame Announcement | 309×118 | 77×29 |
| Stealing | 246×87 | 61×22 |
| Revive Progress | 325×87 | 81×22 |
| Death | 2545×95 | 636×24 |

Die Boxen sind bei 640 nicht winzig (kleinste Seite im 10-%-Perzentil 18–33 px), aber die
Höhe von 22–24 px bei Stealing, Revive Progress und Death ist knapp für HUD-Text. Das ist ein
plausibler Grund für Verwechslungen ähnlicher Klassen (z. B. Stealing/Steal Finished,
Revive/Revive Progress). Deshalb lohnt der Auflösungsvergleich in D5.

---

## 3. Änderungsvorschläge

### A. Active-Learning-Schleife (Auswahl der Bilder)

| ID | Prio | Aufw. | Vorschlag |
|---|---|---|---|
| A1 | P1 | M | **`ActiveLearningLoop` ersetzen.** Stub in `active_learning.py` und Legacy `core/pipeline.py` durch eine explizite Runden-Klasse ersetzen: Auswahl → Label → Training → Eval → Promotion, mit Round-ID, Label-Budget und Stop-Kriterium (z. B. "2 Runden ohne Golden-Gewinn"). Heute ist die Schleife im Server verteilt. |
| A2 | P1 | M | **Unbiased Audit-Sample gegen Selection Bias.** In den Stufen Aufbau/Reif/Stabil werden Frames ohne Erkennung **verworfen** (`auto_annotator.py`); genau dort liegen die False Negatives. Kandidaten stammen zudem aus Frames, in denen das Modell schon feuert. Pro Video eine zufällige Stichprobe (z. B. 5–10 %) aus "nichts erkannt" und "unter Schwelle" zur Review → Miss-Rate schätzbar, Hard Positives entstehen. |
| A3 | P1 | M | **Bessere Unsicherheitsmaße.** `review_priority` nutzt nur den Abstand der Konfidenz von der Mitte; YOLO-Konfidenz ist nicht kalibriert. Zusätzlich: Disagreement aktuelles gegen vorheriges Modell (`backup_*.pt` als Komitee), Stabilität unter leichten Augmentierungen, Klassen-Verwechslung (Top-1 gegen Top-2 in derselben Box). |
| A4 | P2 | M | **Diversität statt nur Unsicherheit.** Embeddings (Backbone oder Perceptual Hash) und Core-Set oder k-Means-Auswahl innerhalb der Kandidaten, damit nicht fast gleiche Frames gelabelt werden. |
| A5 | P1 | S | **Duplikat-Filter kann Positiv-Frames verwerfen.** `extract_frames` vergleicht 32×32-Graustufen des ganzen Frames (Schwelle 3,0). Ein HUD-Popup (Kill-Banner) ändert so wenig, dass Frames mit und ohne Event als Duplikat gelten. Vergleich pro Region oder über maximale Blockabweichung, oder höher aufgelöster Hash. Dazu Duplikat-Prüfung **über Videos und Splits hinweg**. |
| A6 | P2 | M | **Pro-Klasse-Strategie für seltene Klassen.** Gezielte Suche mit niedrigerer Konfidenz pro Klasse, Klassen-Defizit-Anzeige ("Ziel ≥ 50 Train-Boxen pro Klasse"). Prüfen, ob "Getting Revived Progress" und "Revive Progress" getrennte Klassen sein müssen. |
| A7 | P2 | S | **Per-Video-Limit und Diversitätsbudget.** Pro Video und Runde cappen; neue Videos bevorzugen (andere Maps, Tageszeit, HUD-Größe, Sprache, Patch-Stand). |
| A8 | P2 | M | **Pseudo-Label-Risiko steuern.** Auto-Accept prüft nur die schwächste *vorhandene* Box; Übersehenes wird als Hintergrund gelernt. Auto-Accept nur für Klassen mit gemessener hoher Präzision, Konsens aus aktuellem und vorherigem Modell, 5 % Stichprobenprüfung durch den Menschen. `label_source` immer setzen (`auto`, `human`, `human_corrected`) und die erzeugende Modell-ID speichern. |

### B. Label-Qualität (wichtigster Hebel für "sehr präzise")

| ID | Prio | Aufw. | Vorschlag |
|---|---|---|---|
| B1 | P1 | M | **Label-Error-Mining.** Skript lässt das aktuelle Modell über train, val und golden laufen und listet: hohe Konfidenz ohne GT-Box (fehlendes Label), GT-Box ohne Treffer (falsch oder ungenau), Klassen-Konflikte. Günstiger als neue Daten zu sammeln (siehe F7). |
| B2 | P1 | S | **Review-Diff speichern.** Beim Annotieren Modell-Vorlabel **und** finales Label ablegen. Der Diff liefert Live-Schätzungen für Precision und Recall pro Klasse und Hard Negatives (vom Menschen gelöschte Vorschläge). |
| B3 | P2 | S | **Labeling-Guide pro Spiel.** Pro Klasse: Wann zählt es, Box-Regeln (Rand, Textanteil, Mindestgröße). Reduziert Label-Streuung. |
| B4 | P2 | M | **Golden-Set unabhängig labeln.** Mit Modell-Vorlabels beschriftet misst es Übereinstimmung mit dem Modell. Mindestens einmal ohne Vorlabel nachprüfen, idealerweise Doppel-Review. |
| B5 | P3 | S | **Dataset-Validierung vor jedem Training.** Klassen-ID außerhalb der Liste, Koordinaten außerhalb 0–1, degenerierte Boxen, fehlende Label-Dateien, Bild ohne Gegenstück, doppelte Bilder (Hash), Überschneidung train/val/golden. |

### C. Evaluation und Modell-Freigabe

| ID | Prio | Aufw. | Vorschlag |
|---|---|---|---|
| C1 | P1 | M | **Gate mit statistischer Absicherung.** `MAX_OVERALL_DROP = 0.005` liegt weit unter dem Rauschen bei 285 bzw. 50 Bildern. Bootstrap-Konfidenzintervall (paired, gleiche Bilder/Videos) und Non-Inferiority. Vergleich gegen den **besten bisherigen Champion**, nicht nur gegen `current.pt`, sonst driftet die Qualität über viele Runden um je 0,005 ab. |
| C2 | P1 | S | **Fail-open umdrehen.** Bei fehlgeschlagener Bewertung wird das neue Modell heute **ohne Vergleich übernommen** (`trainer.py`, `_evaluate_candidate`). Besser: nicht übernehmen, Kandidat behalten, Fehler melden. Ausnahme: allererstes Modell. |
| C3 | P1 | M | **Realistische Metriken statt nur mAP50.** Das Golden Set ist positiv-angereichert (Event- und Uniform-Frames), produktiv sind fast alle Frames negativ. Zusätzlich: **False Positives pro Stunde** auf vollständig durchgesehenen Negativ-Abschnitten, **Event-Recall und -Precision auf Zeitebene** (wie der Cutter es nutzt), P/R/F1 pro Klasse bei der produktiven Schwelle, mAP50-95. |
| C4 | P1 | S | **Pro-Klasse-Schwellen kalibrieren.** Aus dem Golden Set pro Klasse die F1-optimale oder Precision-Ziel-Schwelle berechnen und mit dem Modell speichern (z. B. `current.json`), statt global 0,75. |
| C5 | P2 | M | **Golden-Set ausbauen und absichern.** ≥ ca. 30 Boxen pro Klasse, bevor die Klasse im Gate zählt (heute `MIN_CLASS_INSTANCES = 10`). Mehr verschiedene Videos. Golden-Manifest (Hash von Bildern und Labels) in die History, damit Änderungen automatisch erkannt werden statt per manueller Flag-Datei. Optionaler zweiter, selten genutzter Holdout ("Platinum") gegen Test-Set-Overfitting durch wiederholte Modellauswahl. |
| C6 | P2 | S | **Kleine Eval-Sets nicht als belastbar behandeln.** Bei val-Fallback oder < ca. 100 Bildern als "nicht verifiziert" markieren (BF6 12 Bilder, Wardogs 50). |
| C7 | P3 | S | **Mehr Artefakte aus der Eval.** `plots=False` in `_eval_worker.py`; Confusion Matrix und PR-Kurven pro Kandidat speichern, Liste der Top-Fehlerbilder für die nächste Review. |

### D. Training und Hyperparameter

| ID | Prio | Aufw. | Vorschlag |
|---|---|---|---|
| D1 | P1 | S | **Retrain nur bei Datenänderung.** Hash aus Bildern, Labels, Klassen und Hyperparametern mit dem letzten Lauf vergleichen; bei Gleichheit nicht trainieren (siehe F2). |
| D2 | P1 | M | **Trainingsstrategie vergleichen.** Warm-Start von `current.pt` mit 30 Epochen häuft Drift an; F6 zeigt, dass 60 Epochen von Basisgewichten besser waren. Standard: Basisgewichte, volle Daten, mehr Epochen; Warm-Start nur als schnelle Variante; Entscheidung immer per Golden (Champion-Challenger). |
| D3 | P1 | S | **Augmentierung an HUD-Daten anpassen.** `fliplr 0.5` spiegelt Text, Icons und Positionen, die in echten HUDs nie gespiegelt vorkommen → `0.0`. `scale 0.5` und `translate 0.1` sind für feste HUD-Positionen stark → z. B. `scale` 0,2–0,3 mit Gegencheck. `hsv_*` vorsichtig, wenn Farbe klassenrelevant ist. Optional HUD-spezifische Augmentierung (Kompression, Blur, leichte Helligkeit). |
| D4 | P2 | S | **Early Stopping.** `patience 100` bei 60 Epochen = kein Early Stopping. Besser z. B. `epochs 100`, `patience 20–30`. |
| D5 | P2 | M | **Modellgröße und Eingangsauflösung testen.** `yolo26n` ist das kleinste Modell; `s` (ggf. `m`) auf dem Golden Set vergleichen. Bei 2560×1440 → 640 (Faktor 4) schrumpft HUD-Text auf ca. 22–33 px Höhe, und bei 16:9 in 640×640 gehen ca. 44 % Padding verloren: `imgsz` 960 oder 1280 (bzw. `rect`) auf dem Golden Set vergleichen und die Inferenzzeit mitmessen. `imgsz` für Training, Eval und Produktion identisch halten und mit dem Modell speichern (`fast_scan.py` ruft `predict()` ohne `imgsz` auf).

**Umgesetzt (2026-12-02): Training mit `imgsz 1280`** (`TRAIN_IMGSZ` in `app/training/trainer.py`).
Ultralytics speichert `imgsz` im Checkpoint, `predict()` übernimmt ihn automatisch. Zusätzlich angepasst:
(1) Der GPU/Hybrid-Scan in `fast_scan.py` verkleinerte die Frames fest auf 640 px Breite und nutzt jetzt
die `imgsz` des Modells; (2) die Eval bewertet das bisherige Modell mit *seiner* Trainingsauflösung
(`NATIVE_IMGSZ`), damit der Wechsel 640 → 1280 den Vergleich nicht verfälscht. Noch offen: Vergleich
mit 960 und ein größeres Modell (`s`). |
| D6 | P2 | S | **Klassenungleichgewicht.** Oversampling seltener Klassen über eine Train-Liste (Datei mit wiederholten Bildpfaden); bei < 20 Beispielen zuerst mehr Daten sammeln. |
| D7 | P2 | S | **Explizite Werte statt `optimizer auto`** (`lr0`, `warmup_epochs` an Fine-Tuning anpassen); `cache="ram"` für schnellere Läufe. |
| D8 | P3 | M | **Multi-Seed.** Bei Entscheidungen zwischen Konfigurationen 2–3 Seeds fahren, um den Rauschpegel zu kennen. |
| D9 | P3 | M | **Hyperparameter-Suche** (`model.tune`) erst, wenn Daten und Gate stabil sind. |

### E. Tracking, Reproduzierbarkeit und Betrieb

| ID | Prio | Aufw. | Vorschlag |
|---|---|---|---|
| E1 | P1 | S | **Model-Registry.** Pro Lauf: Run-ID, Dataset-Hash, Golden-Hash, Git-Commit, Ultralytics-, Torch- und Python-Version, Hyperparameter, Metriken, Entscheidung. Echte Modell-ID statt "v1" in `model_version` (siehe F8, F9). |
| E2 | P2 | S | **Backups aufräumen** (letzte N plus alle früheren Champions) und Rollback als Funktion. |
| E3 | P2 | M | **Drift-Monitoring.** Pro neuem Video Detektionsrate und Konfidenzverteilung pro Klasse. Starke Abweichung (Patch, neue HUD-Skalierung, neue Auflösung) löst gezieltes Sammeln aus. |
| E4 | P3 | M | **Experiment-Tracking** (TensorBoard oder MLflow, lokal) für vergleichbare Verläufe über Runden und Spiele. |
| E5 | P3 | S | **Entscheidungslogik testbar halten.** Neue Regeln (C1, C2, D1) in `tests/test_split_and_eval.py` und `tests/test_trainer.py` abdecken. |

---

## 4. Empfohlene Reihenfolge

1. **Schnelle Wins:** C2, D1, D3, D4, A5, B2.
2. **Eval und Gate:** C1, C3, C4, C5, C6.
3. **Datenqualität:** B1, B4, B5, A2, A7.
4. **Auswahlstrategie und Training:** A1, A3, A4, D2, D5, D6.
5. **Betrieb:** E1–E4.

Begründung: Phase 1 spart sofort Rechenzeit und verhindert stille Fehlentscheidungen. Phase 2 macht
die Metriken belastbar, ohne die alle weiteren Verbesserungen nicht messbar sind. Phase 3 hebt die
Datenqualität, den größten Hebel für Präzision. Phase 4 verbessert, *welche* Daten gelabelt werden.
Phase 5 macht das System langfristig nachvollziehbar.

## 5. Entscheidungen, die du treffen musst

- Soll `core/pipeline.py` (Legacy) entfernt werden, wenn A1 umgesetzt ist?
- Wie viele Videos pro Spiel sind das realistische Ziel für Golden und Val (Empfehlung: Golden ≥ 5 Videos)?
- Wird das Golden Set einmalig ohne Modell-Vorlabels neu gelabelt (B4)? Das kostet Zeit, macht die Metrik aber unabhängig.
- Reicht Frame-Eval, oder soll Zeitebenen-Eval (C3) gebaut werden? Letzteres misst, was der Cutter wirklich braucht.
- Welche Trainingsstrategie wird Standard (D2) und wie viel Trainingszeit ist pro Runde akzeptabel?
