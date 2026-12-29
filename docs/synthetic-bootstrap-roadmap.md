# Roadmap: Synthetischer Kaltstart für neue Spiele

Idee: Bei einem neuen Spiel nur Beispiel-PNGs pro Klasse + Klassennamen angeben, daraus automatisch einen
Trainingsdatensatz erzeugen (Beispiele auf echte Hintergrund-Frames setzen, Labels entstehen automatisch)
und ein erstes Modell trainieren. Ziel: schneller ein nutzbares Modell, um bei neuen Spielen früh Content machen zu können.

## 1. Ergebnis des Machbarkeitstests (The Finals)

Gemessen auf dem **Golden Set** (266 echte Bilder, 12 Klassen, nie trainiert), mAP50 bei 1280 px.
Die Beispiel-PNGs sind Ausschnitte aus echten Labels (wie du sie als Screenshot-Ausschnitte liefern würdest).
Hintergründe sind 315 echte Frames ohne Event (entspricht den Bootstrap-Frames eines neuen Spiels).

| Modell | Trainingsdaten | mAP50 | Recall |
|---|---|---|---|
| `synth` | 2.000 synthetische Bilder, **3 PNGs/Klasse** | 0,27 | 0,27 |
| `synth10` | 2.000 synthetische Bilder, **10 PNGs/Klasse** | 0,31 | 0,28 |
| `real100` | nur **100 echte** gelabelte Bilder | 0,38 | 0,42 |
| `mix10_r30` | Synthetik (10 PNGs) + **30 echte** Bilder | 0,55 | 0,55 |
| `mix10` | Synthetik (10 PNGs) + **100 echte** Bilder | **0,71** | 0,61 |
| Referenz | aktuelles Modell (ca. 1.300 echte Bilder) | 0,82 | 0,83 |

Auf den eigenen synthetischen Validierungsbildern lag mAP50 bei 0,99. **Synthetische Kennzahlen sagen nichts über echte
Leistung aus**, nur ein echtes Prüfset zeigt sie.

Pro Klasse (AP50) für die Cutter-relevanten Klassen:

| Klasse | nur Synthetik (10 PNGs) | nur 100 echt | Synthetik + 100 echt | Referenz |
|---|---|---|---|---|
| Kill | 0,30 | 0,31 | **0,81** | 0,93 |
| Assist | 0,06 | 0,19 | **0,74** | 0,96 |
| Hitmarker | 0,00 | 0,52 | 0,67 | 0,92 |
| Revive | 0,00 | 0,05 | **0,56** | 0,88 |

## 2. Was daraus folgt

1. **Nur PNGs + Klassennamen reicht nicht.** Das reine Synthetik-Modell ist bei Kill, Assist, Hitmarker, Revive und Cashout
   praktisch blind. Mehr Beispiel-PNGs (3 -> 10) bringen kaum etwas (0,27 -> 0,31).
2. **Synthetik + wenige echte Bilder wirkt stark.** Mit denselben 100 echten Bildern steigt mAP50 von 0,38 auf 0,71.
   Mit nur 30 echten Bildern sind es 0,55, also immer noch deutlich mehr als 100 echte allein.
3. Stabile, kontrastreiche, textarme Elemente (Stealing, Getting-Revived-Progress, Death) funktionieren schon mit
   Synthetik allein. Elemente mit wechselndem Text/Animation (Kill, Assist, Hitmarker) brauchen echte Beispiele.
4. Das Modell ist **nach dem ersten echten Review-Durchgang** noch lange nicht fertig, der Abstand zur Referenz
   (0,71 vs. 0,82) schließt sich über die normale Active-Learning-Schleife.

Empfohlener Workflow für ein neues Spiel:
1. Spiel anlegen mit Videos (liefert die Hintergrund-Frames wie bisher).
2. Beispiel-PNGs pro Klasse ablegen (3-10 pro Klasse; Ausschnitte reichen, Transparenz ist nicht nötig).
3. **Ca. 30-100 echte Frames labeln** (nur diese; der Rest ist automatisch).
4. Synthetik erzeugen + Training -> erstes Modell (ca. 0,55-0,70 mAP50).
5. Mit dem Modell "Daten sammeln" (Vorlabels), korrigieren, nachtrainieren.

## 3. Grenzen und Vorsicht

- **Ein Lauf, ein Seed.** Differenzen von wenigen Punkten pro Klasse sind Rauschen. Seltene Klassen im Golden Set haben nur
  4-7 Instanzen (Getting Revived Progress, Cashout Finished, Steal Finished).
- Die Beispiel-PNGs stammen hier aus demselben Spiel-Material wie der Rest. Echte, von dir gelieferte Screenshot-Ausschnitte
  können sich stärker unterscheiden (Auflösung, Skalierung).
- Rechteckige Ausschnitte tragen ihren eigenen Hintergrund mit. Das Modell kann das als Abkürzung lernen. Freigestellte PNGs
  mit Transparenz sind besser, aber mehr Aufwand.
- Zufallspositionen: Das Modell lernt keine Positionslogik des HUDs (Hitmarker sitzt in der Bildmitte). Ein HUD-Positionsprior
  könnte Hitmarker und Kill-Banner verbessern.
- Die Hintergründe enthalten echte, ungelabelte HUD-Elemente (Label-Rauschen, wie bei den Bootstrap-Frames auch).

## 4. Offene Punkte für die Umsetzung im Tool

- **Synthetische Bilder dürfen nicht in `labeled_stats()`** (siehe `app/core/adaptive_thresholds.py`) einfließen, sonst springt
  ein neues Spiel sofort in die Stufe "Stabil". Sie brauchen eine getrennte Ablage bzw. Markierung.
- Das Training darf synthetische Bilder nur **zusätzlich** nutzen. Prüfset bleibt das echte Golden Set (bei einem neuen Spiel
  zunächst das echte Val-Set aus den gelabelten Bildern).
- UI: im "Spiel hinzufügen"-Dialog pro Klasse PNGs wählen, Button "Synthetik erzeugen + trainieren".
- Weitere Experimente: HUD-Positionsprior, freigestellte PNGs, mehr Variation (Farbe/Text), weitere Spiele
  (Battlefield 6, Wardogs), mehrere Seeds.

## 5. Code und Reproduktion

| Teil | Datei |
|---|---|
| PNGs laden / Ausschnitte erzeugen | `app/synthetic/assets.py` |
| Generator (Einsetzen, Labels, Negativbilder, Variation) | `app/synthetic/generator.py` |
| Experiment-Runner | `app/synthetic/feasibility.py` |
| Tests | `tests/test_synthetic_generator.py` |

Reproduktion (Python 3.14 mit CUDA-PyTorch, wie `Run_Highlight_Cutter.bat`); Ausgabe unter `experiments/` (nicht versioniert):

```
python -m app.synthetic.feasibility --game "The Finals" prepare
python -m app.synthetic.feasibility --game "The Finals" prepare-extra --assets-per-class 10
python -m app.synthetic.feasibility --game "The Finals" prepare-mix --assets-per-class 10 --real-subset 30
python -m app.synthetic.feasibility --game "The Finals" train mix10 --epochs 30
python -m app.synthetic.feasibility --game "The Finals" eval mix10
python -m app.synthetic.feasibility --game "The Finals" report
```

Laufzeiten auf der RTX 5070 Ti (yolo26n, 1280 px): Generierung von 2.000 Bildern wenige Minuten, Training 30 Epochen ca. 17 Minuten,
Training auf 100 echten Bildern (100 Epochen) ca. 10 Minuten.
