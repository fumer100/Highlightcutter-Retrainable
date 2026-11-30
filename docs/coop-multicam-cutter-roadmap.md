# Roadmap: COOP-Multicam-Cutter (mehrere Perspektiven -> ein Schnitt)

Ziel: Eine neue Cutter-Einstellung, bei der 2 bis n Videos (= Perspektiven
desselben Coop-Matches) ausgewaehlt werden. Anhand der YOLO-Erkennungen (und
optional Audio) soll das Match so geschnitten werden, dass die gezeigte
Perspektive automatisch dahin wechselt, wo gerade am meisten "Action"
passiert.

Dieses Dokument ist die Entscheidungs- und Brainstorming-Grundlage, **kein**
Implementierungsplan mit Code. Es haelt fest, was bereits entschieden ist,
was vorgeschlagen aber noch offen ist, und wo das spaeter im Code andocken
wuerde.

**Status: Implementierung hat begonnen** (Entscheidung #20). Die
Sync-Marker-/Death-Screen-Klassennamen pro Spiel werden spaeter nachgereicht,
der Code arbeitet aber bereits generisch damit.

**Director-Regelwerk v2** (Runde 4, Entscheidungen #26-#32, siehe Abschnitt
4.6): Reaktion auf Zuschauer-Feedback "wechselt teilweise zu schnell zwischen
den Perspektiven". Ersetzt das Gleitfenster-Signal (3.3) und den
Anker-Idle-Bonus (3.2). Die Pflicht-Ereignis-Regel R5 ist **VORLAEUFIG**
(Entscheidung #30) und muss noch ausprobiert werden.

---

## 1. Problemzerlegung

Das Gesamtproblem zerfaellt in vier Teilprobleme:

1. **Synchronisation** - alle N Videos auf eine gemeinsame Zeitachse bringen
2. **Signal-Extraktion pro Perspektive** - "wie viel Action passiert hier
   gerade" als Signal ueber die Zeit
3. **Director-Algorithmus** - pro Zeitpunkt entscheiden, welche Perspektive
   gezeigt wird
4. **Segment-Postprocessing & Export** - aus der Entscheidungsfolge eine
   schnittbare/exportierbare Clip-Liste machen

---

## 2. Getroffene Entscheidungen

| # | Entscheidung | Status |
|---|---|---|
| 1 | Synchronisation primaer ueber eine **pro Spiel fest hinterlegte YOLO-Klasse**, die als Sync-Marker dient (statt/zusaetzlich zu Audio-Cross-Correlation) | ✅ entschieden |
| 2 | Zusaetzlich: **manuelle MM:SS-Eingabe pro Perspektive** als Sync-Punkt moeglich (Override/Fallback, falls Auto-Erkennung fehlt oder falsch liegt) | ✅ entschieden |
| 3 | Sync-Modus ist **pro Perspektive individuell** waehlbar (nicht ein globaler Modus fuer alle - man kann z.B. 3x Auto + 1x manuell mischen) | ✅ entschieden |
| 4 | **Erste Perspektive = Anker-Spur.** Ihre native Zeitachse ist die globale Zeitachse (Offset immer 0); alle anderen Perspektiven werden relativ zu ihr verschoben | ✅ entschieden |
| 5 | Der Sync-Marker wird **pro Spiel-Profil persistiert** (analog zu `event_classes` in `config/games.json`/`config/games.py`), nicht jedes Mal manuell neu ausgewaehlt | ✅ entschieden |
| 6 | Vor dem Uebernehmen der berechneten Offsets gibt es eine **visuelle Bestaetigung** (Thumbnail-Vorschau am erkannten/eingegebenen Sync-Zeitpunkt pro Perspektive), nicht blindes Vertrauen in die Automatik | ✅ entschieden |
| 7 | Bei mehreren gefundenen Vorkommen der Sync-Klasse: Nutzer **klickt das richtige Vorkommen per Thumbnail an**, statt eine Index-Zahl zu raten/einzutippen | ✅ entschieden (Verfeinerung von #6) |
| 8 | Umsetzung/Code wurde zunaechst zurueckgestellt - **ueberholt durch #20** (Code wird jetzt geschrieben) | ⚠️ ueberholt |
| 9 | Director-Algorithmus: direkt **Dynamische Programmierung/Viterbi** (keine Greedy+Hysterese-Zwischenstufe als MVP) | ✅ entschieden |
| 10 | Tie-Break-Regel "bei Gleichstand immer Anker" gilt **nur** als deterministischer Tie-Breaker bei echtem numerischem Gleichstand im DP-Backtracking. Das Idle/Flaute-Verhalten (keine Perspektive hat Action) wird **separat** ueber einen leichten Anker-Bonus/asymmetrische Switch-Penalty geloest, damit es bei jeder Flaute NICHT staendig zurueck zum Anker springt | ✅ entschieden |
| 11 | Death-Screen-Klasse bekommt eine **weiche, sehr negative Gewichtung** (kein hartes Veto - wird nur gezeigt, wenn wirklich nichts Besseres da ist) | ✅ entschieden |
| 12 | Unterdrueckung der Death-Screen-Perspektive ist **zustandsbasiert**: solange das Death-Screen-Event (wiederkehrend) erkannt wird, bleibt die Perspektive gesperrt; erst wenn es **3 Sekunden lang nicht mehr** erkannt wurde, gilt die Perspektive wieder als verfuegbar (keine feste Pre/Post-Puffer-Fensterlaenge, sondern eine fortlaufende Anwesenheits-Abfrage) | ✅ entschieden | *FRAGW{RDIG}*
| 13 | Event-Ranking pro Spiel als **direkte numerische Gewichte** (kein Drag-and-Drop/ordinales Ranking - zumindest vorerst) | ✅ entschieden |
| 14 | Die Gewichte werden **pro Spiel im Spiel-Profil kalibriert und persistiert** (analog zur bestehenden `games.json`-Struktur, z.B. neben `event_classes`) | ✅ entschieden |
| 15 | Die als Death-Screen ausgewaehlte Klasse wird **automatisch aus der normalen Ranking-Liste ausgeschlossen** (keine doppelte/widerspruechliche Konfiguration derselben Klasse) | ✅ entschieden |
| 16 | YOLO-Konfidenz wird **vorerst nicht** in das Gewicht eingerechnet (nur das Rank-Gewicht zaehlt) - als moegliche spaetere Verfeinerung im Hinterkopf behalten | ✅ entschieden |
| 17 | Bei mehreren gleichzeitig aktiven Klassen im selben Zeitpunkt: **Maximum** der Gewichte (nicht Summe) fuer diesen Zeitpunkt; ueber die Zeit hinweg werden die Werte **summiert/aufintegriert** | ✅ entschieden |

---

## 3. Director-Algorithmus: Funktionsweise im Detail

Dieser Abschnitt haelt fest, WIE die Entscheidungen #9-17 oben konkret
zusammenspielen (Begruendung/Mechanik, kein Code).

> **Hinweis (Runde 4):** Teile dieses Abschnitts sind durch das
> Director-Regelwerk v2 (Abschnitt 4.6) ueberholt: das Gleitfenster-Signal
> aus 3.3 (ersetzt durch R1/R2), der Anker-Idle-Bonus aus 3.2 (ersetzt durch
> R6) und die Zielfunktion aus 3.1 (jetzt in Punkt-Sekunden, mit
> Mindestdauer R4 und erzwungenen Bins R5/R6). Der Text bleibt als
> Entscheidungshistorie stehen; ueberholte Stellen sind markiert.

### 3.1 Grundprinzip (DP/Viterbi)

Globale Optimierung ueber die gesamte Matchdauer, maximiert:

```
Σ_t score[p(t)][t]  -  switch_penalty * Anzahl(p(t) != p(t-1))
```

`score[p][t]` ist das kontinuierliche, gewichtete Action-Signal der
Perspektive `p` im Zeit-Bin `t` (siehe Abschnitt 3.3). `switch_penalty`
ist der einzige "Regie-Stil"-Regler (ruhiger vs. schneller Schnitt).

### 3.2 Zwei getrennte Mechanismen statt einem "Gleichstand"-Fall

Wichtige Klarstellung aus dem Brainstorming: "Bei Gleichstand -> Anker" darf
NICHT bedeuten, dass bei jeder Flaute (alle Scores ~0) sofort zurueck zum
Anker gesprungen wird - das wuerde beim ruhigen Schneiden genau dagegen
arbeiten, wofuer `switch_penalty` da ist. Deshalb zwei getrennte Mechanismen:

1. **Idle/Flaute-Verhalten**: ueber einen leichten konstanten Bonus auf den
   Anker-Score in jedem Bin bzw. eine asymmetrische Switch-Penalty
   (Wechsel *zum* Anker guenstiger als Wechsel *weg vom* Anker). Dadurch
   bleibt die DP waehrend einer Flaute einfach da, wo sie ist, und driftet
   nur bei neuer Gelegenheit zurueck zum Anker - nicht bei jedem Tick.
2. **Echter numerischer Gleichstand** (z.B. zwei Perspektiven haben exakt
   denselben kumulierten Pfad-Wert im DP-Backtracking, reines
   Determinismus-/Reproduzierbarkeits-Thema): hier greift die Regel "nimm
   die Anker-Perspektive" als Tie-Breaker im `argmax`.

**⚠️ UEBERHOLT durch R6 (Entscheidung #31) - `anchor_idle_bonus` existiert
nicht mehr.** Historie:
**Bei der Implementierung bestaetigte Besonderheit (wichtig fuers Tuning):**
Weil die DP global optimiert, kann sie waehrend einer Flaute UNMITTELBAR VOR
einem Action-Burst auf einer anderen Perspektive rueckwirkend "bei der
anderen Perspektive bleiben" waehlen (0 Wechsel-Kosten, kein Nachteil
gegenueber dem Anker) statt vorher zum Anker zu wechseln. Damit
`anchor_idle_bonus` so eine Flaute trotzdem zugunsten des Ankers entscheidet,
muss der ueber die Flaute-Dauer aufsummierte Bonus GROESSER sein als die
Summe der Wechsel-Kosten fuer Hin- und Zurueck-Wechsel (`2 * switch_penalty`,
nicht nur einmal) - sonst bleibt die DP mathematisch korrekt auf der anderen
Perspektive "haengen". Mit den Standardwerten (`coop_anchor_idle_bonus=0.01`,
`coop_switch_penalty=5.0`) braucht es dafuer eine Flaute von > 1000 Bins
(bei 0.25s/Bin: > 250s) - fuer kuerzere Flauten vor einem Burst bleibt die
andere Perspektive durchgehend sichtbar. Verifiziert in
`tests/test_coop_director.py` (`test_anchor_idle_bonus_eventually_wins_back_long_quiet_tail`)
und `tests/test_coop_multicam.py`.

Zusaetzlich weiterhin noetig (aus der Anker-Entscheidung #4):
- **Start-Default auf Anker**, solange noch kein Action-Trigger aufgetreten
  ist.
- **Verfuegbarkeitsfenster pro Perspektive**: eine Perspektive darf nie fuer
  Zeitraeume ausgewaehlt werden, in denen sie (nach Offset-Umrechnung) gar
  keine Aufnahme hat (zu frueh geendet / zu spaet gestartet).

### 3.3 Event-Ranking -> Action-Signal

**⚠️ Das Gleitfenster-Aufsummieren ist UEBERHOLT durch R1/R2 (Entscheidung
#26/#27)** - es zaehlte jedes YOLO-Einzelbild, wodurch der Wert von fps,
Abtastrate und Anzeigedauer eines HUD-Symbols abhing. Die Tabelle
`Klasse -> Gewicht` und die Maximum-Regel (#17) gelten weiterhin.

Pro Spiel gibt es eine Tabelle `Klasse -> numerisches Gewicht` (direkte
Zahlen, siehe #13/#14), gepflegt im Spiel-Profil. Das kontinuierliche
Action-Signal `score_i(t)` einer Perspektive baut sich daraus auf:

- Pro Zeitpunkt: **Maximum** der Gewichte aller dort gleichzeitig aktiven
  Klassen (ein Moment ist ein Moment, nicht doppelt wertvoll nur weil zwei
  Klassen gleichzeitig feuern) - Entscheidung #17.
- Ueber die Zeit: diese Werte werden **summiert/aufintegriert** (ueber ein
  gleitendes Fenster bzw. den gesamten Cluster-Verlauf) - das ersetzt die
  bisherige separate "Cluster-Groessen-Bonus"-Formel aus Phase C, weil
  mehrere gewichtete Events in einem Fenster jetzt von selbst einen hoeheren
  Score ergeben.
- YOLO-Konfidenz fliesst **nicht** als Multiplikator ein (#16) - bewusst
  einfach gehalten fuer die erste Version, aber als spaetere Verfeinerung
  vorgemerkt.

### 3.4 Death-Screen-Sonderbehandlung

- Eine pro Spiel ausgewaehlte Klasse gilt als Death-Screen-Marker und ist
  **nicht** Teil der normalen Ranking-Tabelle (#15).
- Solange diese Klasse (wiederkehrend) erkannt wird, bekommt die
  betroffene Perspektive eine sehr stark negative Gewichtung (weiche
  Sperre, kein hartes Veto - #11) und wird nur gezeigt, wenn alle
  Alternativen noch schlechter/inaktiv sind.
- Die Sperre ist **zustandsbasiert**, nicht fensterbasiert: sie bleibt
  aktiv, solange das Event wiederkehrend auftritt, und wird erst **3
  Sekunden nach der letzten Erkennung** wieder aufgehoben (#12).

---

## 4. Weitere Entscheidungen (Runde 3)

| # | Entscheidung | Status |
|---|---|---|
| 18 | Drift-Korrektur (Offset+Scale per Regression) wird **vorerst nicht umgesetzt** (reiner konstanter Offset reicht fuer jetzt) - als spaetere Erweiterung vorgemerkt, falls bei langen Matches sichtbarer Drift auftritt | ✅ entschieden (zurueckgestellt) |
| 19 | Export-Zielformat: **FCPXML**, und zwar nach Moeglichkeit mit **einer eigenen Videospur pro Perspektive** (siehe 4.1 fuer die genaue Spur-Architektur) | ✅ entschieden |
| 20 | Reihenfolge: **Code wird jetzt geschrieben**, obwohl noch keinem Spiel eine Sync-Marker- oder Death-Screen-Klasse hinterlegt ist - diese Klassennamen werden **spaeter nachgereicht** (die Felder/Funktionen muessen also generisch mit beliebigen Klassennamen arbeiten, ohne dass sie beim Implementieren schon bekannt sind) | ✅ entschieden |
| 21 | Zusaetzlich zur FCPXML wird ein **Entscheidungs-Log** (Textdatei) geschrieben, das pro Segment erklaert: ausloesende YOLO-Klasse(n) + Gewicht + Anzahl, Score-Vergleich zur naechstbesten Alternative, und Ausnahmefaelle (Death-Screen/Leerlauf-Anker-Default/Nichtverfuegbarkeit) | ✅ entschieden |
| 22 | Dritter Sync-Modus **`audio_correlation`**: Offset per Kreuzkorrelation der Lautstaerke-HUELLKURVE (RMS, nicht absolute dB-Werte) zwischen Anker und jeder anderen Perspektive - braucht keine trainierte YOLO-Klasse, funktioniert spielunabhaengig (siehe 4.3 fuer die Mechanik) | ✅ entschieden |
| 23 | Die Korrelation laeuft nur auf einem **kurzen Kalibrierungsfenster am Anfang** jeder Aufnahme (nicht ueber das ganze Match) - billiger und eindeutiger, besonders wenn bewusst ein gemeinsames Audio-Ereignis provoziert wird (z.B. "Ich starte jetzt die Aufnahme" sagen). Bei niedriger Konfidenz automatischer Retry mit groesserem Fenster, danach Fehler (Fallback: manuell/YOLO-Klasse) | ✅ entschieden |
| 24 | UI: Die Anker-Zeile selbst kann `audio_correlation` nicht als Zustand haben (sie ist die Referenz), bekommt stattdessen eine **Sammel-Aktion im eigenen Dropdown** ("🎧 Audio-Kalibrierung fuer alle anderen uebernehmen") - einmal am Anker gewaehlt, wird direkt bei **allen anderen** Perspektiven-Zeilen Audio-Kalibrierung eingestellt, statt es Zeile fuer Zeile einzeln umzustellen. Die Anker-Zeile selbst springt danach visuell zurueck auf "Auto" (ihr echter, aber ungenutzter Default) | ✅ entschieden |
| 25 | **Debug-Option** (pro Export-Lauf, keine Dauereinstellung): blendet "Segment #001 - \<Perspektive\>" oben mittig als eigene, editierbare Titel-Spur in die FCPXML ein - zum visuellen Abgleich mit dem Entscheidungs-Log, ohne dieses separat oeffnen zu muessen (siehe 4.4 fuer die Mechanik) | ✅ entschieden |

### 4.1 FCPXML-Spur-Architektur (Verfeinerung von #19)

Eine echte natives FCPXML-"Multicam-Clip"-Element (`<mc-clip>`) von Hand zu
erzeugen ist fehleranfaellig und Resolve-Versions-abhaengig. Stattdessen
geplante, robustere Struktur mit normalen `asset-clip`-Elementen:

- **N untere Videospuren** (eine pro Perspektive): jede enthaelt die
  **komplette synchronisierte Rohaufnahme** dieser Perspektive ueber die
  gesamte Matchdauer (mit dem berechneten Offset positioniert). So liegen
  alle Perspektiven exakt synchron uebereinander und sind in Resolve per
  Spur-Umschaltung frei manuell austauschbar.
- **1 obere Videospur**: der tatsaechliche **Auto-Schnitt-Vorschlag** des
  Director-Algorithmus - pro Segment ein `asset-clip`, der auf die jeweils
  gewaehlte Perspektive zeigt. Das ist die Spur, die beim Rendern/Abspielen
  sichtbar ist; will man an einer Stelle manuell umschneiden, macht man das
  obere Segment durchsichtig/loescht es, und die passende untere Spur scheint
  durch.

Damit bleibt die Erzeugung bei den bereits vorhandenen, robusten
`asset-clip`-Bausteinen aus `build_fcpxml()` - nur auf mehrere Spuren/Assets
verteilt statt einer.

### 4.2 Entscheidungs-Log (Verfeinerung von #21)

Neben der `.fcpxml` wird eine `..._decision_log.txt` geschrieben (gleicher
Dateiname-Stamm, analog zu den `_log.txt`/`_final_timeline.txt`-Sidecar-
Dateien des klassischen Single-Video-Flows). Pro Segment (= Perspektivwechsel-
Abschnitt) steht darin:

- Zeitraum (global) + gezeigte Perspektive
- **Ausloeser**: welche gewichteten YOLO-Klassen im Segment auf der
  gezeigten Perspektive erkannt wurden, inkl. Gewicht und Haeufigkeit
- **Peak-Score** der gezeigten Perspektive im Segment
- **Naechstbeste Alternative** am Segment-Start (Perspektive + Score) - macht
  nachvollziehbar, wie knapp/eindeutig die Entscheidung war
- **Ausnahmefaelle**: Leerlauf/Anker-Default (kein nennenswerter Score
  irgendwo), Death-Screen auf der gezeigten Perspektive selbst (trotzdem
  gezeigt, weiche Abwertung statt hartem Veto), Death-Screen auf einer
  ANDEREN Perspektive (erklaert, warum dorthin nicht gewechselt wurde),
  Nichtverfuegbarkeit einer anderen Perspektive

Technisch: `coop_director.explain_segments()` (reine, testbare Funktion)
baut die strukturierten Daten, `coop_multicam.format_decision_log()` formatiert
sie zu Text, `export_coop_multicam_fcpxml()` schreibt die Datei.

### 4.3 Audio-Kalibrierung (Verfeinerung von #22/#23)

Dritter Sync-Modus `sync_mode="audio_correlation"` - braucht keine
trainierte YOLO-Klasse, funktioniert fuer jedes Spiel sofort:

- Statt absoluter dB-Werte (die je nach Mikro/Spiel-Lautstaerke-Einstellung
  pro Aufnahme unterschiedlich sind) wird nur die **Form/Huellkurve** des
  Lautstaerkeverlaufs (RMS) verglichen - z-normalisiert, damit nur die
  Form zaehlt, nicht der Pegel.
- Es wird NUR ein **kurzes Kalibrierungsfenster am Anfang** jeder Aufnahme
  geladen (Default 45s), nicht das ganze Match - schneller und vor allem
  eindeutiger (keine Gefahr, irgendwo mitten im langen Match einen
  aehnlich klingenden, aber falschen Moment zu finden).
- Funktioniert am besten mit einem **bewussten gemeinsamen Audio-Ereignis**
  kurz nach Aufnahmestart (z.B. ein Spieler sagt "Ich starte jetzt die
  Aufnahme") - das ist eine Aufnahme-Konvention, keine Code-Anforderung.
- **Konfidenz-Check**: wie eindeutig sich der gefundene Korrelations-Peak
  von der naechstbesten Alternative abhebt (0-1). Bei niedriger Konfidenz
  automatischer Retry mit einem groesseren Fenster (Default 90s); wenn
  auch das unsicher bleibt, wird ein klarer Fehler geworfen statt einen
  unsicheren Treffer stillschweigend zu uebernehmen - dann muss die
  Perspektive stattdessen manuell oder per YOLO-Sync-Klasse synchronisiert
  werden.
- Die Anker-Perspektive kann NICHT per `audio_correlation` synchronisiert
  werden (es gibt nichts, wogegen man sie korrelieren wuerde - sie ist die
  Referenz).
- **Wenn ALLE anderen Perspektiven per `audio_correlation` synchronisiert
  werden**, braucht die Anker-Perspektive selbst **keine** Sync-Klasse und
  **keinen** manuellen Zeitstempel - ihr eigener Sync-Zeitpunkt wird nur
  berechnet (und damit nur dann gebraucht/validiert), wenn mindestens eine
  andere Perspektive per `yolo_class`/`manual_timecode` synchronisiert wird.
  Default-Einstellungen am Anker reichen also, solange ausschliesslich
  Audio-Kalibrierung genutzt wird.
- **UI-Komfort (#24)**: statt das bei jeder Perspektive einzeln umzustellen,
  gibt es am Anker eine Sammel-Aktion ("🎧 Audio-Kalibrierung fuer alle
  anderen uebernehmen"), die alle anderen Zeilen auf einen Schlag umstellt.

Technisch: `app/cutter/coop_audio_sync.py` (eigenes Modul mit
numpy/librosa-Abhaengigkeit, damit `coop_sync.py` weiterhin leichtgewichtig
bleibt) - `load_calibration_rms()`, `find_best_lag()` (z-normalisierte
Kreuzkorrelation + Konfidenz), `compute_audio_correlation_offset()`
(Retry-Logik). `coop_sync.compute_perspective_offsets()` bekommt dafuer
einen injizierten `audio_correlation_resolver`-Callback, damit die
Audio-/Video-Abhaengigkeit nicht in das sonst dependency-freie
`coop_sync.py` wandert; der Anker-Sync-Zeitpunkt wird dabei bewusst nur
LAZY berechnet (siehe Punkt oben).

### 4.4 Debug-Segment-Titel (Verfeinerung von #25)

Pro Export-Lauf zuschaltbare Debug-Option (keine Dauereinstellung, siehe
`Config.coop_debug_segment_titles` / Checkbox im Export-Panel):

- Fuer jedes Segment der Auto-Schnitt-Spur wird "Segment #001 - \<Perspektive\>"
  (gleiche Nummerierung wie im Entscheidungs-Log) **oben mittig** als
  Text-Overlay eingeblendet - direkter visueller Abgleich beim
  Durchscrubben der Timeline in Resolve, ohne staendig in die
  `_decision_log.txt` wechseln zu muessen.
- Technisch als **eigener `<title>`-Clip, verschachtelt als Kind-Element
  im jeweiligen Director-`asset-clip`** umgesetzt (lane="1" relativ zu
  diesem Clip), NICHT als Marker und NICHT als eigenstaendiges
  Geschwister-Element direkt am Timeline-Gap - Marker waeren in Resolve nur
  ein Tooltip/Label im Timeline-Track, keine sichtbare Einblendung im Bild.
  **Bugfix (erste Version zeigte den Titel nur als Timeline-Eintrag, aber
  nicht im Bild):** Ein als Geschwister am gemeinsamen Timeline-`<gap>`
  haengender `<title>` (gleiches Lane-Muster wie die Perspektiven-/
  Director-Video-Spuren) wird von Resolve als eigener Clip im Track
  angezeigt, aber offenbar nicht zuverlaessig ueber dem darunterliegenden
  Video compositet. Die Referenzimplementierung
  (`hermann-ndamen/resolve-captions-fcpxml`) verschachtelt Titel stattdessen
  immer als Kind-Element DES Video-Clips, den sie ueberlagern sollen - das
  ist jetzt uebernommen.
- FCPXML-`<title>`-Elemente referenzieren das Apple-Motion-"Basic
  Title"-Effekt-UID. **DaVinci Resolve erkennt dieses UID speziell und
  bildet es auf seinen eigenen Text+-Generator ab**, obwohl das native
  Apple-Motion-Template selbst in Resolve gar nicht existiert - verifiziert
  anhand eines echten, oeffentlichen Projekts
  (`hermann-ndamen/resolve-captions-fcpxml`), das genau diesen Mechanismus
  fuer Resolve-Untertitel nutzt. Dadurch bleibt der Titel-Text in Resolve
  **editierbar** (kein eingebranntes Bild).
- Das `format`-Resource-Element bekommt zusaetzlich `colorSpace="1-1-1
  (Rec. 709)"` (wie im Referenzprojekt) - fehlende Farbraum-Angabe war ein
  weiterer moeglicher Grund, warum generierte Text+-Inhalte in Resolve
  nicht sichtbar gerendert werden.
- Positionierung ueber `<adjust-transform position="x y">` - "oben mittig"
  = `x=0`, `y=42`. **Bugfix #2 (Titel nach Bugfix #1 immer noch nicht im
  Bild sichtbar - Resolve-Inspector zeigte eine absurd grosse Y-Position wie
  "8712.000"):** `<adjust-transform>`-`position`-Werte sind laut Apples
  eigener FCPXML-Referenzdokumentation **NICHT in Pixeln**, sondern in
  **Prozent der Original-Frame-Hoehe** angegeben (Beispiel aus der Apple-Doku:
  bei 1080px Frame-Hoehe verschiebt `position="0 10"` um 108px = 10% von
  1080). Der urspruengliche Code schrieb faelschlich einen Pixelwert
  (`round(Bildhoehe * 0.42)`), der dann als "42 * Bildhoehe Prozent"
  interpretiert wurde und den Titel weit ausserhalb des sichtbaren Bildes
  platzierte (bei 1440px Quellhoehe z.B. exakt die vom Nutzer beobachteten
  8712px: `round(1440*0.42)=605`, `605% von 1440px = 8712px`). Da die
  Zielposition ohnehin "42% der Frame-Hoehe nach oben von der Bildmitte"
  sein sollte, ist der korrekte Wert einfach die Konstante `42` - unabhaengig
  von der tatsaechlichen Aufloesung, keine Multiplikation mit der Bildhoehe
  noetig.
- Jede Titel-`<text-style-def>` bekommt eine **eindeutige ID pro Segment**
  (nicht wiederverwendet) - mehrere Titel mit identischer Style-ID koennten
  sich beim Parsen gegenseitig stoeren.
- **Inhalt (Verfeinerung):** Der Titel zeigt nicht nur die kurze
  "Segment #001 - Perspektive"-Beschriftung, sondern den **kompletten
  Entscheidungs-Log-Eintrag** dieses Segments (Zeitraum, Ausloeser-Klassen+
  Gewichte, Peak-Score, naechstbeste Alternative, Ausnahmefaelle wie
  Leerlauf/Death-Screen/Nichtverfuegbarkeit) - exakt dasselbe Format wie in
  der `_decision_log.txt`, damit man beim Durchscrubben in Resolve nicht
  staendig zwischen Video und Log-Datei wechseln muss. Die kurze
  "Segment #001 - Perspektive"-Variante bleibt der FCPXML-`name` (Clip-Label
  in der Timeline-Spur), der ausfuehrliche Text ist der tatsaechliche
  Bild-Inhalt. Fuer den mehrzeiligen Log-Text wird links-ausgerichteter,
  kleinerer Text (`fontSize=26`, `alignment=left`, Position `y=10` statt
  `y=42`) verwendet, damit mehr Zeilen lesbar ins Bild passen - der kurze
  Fallback (ohne `debug_segment_texts`) bleibt bei grosser, mittig-oben
  zentrierter Schrift (`fontSize=48`, `alignment=center`, `y=42`).
  Technisch: `coop_multicam._segment_explanation_lines()` baut die
  Zeilen EINMAL und wird sowohl von `format_decision_log()` (Datei) als
  auch von `build_debug_title_texts()` (Video-Overlay) verwendet, damit
  beide garantiert denselben Inhalt zeigen.

Technisch: `fcpxml_exporter.build_fcpxml_multicam(..., debug_segment_titles,
debug_segment_texts)`, verdrahtet ueber `Config.coop_debug_segment_titles`,
`coop_multicam.build_debug_title_texts()` und `export_coop_multicam_fcpxml()`.

### 4.5 Weitere Brainstorming-Ideen (nicht priorisiert)

- Killer- vs. Opfer-Perspektive bevorzugen (falls beide denselben Kill
  getrennt triggern)
- Sprachreaktionen (Whisper-Transkript) als Tie-Breaker bei knappen Scores
- Globales LLM-Nachscoring ueber die fertige Multicam-Timeline (nicht nur
  pro Clip)

### 4.6 Director-Regelwerk v2 (Runde 4, Zuschauer-Feedback "zu schnelle Wechsel")

**Ursache des Feedbacks:** Das alte Signal summierte jedes YOLO-Einzelbild
in einem ±1s-Fenster (12 Abtastungen/s bei 60 fps). Ein einzelner Hitmarker
brachte so ~24 Punkte, ein Hin- und Rueckwechsel kostete nur 2 x 5 = 10 -
schon ein Hitmarker auf einer anderen Perspektive loeste Wechsel aus. Eine
Mindestdauer pro Einstellung gab es nicht.

| # | Entscheidung | Status |
|---|---|---|
| 26 | **R1 - Ereignisse statt Einzelbilder:** Erkennungen derselben Klasse mit <= 0.5s Luecke = EIN Ereignis (Zeitpunkt = erste Erkennung). Klassen, die innerhalb von 0.5s starten = EIN Moment mit dem hoechsten Gewicht (#17). Folge: Dauerfeuer mit durchgehenden Hitmarkern zaehlt als ein Hitmarker; zwei Kills mit durchgehend sichtbarem Symbol sieht YOLO als einen | ✅ entschieden |
| 27 | **R2 - Wertverlauf:** ein Moment mit Gewicht w zaehlt konstant w in [Zeitpunkt - Vorlauf, Zeitpunkt + Nachlauf]. Vorlauf **2s nur fuer hoch bewertete Momente (w >= 7)**, sonst 0s; Nachlauf 2s fuer alle. Ueberlappende Momente derselben Perspektive werden addiert | ✅ entschieden |
| 28 | **R3 - Wechselkosten in Punkt-Sekunden** (Wert x Dauer), Standard **10**: ein Kill (9 x 4s = 36) lohnt einen Wechsel, ein Hitmarker (1 x 2s = 2) nicht | ✅ entschieden |
| 29 | **R4 - Mindestdauer 4s:** in den ersten 4s einer Einstellung ist ein Wechsel zu q nur erlaubt, wenn **Wert(q) im aktuellen Moment >= Startwert der laufenden Einstellung** (Wert der aktuellen Perspektive im ersten Zeitschritt der Einstellung - z.B. 9 bei einem Kill inkl. Vorlauf). Die Startwert-Variante wurde bewusst statt "aktueller Wert der aktuellen Perspektive" gewaehlt | ✅ entschieden |
| 30 | **R5 - Pflicht-Ereignisse:** **jedes** hoch bewertete Ereignis (w >= Schwelle) MUSS in [Zeitpunkt - 2s, Zeitpunkt + 1s] gezeigt werden (Option b), hat Vorrang vor R4/R6. Konflikte: Bereiche verschiedener Perspektiven werden bei max(spaeter - 2s, frueher + 1s) geteilt; bei < 1.5s Abstand ist nur das hoeher gewichtete Pflicht (Gleichstand: das fruehere). **Die Schwelle (Standard 7) ist im COOP-Export-Panel per Regler pro Lauf verschiebbar** | ⚠️ **VORLAEUFIG** - muss ausprobiert/ueberdacht werden |
| 31 | **R6 - Rueckkehr zum Anker:** Flaute (alle verfuegbaren Perspektiven Wert <= 0) von >= 8s -> nach 2s fest auf den Anker (Anker-Einstellung damit >= 6s). Vor der ersten Action sofort Anker. Ersetzt den wirkungslosen `anchor_idle_bonus` (3.2) | ✅ entschieden |
| 32 | **R7 - Kennzahlen** pro Export im Entscheidungs-Log und im Live-Log: Wechsel/Minute, mittlere/Median/kuerzeste Einstellungsdauer, Anteil unter 4s, Anzahl vorzeitiger Wechsel (R4), Pflicht-Ereignisse (R5), Anker-Rueckkehren (R6) | ✅ entschieden |

**Vorrang bei Konflikten:** Verfuegbarkeit (hart) > R5 > R6 > R4 > Optimierung (Wert minus Wechselkosten).

**Zusammenspiel R4 + R5 (geprueft):** Mit der Startwert-Variante von R4
wuerde ein Kill (9) direkt nach einem hoeher gewichteten Ereignis (z.B.
Steal Finished, 10) auf einer anderen Perspektive blockiert. R5 hebt das auf
- R5 ist mit dieser R4-Variante also Pflicht, nicht nur Ergaenzung.
Beispiel "A, B, C toeten im 3s-Abstand (0s/3s/6s)": A [-2s, 1s), B [1s, 4s),
C [4s, 7s) - jeder Kill ist mit 1s danach zu sehen (Test
`test_three_kills_three_seconds_apart_are_all_shown`).

**ENTSCHEIDUNG-R5b (VORLAEUFIG) - so wird sie schnell geaendert:** Im Code ist
jede betroffene Stelle mit `ENTSCHEIDUNG-R5b` markiert (Suche danach).
Umschalten zwischen Option (b) "jedes hoch bewertete Ereignis" und Option (a)
"nur Ketten ueber >= 2 Perspektiven mit <= 5s Abstand" ueber
`Config.coop_must_show_mode = "all" | "chains"` (beide Varianten sind
implementiert und getestet). Die Schwelle laesst sich ohne Code-Aenderung per
Regler im Export-Panel ausprobieren (`Config.coop_high_event_threshold` ist
der Startwert).

Technisch: `app/cutter/coop_director.py` - `extract_class_events()`/
`extract_moments()` (R1), `build_action_score()` (R2), `find_must_show()`
(R5), `find_anchor_return()` (R6), `run_director()` (DP mit Zustand
"Perspektive + Dauer der laufenden Einstellung" fuer R4, erzwungene Bins fuer
R5/R6, R3), `compute_cut_metrics()` (R7); `explain_segments()` liefert pro
Segment den Wechselgrund. Parameter in `Config.coop_*` (siehe
`highlight_cutter_pointbased.py`).

---

## 5. Wichtiger Hinweis / Voraussetzung

**Keines der aktuellen Spiele in `config/games.json` (Battlefield 6,
Wardogs, The Finals) hat aktuell eine YOLO-Klasse, die sich als reiner
Sync-Marker oder Death-Screen-Marker eignet.** Das ist laut Entscheidung
#20 **kein Blocker mehr fuer den Code** - die neuen Felder
(`coop_sync_class`, `coop_death_screen_class`, `coop_event_weights`)
funktionieren generisch mit beliebigen Klassennamen und werden erst
spaeter von dir pro Spiel befuellt. Bevor das Feature aber **produktiv
genutzt** werden kann, muss fuer jedes Coop-Spiel trotzdem noch eine
dedizierte Sync-Marker-Klasse trainiert werden (z.B. "Round Start Banner"
o.ae.). Das faellt in den bestehenden Retrain-Workflow (`ml_collect_frames`,
Review-Queue, Auto-Train-Threshold).

---

## 6. Wo das im Code andockt (✅ = bereits umgesetzt)

- ✅ `config/games.py` / `config/games.json` - neue optionale `Game`-Felder,
  alle analog zu `event_classes` (inkl. Validierung in
  `_validate_game_entry`, Pflicht: Teilmenge von `classes`):
  - `coop_sync_class` - Sync-Marker-Klasse (#1)
  - `coop_death_screen_class` - Death-Screen-Marker-Klasse (#11/#12/#15)
  - `coop_event_weights` - Dict `Klasse -> numerisches Gewicht` fuers
    Action-Signal (#13/#14), darf `coop_death_screen_class` nicht enthalten
- ✅ `app/cutter/coop_sync.py` - `PerspectiveSyncSpec`, `resolve_sync_time`,
  `compute_perspective_offsets` (inkl. injizierbarem
  `audio_correlation_resolver`-Callback fuer den dritten Sync-Modus, #22/#23
  - haelt dieses Modul selbst dependency-frei), `to_global_time`/`to_local_time`.
- ✅ `app/cutter/coop_audio_sync.py` - `load_calibration_rms()`,
  `find_best_lag()` (z-normalisierte Kreuzkorrelation der RMS-Huellkurve +
  Konfidenz), `compute_audio_correlation_offset()` (Retry mit groesserem
  Fenster bei niedriger Konfidenz, sonst `SyncError`) - dritter Sync-Modus
  `audio_correlation`, braucht keine trainierte YOLO-Klasse (#22/#23).
- ✅ `app/cutter/coop_director.py` - Regelwerk v2 (Abschnitt 4.6):
  Ereignisse/Momente (`extract_class_events`/`extract_moments`, R1),
  gewichtetes Action-Signal pro Perspektive (`build_action_score`, R2, inkl.
  Death-Screen-Zustandsmaschine und Verfuegbarkeitsfenster),
  Pflicht-Ereignisse (`find_must_show`, R5 - VORLAEUFIG), Anker-Rueckkehr
  (`find_anchor_return`, R6), DP/Viterbi-Director mit Mindestdauer
  (`run_director`, R3/R4), Kennzahlen (`compute_cut_metrics`, R7), Segment-Extraktion
  (`extract_segments`), Entscheidungs-Begruendung pro Segment
  (`explain_segments` - Ausloeser-Klassen+Gewichte, Score-Vergleich zur
  naechstbesten Alternative, Ausnahmefaelle Death-Screen/Leerlauf/
  Nichtverfuegbarkeit, #21). Reine, voll unit-getestete Algorithmus-Bausteine
  ohne Video-/YOLO-Abhaengigkeit.
- ✅ `app/cutter/coop_multicam.py` - `analyze_coop_match()`: verdrahtet
  obige Bausteine mit `preload_yolo_detections`/`get_video_duration` aus
  `highlight_cutter_pointbased.py` (inkl. `Config`-Erweiterung um
  `coop_bin_size_sec`/`coop_smoothing_window_sec`/`coop_switch_penalty`/etc.).
  Laedt pro Perspektive EINEN gebuendelten YOLO-Durchlauf ueber die
  Vereinigung aus Sync-/Death-Screen-/Ranking-Klassen (`_relevant_yolo_classes`)
  und gibt die fertige, lokal-zeit-korrigierte Clip-Liste zurueck -
  Grundlage fuer den noch offenen FCPXML-Export.
- ✅ `app/export/fcpxml_exporter.py` - `build_fcpxml_multicam()`: N
  Perspektiven-Spuren (lane 1..N, komplette synchronisierte Rohaufnahme,
  gekappt auf den global sichtbaren Bereich) + 1 Auto-Schnitt-Spur (lane
  N+1, luecklos). Alle Spuren haengen als Lanes an einem einzigen,
  die ganze Timeline umspannenden `<gap offset="0s" start="0s">` - damit
  entsprechen die geschriebenen `offset`-Werte der angehaengten Clips
  direkt der absoluten Sequenz-Position (verifiziert anhand der
  OpenTimelineIO-FCPX-Referenzimplementierung, keine `<mc-clip>`-Nutzung
  noetig). Optional (#25) bekommt **jeder Director-`asset-clip`** zusaetzlich
  einen eigenen, als Kind-Element verschachtelten `<title>`-Debug-Clip
  (lane="1" relativ zum jeweiligen Clip, nicht an den gemeinsamen Gap
  gehaengt - siehe 4.4 fuer den Bugfix-Hintergrund). `app/cutter/coop_multicam.py` -
  `export_coop_multicam_fcpxml()`: verdrahtet `analyze_coop_match()` direkt
  mit `build_fcpxml_multicam()` und schreibt die Datei - sowie zusaetzlich
  `format_decision_log()` + `coop_director.explain_segments()`, die
  `..._decision_log.txt` neben der `.fcpxml` schreiben (#21, siehe 4.2), und
  `build_debug_title_texts()`, das pro Segment denselben Entscheidungs-Log-
  Text als Video-Overlay-Inhalt liefert (siehe 4.4).
- ✅ `app/webui/` - eigene, **klar vom klassischen Single-Video-Workflow
  getrennte** COOP-Ansicht (Button "🎥 COOP Multicam Cutter" oben rechts
  oeffnet eine komplett separate `<main id="coopView">`, analog zu
  Review-/Dataset-Ansicht):
  - Perspektiven-Liste (hinzufuegen/entfernen/umsortieren per
    Pfeil-Buttons - erste Zeile = Anker), pro Zeile Umschalter
    Auto-Sync-Klasse ↔ manueller MM:SS-Zeitstempel ↔ Audio-Kalibrierung
    (Entscheidung #2/#3/#22; Audio-Kalibrierung ist fuer die Anker-Zeile
    nicht waehlbar).
  - COOP-Einstellungen pro Spiel: Sync-Klasse-Dropdown,
    Death-Screen-Klasse-Dropdown, Event-Gewichte-Tabelle (direkte
    Zahlen-Gewichte, Entscheidung #13) - speichert ueber
    `Core.save_coop_settings()` nach `config/games.json`
    (`/api/coop/save_settings`).
  - Export-Panel startet `Core.start_coop_export()`
    (`/api/coop/export`) als Hintergrund-Thread (exakt dasselbe
    Busy/Progress/Log/Cancel-Muster wie beim bestehenden FCPXML-Export,
    ueber dieselbe SSE-Verbindung `/api/events`) - inkl. Checkbox
    "🐞 Debug: Segment-Nummer ins Video einblenden" (#25, gilt nur fuer
    diesen einen Lauf, keine Dauereinstellung - per `dataclasses.replace()`
    auf einer Kopie der Config gesetzt) und Regler "Hoch bewertete
    Ereignisse ab Gewicht X" (#30, ebenfalls nur fuer diesen Lauf,
    Startwert `Config.coop_high_event_threshold`). Die Kennzahlen (#32)
    erscheinen im Live-Log und in der Fertig-Meldung.

Tests: `tests/test_coop_sync.py`, `tests/test_coop_director.py`,
`tests/test_coop_multicam.py`, `tests/test_fcpxml_multicam.py`,
`tests/test_coop_audio_sync.py` (117 Tests,
alle gemockt - keine echten Videos/YOLO-Modelle noetig). Die neuen
WebUI-Routen (`/api/coop/save_settings`, `/api/coop/export`) wurden
zusaetzlich live gegen den echten Flask-Server getestet (inkl. Schreiben/
Zuruecksetzen von `config/games.json`).

---

## 7. Offene Fragen

Keine blockierenden offenen Fragen mehr (Drift-Korrektur, Export-Format und
Coding-Reihenfolge sind in Abschnitt 4 entschieden). Nicht priorisierte
Erweiterungsideen stehen weiterhin in Abschnitt 4.5 und werden bei Bedarf
spaeter aufgegriffen.

**Zu ueberdenken (Runde 4):**
- **R5 (Entscheidung #30, VORLAEUFIG):** Option (b) "jedes hoch bewertete
  Ereignis ist Pflicht" an echten Matches ausprobieren (Regler fuer die
  Schwelle, Kennzahlen im Log) und ggf. auf Option (a) "nur Ketten"
  umstellen (`Config.coop_must_show_mode`).
- **Ereignisse, die auf mehreren Perspektiven gleichzeitig erscheinen:**
  erfasst die Klasse "Kill" auch den Killfeed mit Team-Kills, sehen ALLE
  Perspektiven dasselbe Ereignis (kuenstliche Gleichstaende/Pflicht-Konflikte).
  Ggf. Klassen trennen ("eigener Kill" vs. "Team-Kill").
- **Ausgabeform:** ganzes Match (heute) oder Highlight-Zusammenschnitt
  (Single-Video-Cutter bestimmt die Fenster, Multicam waehlt darin die Perspektive)?
- **Ton bei Schnitten:** wechselt mit jedem Bildschnitt; Voice-Chat liegt
  auf jeder Spur doppelt. Durchgehender Ton (Anker/Mix) oder J-/L-Cuts?
- **Referenz zum Einstellen:** manuell korrigierte Schnitte in Resolve oder
  ein von Hand geschnittenes Referenz-Match als Massstab fuer Gewichte/Parameter.
- **Zuschauermodus nach dem Tod:** die Aufnahme zeigt dann die Sicht eines
  Mitspielers (doppelter Inhalt) - Death-Screen-Klasse sollte das mit abdecken.

**Bekannte Luecke in der UI (noch nicht umgesetzt):** Die in Entscheidung
#6/#7 beschlossene **visuelle Thumbnail-Bestaetigung** der Sync-Zeitpunkte
(Frame-Vorschau anklicken statt Klassen-Vorkommen blind zu vertrauen) ist
in der aktuellen COOP-Ansicht noch nicht gebaut - die manuelle MM:SS-Eingabe
und die automatische Sync-Klasse funktionieren bereits, aber ohne
Vorschaubild. Sollte ergaenzt werden, sobald eine Sync-Klasse tatsaechlich
im Einsatz ist und sich Fehltrigger als Problem zeigen.
