"""
Eigenstaendiger Subprozess fuer GENAU EINE Modell-Validierung.

Wird von evaluation.evaluate_weights() per `python -m app.training._eval_worker` gestartet
(nicht direkt importiert/ausgefuehrt). Grund: siehe Docstring von evaluate_weights() -
mehrere model.val()-Aufrufe nacheinander im selben, langlebigen Trainingsprozess fuehrten auf
Windows beobachtbar zu einem stillen Deadlock. Dieses Skript laedt GENAU EIN Modell, validiert
es einmal, schreibt das Ergebnis als JSON in die per --out uebergebene Datei und beendet sich -
der naechste Bewertungsaufruf bekommt dadurch garantiert einen komplett frischen Prozess ohne
Zustand aus einem vorherigen Lauf.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from ultralytics import YOLO

    from app.training.evaluation import _metrics_to_dict

    device = args.device
    if device != "cpu":
        try:
            device = int(device)
        except ValueError:
            pass  # z.B. "cuda:0" o.ae. - unveraendert durchreichen

    model = YOLO(args.weights)
    # imgsz <= 0: Trainingsaufloesung aus dem Checkpoint verwenden
    imgsz = args.imgsz if args.imgsz > 0 else int(model.overrides.get("imgsz", 640))
    metrics = model.val(data=args.data, imgsz=imgsz, device=device, verbose=False, plots=False, workers=0)
    result = _metrics_to_dict(model, metrics)
    Path(args.out).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
