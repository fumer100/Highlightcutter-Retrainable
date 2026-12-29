"""
Machbarkeitstest: Wie weit kommt ein Modell, das NUR aus Beispiel-PNGs + echten Hintergruenden trainiert wurde?

Gemessen wird auf dem Golden Set eines Spiels (echte, nie trainierte Bilder). Zum Vergleich wird optional ein Modell
mit nur N von Hand gelabelten echten Bildern trainiert (die Alternative, die man sonst bei einem neuen Spiel haette).

Beispiel (alles ausserhalb des Repos-Trackings unter experiments/):
    python -m app.synthetic.feasibility prepare --game "The Finals"
    python -m app.synthetic.feasibility train synth --epochs 30
    python -m app.synthetic.feasibility train real100 --epochs 30
    python -m app.synthetic.feasibility eval synth
    python -m app.synthetic.feasibility eval real100
    python -m app.synthetic.feasibility report
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.synthetic.assets import crop_assets_from_dataset, load_assets
from app.synthetic.generator import SyntheticConfig, generate_dataset

EXPERIMENTS = PROJECT_ROOT / "experiments"
TRAIN_IMGSZ = 1280


def _paths(game: str) -> dict:
    root = EXPERIMENTS / f"synthetic_{game.replace(' ', '_')}"
    dataset = PROJECT_ROOT / "datasets" / game
    return {
        "root": root, "dataset": dataset, "assets": root / "assets", "synth": root / "synth",
        "real": root / "real", "runs": root / "runs", "results": root / "results",
    }


def _classes(dataset: Path) -> list[str]:
    names = yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))["names"]
    return [names[i] for i in sorted(names)]


def _read_labels(path: Path) -> list[str]:
    return [l for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def prepare(args) -> None:
    p = _paths(args.game)
    classes = _classes(p["dataset"])
    train_images = p["dataset"] / "images" / "train"
    train_labels = p["dataset"] / "labels" / "train"

    if p["root"].exists() and not args.keep:
        shutil.rmtree(p["root"])
    saved = crop_assets_from_dataset(train_images, train_labels, classes, p["assets"],
                                     per_class=args.assets_per_class, seed=args.seed)
    print("Beispiel-PNGs pro Klasse:", saved)

    backgrounds = [img for img in sorted(train_images.glob("*.jpg"))
                   if not _read_labels(train_labels / f"{img.stem}.txt")]
    print(f"Hintergruende (echte Frames ohne Event): {len(backgrounds)}")

    stats = generate_dataset(load_assets(p["assets"], classes), backgrounds, classes, p["synth"],
                             count=args.count, cfg=SyntheticConfig(), seed=args.seed)
    print("Synthetisch erzeugt:", json.dumps(stats, ensure_ascii=False))

    # Alternative zum Vergleich: N zufaellige, von Hand gelabelte echte Bilder (inkl. Val-Anteil)
    rng = random.Random(args.seed)
    all_train = sorted(train_images.glob("*.jpg"))
    real_train = rng.sample(all_train, args.real_images)
    val_images = sorted((p["dataset"] / "images" / "val").glob("*.jpg"))
    real_val = rng.sample(val_images, min(60, len(val_images)))
    for split, images, src_labels in (("train", real_train, train_labels),
                                      ("val", real_val, p["dataset"] / "labels" / "val")):
        (p["real"] / "images" / split).mkdir(parents=True, exist_ok=True)
        (p["real"] / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in images:
            shutil.copy2(img, p["real"] / "images" / split / img.name)
            label = src_labels / f"{img.stem}.txt"
            (p["real"] / "labels" / split / f"{img.stem}.txt").write_text(
                "\n".join(_read_labels(label)), encoding="utf-8")
    (p["real"] / "dataset.yaml").write_text(yaml.safe_dump(
        {"path": str(p["real"].resolve()), "train": "images/train", "val": "images/val",
         "names": dict(enumerate(classes))}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"Echte Vergleichsbilder: {len(real_train)} train / {len(real_val)} val")


def prepare_extra(args) -> None:
    """Zweites Experiment: mehr Beispiel-PNGs pro Klasse (synth10) und Mischung aus Synthetik + echten Bildern (mix)."""
    p = _paths(args.game)
    classes = _classes(p["dataset"])
    train_images = p["dataset"] / "images" / "train"
    train_labels = p["dataset"] / "labels" / "train"
    assets_dir = p["root"] / f"assets{args.assets_per_class}"
    out_dir = p["root"] / f"synth{args.assets_per_class}"

    saved = crop_assets_from_dataset(train_images, train_labels, classes, assets_dir,
                                     per_class=args.assets_per_class, seed=args.seed)
    print("Beispiel-PNGs pro Klasse:", saved)
    backgrounds = [img for img in sorted(train_images.glob("*.jpg"))
                   if not _read_labels(train_labels / f"{img.stem}.txt")]
    stats = generate_dataset(load_assets(assets_dir, classes), backgrounds, classes, out_dir,
                             count=args.count, cfg=SyntheticConfig(), seed=args.seed)
    print("Synthetisch erzeugt:", json.dumps(stats, ensure_ascii=False))

    mix_dir = p["root"] / f"mix{args.assets_per_class}"
    mix_dir.mkdir(parents=True, exist_ok=True)
    (mix_dir / "dataset.yaml").write_text(yaml.safe_dump({
        "path": str(mix_dir.resolve()),
        "train": [str((out_dir / "images" / "train").resolve()), str((p["real"] / "images" / "train").resolve())],
        "val": str((p["real"] / "images" / "val").resolve()),
        "names": dict(enumerate(classes)),
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")


def prepare_mix(args) -> None:
    """Mischung aus vorhandener Synthetik (synth<N>) und nur den ersten `real_subset` echten Bildern."""
    p = _paths(args.game)
    classes = _classes(p["dataset"])
    synth_dir = p["root"] / f"synth{args.assets_per_class}"
    sub_dir = p["root"] / f"real_{args.real_subset}"
    mix_dir = p["root"] / f"mix{args.assets_per_class}_r{args.real_subset}"
    (sub_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (sub_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    for img in sorted((p["real"] / "images" / "train").glob("*.jpg"))[:args.real_subset]:
        shutil.copy2(img, sub_dir / "images" / "train" / img.name)
        shutil.copy2(p["real"] / "labels" / "train" / f"{img.stem}.txt", sub_dir / "labels" / "train" / f"{img.stem}.txt")
    mix_dir.mkdir(parents=True, exist_ok=True)
    (mix_dir / "dataset.yaml").write_text(yaml.safe_dump({
        "path": str(mix_dir.resolve()),
        "train": [str((synth_dir / "images" / "train").resolve()), str((sub_dir / "images" / "train").resolve())],
        "val": str((p["real"] / "images" / "val").resolve()),
        "names": dict(enumerate(classes)),
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"{mix_dir.name}: {args.real_subset} echte Bilder + Synthetik aus {synth_dir.name}")


def train(args) -> None:
    import torch
    from ultralytics import YOLO

    p = _paths(args.game)
    folders = {"synth": "synth", "real100": "real"}
    data = p["root"] / folders.get(args.name, args.name) / "dataset.yaml"
    model = YOLO(str(PROJECT_ROOT / "yolo26n.pt"))
    model.train(data=str(data), epochs=args.epochs, imgsz=TRAIN_IMGSZ, batch=args.batch,
                device=0 if torch.cuda.is_available() else "cpu", project=str(p["runs"]), name=args.name,
                exist_ok=True, workers=args.workers, plots=False)


def evaluate(args) -> None:
    from app.training.evaluation import evaluate_weights

    p = _paths(args.game)
    weights = Path(args.name) if args.name.endswith(".pt") else p["runs"] / args.name / "weights" / "best.pt"
    golden_yaml = p["dataset"] / "eval_golden.yaml"
    result = evaluate_weights(weights, str(golden_yaml), TRAIN_IMGSZ if not args.native else 0, 0)
    label = "reference" if args.name.endswith(".pt") else args.name
    p["results"].mkdir(parents=True, exist_ok=True)
    (p["results"] / f"{label}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{label}: mAP50={result['map50']:.3f} P={result['precision']:.3f} R={result['recall']:.3f}")


def report(args) -> None:
    p = _paths(args.game)
    results = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(p["results"].glob("*.json"))}
    names = list(results)
    classes = _classes(p["dataset"])
    print(f"{'Klasse':28s}" + "".join(f"{n:>12s}" for n in names))
    for c in classes:
        print(f"{c:28s}" + "".join(f"{results[n]['per_class_ap50'].get(c, float('nan')):12.3f}" for n in names))
    print(f"{'mAP50':28s}" + "".join(f"{results[n]['map50']:12.3f}" for n in names))
    print(f"{'Precision':28s}" + "".join(f"{results[n]['precision']:12.3f}" for n in names))
    print(f"{'Recall':28s}" + "".join(f"{results[n]['recall']:12.3f}" for n in names))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", default="The Finals")
    sub = parser.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--assets-per-class", type=int, default=3)
    prep.add_argument("--count", type=int, default=2000)
    prep.add_argument("--real-images", type=int, default=100)
    prep.add_argument("--seed", type=int, default=0)
    prep.add_argument("--keep", action="store_true", help="vorhandenen Experiment-Ordner nicht loeschen")
    prep.set_defaults(func=prepare)

    extra = sub.add_parser("prepare-extra")
    extra.add_argument("--assets-per-class", type=int, default=10)
    extra.add_argument("--count", type=int, default=2000)
    extra.add_argument("--seed", type=int, default=0)
    extra.set_defaults(func=prepare_extra)

    mix = sub.add_parser("prepare-mix")
    mix.add_argument("--assets-per-class", type=int, default=10)
    mix.add_argument("--real-subset", type=int, default=30)
    mix.set_defaults(func=prepare_mix)

    tr = sub.add_parser("train")
    tr.add_argument("name", help="synth | real100 | synth10 | mix10 (Ordnername im Experiment)")
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--batch", type=int, default=16)
    tr.add_argument("--workers", type=int, default=4)
    tr.set_defaults(func=train)

    ev = sub.add_parser("eval")
    ev.add_argument("name", help="synth | real100 | Pfad zu einer .pt (z.B. das aktuelle Modell als Referenz)")
    ev.add_argument("--native", action="store_true", help="mit der Trainingsaufloesung des Modells bewerten")
    ev.set_defaults(func=evaluate)

    rep = sub.add_parser("report")
    rep.set_defaults(func=report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
