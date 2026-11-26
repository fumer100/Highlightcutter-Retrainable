from dataclasses import dataclass, field
from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GAMES_CONFIG_FILE = Path(__file__).resolve().parent / "games.json"


@dataclass(frozen=True)
class Game:
    name: str
    model_path: Path
    dataset_path: Path
    review_queue_path: Path
    classes: list[str]
    llm_context: dict = field(default_factory=dict)  # Klasse -> Erklaerungstext fuers LLM-Scoring
    # Klassen, die Highlight-Events ausloesen. None = globaler Standard (Config.yolo_target_classes),
    # damit bestehende Spiele ohne dieses Feld unveraendert weiterlaufen.
    event_classes: list[str] | None = None
    # True = ML-Schwellen (Auto-Training/Review) wachsen automatisch mit dem Datenstand.
    # Fehlt das Feld (bestehende Spiele), bleibt es aus und die festen Einstellungen gelten.
    adaptive_thresholds: bool = False

    # --- COOP-Multicam-Cutter (mehrere Perspektiven -> ein Schnitt) ---
    # Klasse, deren (stabiles) Erscheinen als fixer Synchronisations-Zeitpunkt
    # zwischen den Perspektiven dient (z.B. "Round Start Banner"). None = noch
    # nicht konfiguriert, Perspektiven muessen dann manuell per Zeitstempel
    # synchronisiert werden.
    coop_sync_class: str | None = None
    # Klasse, die einen Death-/Killcam-Screen markiert. Perspektiven werden
    # waehrend (wiederkehrender) Erkennung dieser Klasse stark abgewertet.
    coop_death_screen_class: str | None = None
    # Klasse -> numerisches Gewicht fuers Action-Signal des COOP-Directors
    # (hoeher = wichtiger, sollte auf dem Bildschirm zu sehen zu sein).
    # Darf coop_death_screen_class nicht enthalten (die hat eine eigene,
    # gesonderte Behandlung statt eines normalen Rank-Gewichts).
    coop_event_weights: dict = field(default_factory=dict)


REQUIRED_FIELDS = ["model_path", "dataset_path", "review_queue_path", "classes"]


class GamesConfigError(ValueError):
    """Wird bei ungueltiger games.json ausgeloest, mit klarer Fehlermeldung."""
    pass


def _validate_game_entry(name: str, cfg: dict):
    if not isinstance(cfg, dict):
        raise GamesConfigError(
            f"Spiel '{name}': Eintrag muss ein Objekt sein, ist aber {type(cfg).__name__}."
        )

    missing = [field for field in REQUIRED_FIELDS if field not in cfg]
    if missing:
        raise GamesConfigError(
            f"Spiel '{name}': fehlende Felder in games.json: {', '.join(missing)}"
        )

    for field in ["model_path", "dataset_path", "review_queue_path"]:
        value = cfg[field]
        if not isinstance(value, str) or not value.strip():
            raise GamesConfigError(
                f"Spiel '{name}': Feld '{field}' muss ein nicht-leerer Text sein, "
                f"ist aber {value!r}."
            )

    classes = cfg["classes"]
    if not isinstance(classes, list) or len(classes) == 0:
        raise GamesConfigError(
            f"Spiel '{name}': 'classes' muss eine nicht-leere Liste sein, "
            f"ist aber {classes!r}."
        )

    for i, cls_name in enumerate(classes):
        if not isinstance(cls_name, str) or not cls_name.strip():
            raise GamesConfigError(
                f"Spiel '{name}': Klasse an Position {i} ist ungueltig: {cls_name!r} "
                f"(muss nicht-leerer Text sein)."
            )

    if len(classes) != len(set(classes)):
        duplicates = [c for c in classes if classes.count(c) > 1]
        raise GamesConfigError(
            f"Spiel '{name}': doppelte Klassennamen gefunden: {set(duplicates)}"
        )

    llm_context = cfg.get("llm_context")
    if not isinstance(cfg.get("adaptive_thresholds", False), bool):
        raise GamesConfigError(f"Spiel '{name}': 'adaptive_thresholds' muss true oder false sein.")
    event_classes = cfg.get("event_classes")
    if event_classes is not None:
        if (
            not isinstance(event_classes, list)
            or not event_classes
            or any(c not in classes for c in event_classes)
        ):
            raise GamesConfigError(
                f"Spiel '{name}': 'event_classes' muss eine nicht-leere Teilmenge von 'classes' sein, "
                f"ist aber {event_classes!r}."
            )
    if llm_context is not None:
        if not isinstance(llm_context, dict):
            raise GamesConfigError(
                f"Spiel '{name}': 'llm_context' muss ein Objekt (Klasse -> Text) sein."
            )
        for cls_name, text in llm_context.items():
            if not isinstance(text, str):
                raise GamesConfigError(
                    f"Spiel '{name}': 'llm_context.{cls_name}' muss Text sein."
                )

    coop_sync_class = cfg.get("coop_sync_class")
    if coop_sync_class is not None:
        if not isinstance(coop_sync_class, str) or coop_sync_class not in classes:
            raise GamesConfigError(
                f"Spiel '{name}': 'coop_sync_class' muss eine Klasse aus 'classes' sein, "
                f"ist aber {coop_sync_class!r}."
            )

    coop_death_screen_class = cfg.get("coop_death_screen_class")
    if coop_death_screen_class is not None:
        if not isinstance(coop_death_screen_class, str) or coop_death_screen_class not in classes:
            raise GamesConfigError(
                f"Spiel '{name}': 'coop_death_screen_class' muss eine Klasse aus 'classes' sein, "
                f"ist aber {coop_death_screen_class!r}."
            )

    coop_event_weights = cfg.get("coop_event_weights")
    if coop_event_weights is not None:
        if not isinstance(coop_event_weights, dict):
            raise GamesConfigError(
                f"Spiel '{name}': 'coop_event_weights' muss ein Objekt (Klasse -> Zahl) sein."
            )
        for cls_name, weight in coop_event_weights.items():
            if cls_name not in classes:
                raise GamesConfigError(
                    f"Spiel '{name}': 'coop_event_weights' enthaelt unbekannte Klasse {cls_name!r} "
                    f"(nicht in 'classes')."
                )
            if not isinstance(weight, (int, float)) or isinstance(weight, bool):
                raise GamesConfigError(
                    f"Spiel '{name}': 'coop_event_weights.{cls_name}' muss eine Zahl sein, "
                    f"ist aber {weight!r}."
                )
            if cls_name == coop_death_screen_class:
                raise GamesConfigError(
                    f"Spiel '{name}': 'coop_event_weights' darf die Death-Screen-Klasse "
                    f"({coop_death_screen_class!r}) nicht enthalten - die hat eine eigene, "
                    f"gesonderte Behandlung statt eines normalen Rank-Gewichts."
                )


def _load_games() -> dict[str, Game]:
    if not GAMES_CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Spiele-Konfiguration nicht gefunden: {GAMES_CONFIG_FILE}"
        )

    with open(GAMES_CONFIG_FILE, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise GamesConfigError(
                f"games.json ist kein gueltiges JSON: {e}"
            ) from e

    if "games" not in data or not isinstance(data["games"], dict):
        raise GamesConfigError(
            "games.json muss ein Objekt 'games' mit mindestens einem Eintrag enthalten."
        )

    if len(data["games"]) == 0:
        raise GamesConfigError(
            "games.json enthaelt keine Spiele unter 'games'."
        )

    games = {}
    for name, cfg in data["games"].items():
        _validate_game_entry(name, cfg)

        games[name] = Game(
            name=name,
            model_path=PROJECT_ROOT / cfg["model_path"],
            dataset_path=PROJECT_ROOT / cfg["dataset_path"],
            review_queue_path=PROJECT_ROOT / cfg["review_queue_path"],
            classes=cfg["classes"],
            llm_context=cfg.get("llm_context", {}),
            event_classes=cfg.get("event_classes"),
            adaptive_thresholds=cfg.get("adaptive_thresholds", False),
            coop_sync_class=cfg.get("coop_sync_class"),
            coop_death_screen_class=cfg.get("coop_death_screen_class"),
            coop_event_weights=cfg.get("coop_event_weights", {}),
        )

    return games


GAMES = _load_games()


def reload_games():
    """
    Erlaubt Neuladen der Konfiguration zur Laufzeit, ohne die App neu zu starten.
    Das GAMES-Dict wird IN PLACE aktualisiert, damit alle Module, die es per
    `from config.games import GAMES` importiert haben, die Aenderung sehen.
    """
    new_games = _load_games()
    GAMES.clear()
    GAMES.update(new_games)
    return GAMES