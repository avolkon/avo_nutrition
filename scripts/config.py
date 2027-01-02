"""Конфигурация обучения и путей проекта."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


# Публичный архив датасета и ожидаемый размер файла.
YANDEX_PUBLIC_KEY = "https://disk.yandex.ru/d/kz9g5msVqtahiw"
DATASET_ZIP_NAME = "nutrition.zip"
DATASET_ZIP_SIZE = 1_427_106_338


@dataclass
class Config:
    """Гиперпараметры, пути к данным и путь сохранения модели."""

    # Воспроизводимость и режим отладки.
    SEED: int = 42
    FAST: bool = False

    # Пути: данные, чекпоинт, каталог артефактов.
    DATA_ROOT: str = "data"
    CHECKPOINT_PATH: str = "artifacts/best_model.pt"
    ARTIFACTS_DIR: str = "artifacts"

    # Данные и загрузчики.
    IMAGE_SIZE: int = 224
    BATCH_SIZE: int = 4
    NUM_WORKERS: int = 2
    VAL_FRACTION: float = 0.15
    MAX_LENGTH: int = 128
    USE_AUG: bool = True
    USE_MASS: bool = True
    MASS_RESIDUAL: bool = True

    # Модель.
    IMAGE_MODEL: str = "efficientnet_b0"
    TEXT_MODEL: str = "distilbert-base-uncased"
    HIDDEN_DIM: int = 256
    DROPOUT: float = 0.2
    PRETRAINED: bool = True
    FREEZE_IMAGE: bool = False
    FREEZE_TEXT: bool = False

    # Оптимизация.
    EPOCHS: int = 18
    PATIENCE: int = 5
    TEXT_LR: float = 2e-5
    IMAGE_LR: float = 3e-5
    CLASSIFIER_LR: float = 1e-3
    WEIGHT_DECAY: float = 1e-4
    GRAD_CLIP: float = 1.0
    MAX_STEPS: int = 0

    # Устройство: auto выбирает CUDA при наличии.
    DEVICE: str = "auto"
    NAME: str = "efficientnet_b0_distilbert"


def default_config() -> Config:
    """Собирает конфиг с учётом переменной окружения NUTRITION_FAST."""
    cfg = Config()
    fast_flag = os.environ.get("NUTRITION_FAST", "").strip()
    if fast_flag in {"1", "true", "True", "yes"}:
        cfg = apply_fast_mode(cfg)
    return cfg


def apply_fast_mode(cfg: Config) -> Config:
    """Урезает конфиг для CPU-smoke на синтетике."""
    cfg.FAST = True
    cfg.PRETRAINED = False
    cfg.IMAGE_SIZE = 64
    cfg.BATCH_SIZE = 2
    cfg.NUM_WORKERS = 0
    cfg.EPOCHS = 1
    cfg.PATIENCE = 1
    cfg.HIDDEN_DIM = 32
    cfg.MAX_LENGTH = 16
    cfg.USE_AUG = False
    cfg.MAX_STEPS = 1
    cfg.DEVICE = "cpu"
    cfg.NAME = "fast_smoke"
    cfg.VAL_FRACTION = 0.25
    return cfg


def config_to_dict(cfg: Config) -> dict[str, Any]:
    """Сериализует конфиг в словарь."""
    return asdict(cfg)


def config_from_dict(raw: dict[str, Any]) -> Config:
    """Собирает Config из словаря, игнорируя неизвестные ключи."""
    allowed = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in raw.items() if k in allowed})


def load_config(
    config: str | Path | Config | dict[str, Any] | None = None,
) -> Config:
    """Читает конфиг из файла, словаря или объекта Config."""
    if config is None:
        return default_config()
    if isinstance(config, Config):
        cfg = config
    elif isinstance(config, dict):
        cfg = config_from_dict(config)
    else:
        path = Path(config)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in {".yaml", ".yml"}:
            import yaml

            raw = yaml.safe_load(text) or {}
        else:
            raw = json.loads(text)
        cfg = config_from_dict(raw)
    fast_flag = os.environ.get("NUTRITION_FAST", "").strip()
    if fast_flag in {"1", "true", "True", "yes"}:
        cfg = apply_fast_mode(cfg)
    return cfg


def save_config(cfg: Config, path: str | Path) -> None:
    """Сохраняет конфиг рядом с артефактами обучения."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(config_to_dict(cfg), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def resolve_device(cfg: Config):
    """Возвращает устройство вычислений."""
    import torch

    if cfg.DEVICE == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    if cfg.DEVICE == "cuda":
        return torch.device("cuda:0")
    return torch.device(cfg.DEVICE)
