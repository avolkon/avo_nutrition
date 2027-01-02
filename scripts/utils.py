import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import torchmetrics
import timm
from transformers import AutoModel, AutoTokenizer
from functools import partial

import copy
import os
import random
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from transformers import DistilBertConfig, DistilBertModel

from scripts.config import (
    Config,
    config_to_dict,
    load_config,
    resolve_device,
    save_config,
)
from scripts.dataset import (
    collate_calories,
    ensure_dataset,
    get_eval_transforms,
    get_train_transforms,
    load_dish_table,
    make_loader,
    make_synthetic_dataset,
    split_train_val_test,
)


def set_seed(seed: int = 42) -> None:
    """Фиксирует seed и включает детерминированные алгоритмы PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.set_device(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


class MultimodalCalorieModel(nn.Module):
    """EfficientNet-B0 + DistilBERT, проекции и линейная голова на 1 выход."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.image_encoder = timm.create_model(
            cfg.IMAGE_MODEL,
            pretrained=cfg.PRETRAINED,
            num_classes=0,
            global_pool="avg",
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
            image_dim = int(self.image_encoder(dummy).shape[-1])

        if cfg.PRETRAINED:
            self.text_encoder = AutoModel.from_pretrained(cfg.TEXT_MODEL)
            text_dim = int(self.text_encoder.config.hidden_size)
        else:
            # Компактный DistilBERT без скачивания весов — для тестов и FAST.
            text_cfg = DistilBertConfig(
                vocab_size=30522,
                dim=64,
                hidden_dim=128,
                n_layers=2,
                n_heads=2,
                max_position_embeddings=128,
            )
            self.text_encoder = DistilBertModel(text_cfg)
            text_dim = int(text_cfg.dim)

        self.image_projection = nn.Sequential(
            nn.Linear(image_dim, cfg.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
        )
        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, cfg.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
        )
        fused_dim = cfg.HIDDEN_DIM * 2
        if cfg.USE_MASS:
            self.mass_projection = nn.Sequential(
                nn.Linear(1, cfg.HIDDEN_DIM),
                nn.ReLU(),
                nn.Dropout(cfg.DROPOUT),
            )
            fused_dim += cfg.HIDDEN_DIM
        else:
            self.mass_projection = None

        # Регрессия: один нейрон без активации.
        self.head = nn.Linear(fused_dim, 1)
        self.classifier = self.head
        # Коэффициенты линейной базы по массе заполняются в train().
        self.mass_coef = 0.0
        self.mass_intercept = 0.0

        if cfg.FREEZE_IMAGE:
            for param in self.image_encoder.parameters():
                param.requires_grad = False
        if cfg.FREEZE_TEXT:
            for param in self.text_encoder.parameters():
                param.requires_grad = False

    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Усредняет скрытые состояния DistilBERT по маске внимания."""
        hidden = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        summed = (hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def forward(
        self,
        image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mass_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Возвращает предсказанные калории формы [B, 1]."""
        image_feat = self.image_projection(self.image_encoder(image))
        text_feat = self.text_projection(
            self.encode_text(input_ids, attention_mask)
        )
        parts = [image_feat, text_feat]
        if self.mass_projection is not None:
            if mass_norm is None:
                raise ValueError("Для признака массы нужен mass_norm.")
            mass_feat = self.mass_projection(mass_norm.view(-1, 1))
            parts.append(mass_feat)
        fused = torch.cat(parts, dim=-1)
        return self.head(fused)


def build_optimizer(model: MultimodalCalorieModel, cfg: Config) -> AdamW:
    """AdamW со всеми обучаемыми частями: энкодеры, проекции и голова."""
    groups = [
        {"params": list(model.text_encoder.parameters()), "lr": cfg.TEXT_LR},
        {"params": list(model.image_encoder.parameters()), "lr": cfg.IMAGE_LR},
        {
            "params": list(model.text_projection.parameters()),
            "lr": cfg.CLASSIFIER_LR,
        },
        {
            "params": list(model.image_projection.parameters()),
            "lr": cfg.CLASSIFIER_LR,
        },
        {
            "params": list(model.classifier.parameters()),
            "lr": cfg.CLASSIFIER_LR,
        },
    ]
    if model.mass_projection is not None:
        groups.append(
            {
                "params": list(model.mass_projection.parameters()),
                "lr": cfg.CLASSIFIER_LR,
            }
        )
    return AdamW(groups, weight_decay=cfg.WEIGHT_DECAY)


def _batch_to_device(batch: dict, device: torch.device) -> dict:
    """Переносит тензоры батча на устройство."""
    moved = dict(batch)
    keys = (
        "image",
        "input_ids",
        "attention_mask",
        "calories",
        "mass",
        "mass_norm",
    )
    for key in keys:
        if key in moved:
            moved[key] = moved[key].to(device)
    return moved


def fit_mass_baseline(train_df: pd.DataFrame) -> tuple[float, float]:
    """Линейная оценка калорий по массе на train: a * mass + b."""
    mass = train_df["total_mass"].to_numpy(dtype=np.float64)
    calories = train_df["total_calories"].to_numpy(dtype=np.float64)
    if len(mass) < 2 or float(np.std(mass)) < 1e-6:
        return 0.0, float(np.mean(calories) if len(calories) else 0.0)
    a, b = np.polyfit(mass, calories, deg=1)
    return float(a), float(b)


def mass_baseline_tensor(
    mass: torch.Tensor, coef: float, intercept: float
) -> torch.Tensor:
    """Считает базовую калорийность по массе для батча."""
    return coef * mass + intercept


def _forward_batch(model: MultimodalCalorieModel, batch: dict) -> torch.Tensor:
    """Прямой проход модели по батчу."""
    mass_norm = batch["mass_norm"] if model.cfg.USE_MASS else None
    return model(
        batch["image"],
        batch["input_ids"],
        batch["attention_mask"],
        mass_norm=mass_norm,
    )


def calories_from_model_output(
    model: MultimodalCalorieModel,
    raw_pred: torch.Tensor,
    batch: dict,
) -> torch.Tensor:
    """Переводит выход головы в калории, добавляя базу по массе."""
    pred = raw_pred.squeeze(-1)
    if model.cfg.MASS_RESIDUAL and model.cfg.USE_MASS:
        base = mass_baseline_tensor(
            batch["mass"], model.mass_coef, model.mass_intercept
        )
        pred = pred + base
    return pred


@torch.no_grad()
def evaluate(
    model: MultimodalCalorieModel,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Считает MAE на загрузчике."""
    model.eval()
    metric = torchmetrics.MeanAbsoluteError().to(device)
    for batch in loader:
        batch = _batch_to_device(batch, device)
        raw_pred = _forward_batch(model, batch)
        pred = calories_from_model_output(model, raw_pred, batch)
        metric.update(pred, batch["calories"])
    return float(metric.compute().item())


@torch.no_grad()
def predict_loader(
    model: MultimodalCalorieModel,
    loader: DataLoader,
    device: torch.device,
) -> pd.DataFrame:
    """Инференс по загрузчику: dish_id, факт, прогноз, ошибка, масса, текст."""
    model.eval()
    rows: list[dict[str, Any]] = []
    for batch in loader:
        batch_dev = _batch_to_device(batch, device)
        pred = (
            calories_from_model_output(
                model, _forward_batch(model, batch_dev), batch_dev
            )
            .detach()
            .cpu()
            .numpy()
        )
        target = batch["calories"].numpy()
        mass = batch["mass"].numpy()
        for i in range(len(target)):
            rows.append(
                {
                    "dish_id": batch["dish_id"][i],
                    "ingredients_text": batch["text"][i],
                    "y_true": float(target[i]),
                    "y_pred": float(pred[i]),
                    "abs_err": float(abs(pred[i] - target[i])),
                    "mass": float(mass[i]),
                }
            )
    return pd.DataFrame(rows)


def load_tokenizer(cfg: Config):
    """Загружает токенизатор DistilBERT или простой словарь для FAST."""
    if cfg.PRETRAINED:
        return AutoTokenizer.from_pretrained(cfg.TEXT_MODEL)
    return _SimpleTokenizer()


class _SimpleTokenizer:
    """Минимальный токенизатор на случай FAST без скачивания словаря."""

    def __init__(self, vocab_size: int = 30522):
        self.vocab_size = vocab_size
        self.pad_id = 0
        self.cls_id = 101
        self.sep_id = 102

    def __call__(
        self,
        text: str,
        padding: str = "max_length",
        truncation: bool = True,
        max_length: int = 16,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        tokens = [self.cls_id]
        for word in str(text).lower().replace(",", " ").split():
            hashed = zlib.crc32(word.encode("utf-8"))
            tokens.append(3 + (hashed % (self.vocab_size - 10)))
        tokens.append(self.sep_id)
        if truncation:
            tokens = tokens[:max_length]
        attn = [1] * len(tokens)
        if padding == "max_length":
            pad_len = max_length - len(tokens)
            tokens = tokens + [self.pad_id] * pad_len
            attn = attn + [0] * pad_len
        return {
            "input_ids": torch.tensor([tokens], dtype=torch.long),
            "attention_mask": torch.tensor([attn], dtype=torch.long),
        }


def _prepare_frames(
    cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Готовит таблицы train/val/test. Test в обучение не попадает."""
    if cfg.FAST:
        data_root = Path(cfg.DATA_ROOT)
        if not (data_root / "dish.csv").is_file():
            make_synthetic_dataset(
                data_root, n_train=8, n_test=4, seed=cfg.SEED
            )
        cfg.DATA_ROOT = str(data_root)
    else:
        resolved = ensure_dataset(cfg.DATA_ROOT, download=True)
        cfg.DATA_ROOT = str(resolved)

    dish = load_dish_table(cfg.DATA_ROOT)
    train_df, val_df, test_df = split_train_val_test(
        dish, val_fraction=cfg.VAL_FRACTION, seed=cfg.SEED
    )
    return dish, train_df, val_df, test_df


def train(
    config: str | Path | Config | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Полный цикл обучения по конфигу: seed, данные, train/val, модель."""
    cfg = load_config(config)
    set_seed(cfg.SEED)
    device = resolve_device(cfg)
    cfg.DEVICE = str(device)

    dish, train_df, val_df, test_df = _prepare_frames(cfg)
    mass_mean = float(train_df["total_mass"].mean())
    mass_std = float(train_df["total_mass"].std(ddof=0))
    if mass_std < 1e-6:
        mass_std = 1.0

    tokenizer = load_tokenizer(cfg)
    train_loader = make_loader(
        train_df,
        get_train_transforms(cfg.IMAGE_SIZE, cfg.USE_AUG),
        tokenizer,
        cfg,
        shuffle=True,
        mass_mean=mass_mean,
        mass_std=mass_std,
    )
    val_loader = make_loader(
        val_df,
        get_eval_transforms(cfg.IMAGE_SIZE),
        tokenizer,
        cfg,
        shuffle=False,
        mass_mean=mass_mean,
        mass_std=mass_std,
    )

    mass_coef, mass_intercept = (0.0, 0.0)
    if cfg.USE_MASS and cfg.MASS_RESIDUAL:
        mass_coef, mass_intercept = fit_mass_baseline(train_df)

    model = MultimodalCalorieModel(cfg).to(device)
    model.mass_coef = mass_coef
    model.mass_intercept = mass_intercept
    optimizer = build_optimizer(model, cfg)
    criterion = nn.L1Loss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    history = {"train_mae": [], "val_mae": [], "epoch_sec": []}
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"=== Обучение {cfg.NAME} ===")
    print(f"устройство={device} | обучаемых параметров={n_trainable:,}")
    print(
        "размеры train/val/test = "
        f"{len(train_df)}/{len(val_df)}/{len(test_df)} "
        f"(test в обучении не используется)"
    )
    print(
        f"масса train: mean={mass_mean:.2f}, std={mass_std:.2f}; "
        f"USE_MASS={cfg.USE_MASS}; MASS_RESIDUAL={cfg.MASS_RESIDUAL}"
    )
    if cfg.USE_MASS and cfg.MASS_RESIDUAL:
        print(
            "база по массе на train: calories ≈ "
            f"{mass_coef:.4f} * mass + {mass_intercept:.2f}"
        )

    for epoch in range(1, cfg.EPOCHS + 1):
        train_loader.dataset.set_epoch(epoch)
        model.train()
        t0 = time.perf_counter()
        running_abs = 0.0
        n_seen = 0
        steps = 0
        for batch in train_loader:
            batch = _batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            raw_pred = _forward_batch(model, batch)
            calories_hat = calories_from_model_output(model, raw_pred, batch)
            if cfg.MASS_RESIDUAL and cfg.USE_MASS:
                target = (
                    batch["calories"]
                    - mass_baseline_tensor(
                        batch["mass"], mass_coef, mass_intercept
                    )
                ).unsqueeze(-1)
            else:
                target = batch["calories"].unsqueeze(-1)
            loss = criterion(raw_pred, target)
            loss.backward()
            if cfg.GRAD_CLIP > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optimizer.step()
            abs_err = torch.abs(
                calories_hat.detach() - batch["calories"]
            ).sum().item()
            running_abs += abs_err
            n_seen += int(batch["calories"].numel())
            steps += 1
            if cfg.MAX_STEPS and steps >= cfg.MAX_STEPS:
                break

        train_mae = running_abs / max(1, n_seen)
        val_mae = evaluate(model, val_loader, device)
        elapsed = time.perf_counter() - t0
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)
        history["epoch_sec"].append(elapsed)
        scheduler.step(val_mae)

        mark = ""
        if val_mae < best_val - 1e-4:
            best_val = val_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            mark = " *лучшая*"
        else:
            bad_epochs += 1

        print(
            f"эпоха {epoch}/{cfg.EPOCHS} | train_mae={train_mae:.2f} | "
            f"val_mae={val_mae:.2f} | {elapsed:.1f} с{mark}"
        )
        if bad_epochs >= cfg.PATIENCE:
            print(f"ранняя остановка, лучшая эпоха = {best_epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    checkpoint_path = Path(cfg.CHECKPOINT_PATH)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "cfg": config_to_dict(cfg),
        "val_mae": best_val,
        "best_epoch": best_epoch,
        "mass_mean": mass_mean,
        "mass_std": mass_std,
        "mass_coef": mass_coef,
        "mass_intercept": mass_intercept,
        "history": history,
        "train_ids": train_df["dish_id"].astype(str).tolist(),
        "val_ids": val_df["dish_id"].astype(str).tolist(),
        "test_ids": test_df["dish_id"].astype(str).tolist(),
    }
    torch.save(payload, checkpoint_path)
    save_config(cfg, Path(cfg.ARTIFACTS_DIR) / "config_used.json")
    print(f"модель сохранена: {checkpoint_path}")
    print(f"лучшая val_mae={best_val:.2f} | эпоха={best_epoch}")

    return {
        "cfg": cfg,
        "model": model,
        "device": device,
        "tokenizer": tokenizer,
        "history": history,
        "val_mae": best_val,
        "best_epoch": best_epoch,
        "checkpoint_path": str(checkpoint_path),
        "mass_mean": mass_mean,
        "mass_std": mass_std,
        "mass_coef": mass_coef,
        "mass_intercept": mass_intercept,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "dish": dish,
        "optimizer_group_count": len(optimizer.param_groups),
    }


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> tuple[MultimodalCalorieModel, Config, dict[str, Any]]:
    """Загружает модель и конфиг из файла, путь берётся из конфига обучения."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ckpt = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = load_config(ckpt["cfg"])
    model = MultimodalCalorieModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.mass_coef = float(ckpt.get("mass_coef", 0.0))
    model.mass_intercept = float(ckpt.get("mass_intercept", 0.0))
    model.eval()
    return model, cfg, ckpt


def build_eval_loader(
    frame: pd.DataFrame,
    cfg: Config,
    tokenizer,
    mass_mean: float,
    mass_std: float,
) -> DataLoader:
    """Загрузчик без перемешивания для val/test."""
    return make_loader(
        frame,
        get_eval_transforms(cfg.IMAGE_SIZE),
        tokenizer,
        cfg,
        shuffle=False,
        mass_mean=mass_mean,
        mass_std=mass_std,
    )


def top_k_errors(pred_df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Возвращает k блюд с наибольшей абсолютной ошибкой."""
    ordered = pred_df.sort_values("abs_err", ascending=False)
    return ordered.head(k).reset_index(drop=True)


def make_collate(pad_id: int = 0):
    """Собирает collate_fn; pad_id оставлен для совместимости с шаблоном."""
    return partial(collate_calories)
