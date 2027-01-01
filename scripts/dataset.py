import os
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

import json
import random
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import torch

from scripts.config import (
    DATASET_ZIP_NAME,
    DATASET_ZIP_SIZE,
    YANDEX_PUBLIC_KEY,
    Config,
)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def is_nutrition_root(path: str | Path) -> bool:
    """Проверяет, что в каталоге лежат dish.csv, ingredients.csv и images/."""
    root = Path(path)
    return (
        root.is_dir()
        and (root / "dish.csv").is_file()
        and (root / "ingredients.csv").is_file()
        and (root / "images").is_dir()
    )


def image_path_for_dish(data_root: str | Path, dish_id: str) -> str:
    """Собирает путь data/images/<dish_id>/rgb.png от корня данных."""
    return os.path.join(str(data_root), "images", str(dish_id), "rgb.png")


def find_data_root(candidates: list[str | Path] | None = None) -> Path | None:
    """Ищет корень датасета среди типичных путей, включая /kaggle/input."""
    search: list[Path] = []
    if candidates:
        search.extend(Path(c) for c in candidates)
    search.extend(
        [
            Path("data"),
            Path("/kaggle/working/data"),
            Path("/kaggle/working"),
            Path.cwd() / "data",
        ]
    )
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for child in sorted(kaggle_input.iterdir()):
            search.append(child)
            search.append(child / "data")
            search.append(child / "nutrition")
            if child.is_dir():
                for nested in sorted(child.iterdir()):
                    if nested.is_dir():
                        search.append(nested)
                        search.append(nested / "data")

    seen: set[Path] = set()
    for raw in search:
        path = raw.resolve() if raw.exists() else raw
        if path in seen:
            continue
        seen.add(path)
        if is_nutrition_root(path):
            return path
        if is_nutrition_root(path / "data"):
            return path / "data"
        if is_nutrition_root(path / "nutrition"):
            return path / "nutrition"
    return None


def _http_get_json(url: str, timeout: int = 60) -> dict:
    """Читает JSON по HTTP с понятной ошибкой."""
    headers = {"User-Agent": "nutrition-practicum/1.0"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_yandex_download_url(public_key: str = YANDEX_PUBLIC_KEY) -> str:
    """Получает прямую ссылку на публичный файл Яндекс Диска."""
    api = (
        "https://cloud-api.yandex.net/v1/disk/public/resources/download"
        f"?public_key={public_key}"
    )
    payload = _http_get_json(api)
    href = payload.get("href")
    if not href:
        raise RuntimeError(
            "Публичный API Яндекс Диска не вернул ссылку на скачивание."
        )
    return href


def download_file_with_retries(
    url: str,
    dest: Path,
    expected_size: int,
    attempts: int = 6,
) -> Path:
    """Скачивает файл с повторами и проверяет итоговый размер."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            print(f"Скачивание, попытка {attempt}/{attempts}: {dest.name}")
            req = urllib.request.Request(
                url, headers={"User-Agent": "nutrition-practicum/1.0"}
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                with dest.open("wb") as out:
                    shutil.copyfileobj(resp, out, length=1024 * 1024)
            size = dest.stat().st_size
            if size != expected_size:
                raise IOError(
                    f"Размер {dest.name} = {size} байт, "
                    f"ожидалось {expected_size}."
                )
            print(f"Файл сохранён: {dest} ({size} байт)")
            return dest
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"Ошибка скачивания: {exc}")
            if dest.exists():
                dest.unlink()
            time.sleep(min(32, 4 * attempt))
            if attempt < attempts:
                url = resolve_yandex_download_url()
    raise RuntimeError(f"Не удалось скачать {dest.name}: {last_error}")


def _find_extracted_root(extract_dir: Path) -> Path | None:
    """Находит корень датасета внутри распакованного архива."""
    if is_nutrition_root(extract_dir):
        return extract_dir
    for child in sorted(extract_dir.rglob("dish.csv")):
        if is_nutrition_root(child.parent):
            return child.parent
    return None


def extract_nutrition_zip(zip_path: Path, dest_root: Path) -> Path:
    """Распаковывает nutrition.zip и приводит структуру к dest_root."""
    tmp_dir = dest_root.parent / "_nutrition_extract"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp_dir)
    found = _find_extracted_root(tmp_dir)
    if found is None:
        raise RuntimeError("В архиве нет dish.csv, ingredients.csv и images/.")
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(found), str(dest_root))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return dest_root


def ensure_dataset(
    data_root: str | Path = "data",
    zip_path: str | Path | None = None,
    download: bool = True,
) -> Path:
    """Готовит датасет: локальный каталог, вход Kaggle или скачивание."""
    data_root = Path(data_root)
    found = find_data_root([data_root])
    if found is not None:
        print(f"Данные найдены: {found}")
        return found

    zip_candidates = []
    if zip_path is not None:
        zip_candidates.append(Path(zip_path))
    zip_candidates.extend(
        [
            Path(DATASET_ZIP_NAME),
            Path("/kaggle/working") / DATASET_ZIP_NAME,
            Path("/tmp") / DATASET_ZIP_NAME,
        ]
    )
    archive = next((p for p in zip_candidates if p.is_file()), None)

    if archive is None and download:
        if Path("/kaggle/working").is_dir():
            work_dir = Path("/kaggle/working")
        else:
            work_dir = Path(".")
        archive = work_dir / DATASET_ZIP_NAME
        href = resolve_yandex_download_url()
        download_file_with_retries(href, archive, DATASET_ZIP_SIZE)

    if archive is None:
        raise FileNotFoundError(
            "Датасет не найден. Положите data/ рядом с ноутбуком "
            "или включите Internet."
        )

    size = archive.stat().st_size
    if size != DATASET_ZIP_SIZE:
        print(
            f"Предупреждение: размер архива {size} байт, "
            f"ожидалось {DATASET_ZIP_SIZE}."
        )
    print(f"Распаковка {archive} → {data_root}")
    return extract_nutrition_zip(archive, data_root)


def build_ingredient_map(ingredients_csv: str | Path) -> dict[int, str]:
    """Строит словарь id → название ингредиента."""
    frame = pd.read_csv(ingredients_csv)
    mapping: dict[int, str] = {}
    for _, row in frame.iterrows():
        mapping[int(row["id"])] = str(row["ingr"]).strip()
    return mapping


def parse_ingredient_ids(raw: str) -> list[int]:
    """Достаёт числовые id из строки вида ingr_0000000122;ingr_0000000026."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    ids: list[int] = []
    for part in raw.split(";"):
        match = re.search(r"(\d+)$", part.strip())
        if match:
            ids.append(int(match.group(1)))
    return ids


def ingredients_to_text(raw: str, id2name: dict[int, str]) -> str:
    """Заменяет технические id на названия продуктов через запятую."""
    names = [id2name[i] for i in parse_ingredient_ids(raw) if i in id2name]
    return ", ".join(names) if names else "unknown"


def load_dish_table(data_root: str | Path) -> pd.DataFrame:
    """Читает dish.csv, подставляет названия ингредиентов и пути к фото."""
    data_root = Path(data_root)
    dish = pd.read_csv(data_root / "dish.csv")
    id2name = build_ingredient_map(data_root / "ingredients.csv")
    dish = dish.copy()
    dish["ingredients_text"] = dish["ingredients"].map(
        lambda value: ingredients_to_text(value, id2name)
    )
    dish["image_path"] = dish["dish_id"].map(
        lambda dish_id: image_path_for_dish(data_root, dish_id)
    )
    dish["image_exists"] = dish["image_path"].map(os.path.isfile)
    dish["n_ingredients"] = dish["ingredients_text"].map(
        lambda text: 0 if text == "unknown" else len(text.split(", "))
    )
    return dish


def split_train_val_test(
    dish: pd.DataFrame,
    val_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Делит train/val/test: val из train, test в обучение не входит."""
    work = dish[dish["image_exists"]].copy()
    train_all = work[work["split"] == "train"].reset_index(drop=True)
    test_df = work[work["split"] == "test"].reset_index(drop=True)
    if train_all.empty:
        raise ValueError("В train нет блюд с фотографиями.")
    val_df = train_all.sample(frac=val_fraction, random_state=seed)
    train_df = train_all.drop(index=val_df.index).reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    overlap = set(train_df["dish_id"]).intersection(set(test_df["dish_id"]))
    if overlap:
        raise RuntimeError("Пересечение train и test по dish_id.")
    return train_df, val_df, test_df


def get_train_transforms(image_size: int, use_aug: bool = True) -> A.Compose:
    """Аугментации train: лёгкий флип и цвет, без сильной геометрии."""
    ops: list[Any] = [A.Resize(image_size, image_size)]
    if use_aug:
        ops.extend(
            [
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    translate_percent=0.04,
                    scale=(0.92, 1.08),
                    rotate=(-12, 12),
                    p=0.4,
                ),
                A.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.1,
                    hue=0.02,
                    p=0.4,
                ),
            ]
        )
    ops.extend(
        [
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    return A.Compose(ops, seed=42)


def get_eval_transforms(image_size: int) -> A.Compose:
    """Преобразования val/test: только resize и нормализация ImageNet."""
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class CaloriesDataset(Dataset):
    """Датасет: фото rgb.png, текст ингредиентов, масса и калорийность."""

    def __init__(
        self,
        frame: pd.DataFrame,
        transform: A.Compose,
        tokenizer=None,
        max_length: int = 96,
        mass_mean: float = 0.0,
        mass_std: float = 1.0,
        seed: int = 42,
        augment: bool = False,
    ):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mass_mean = float(mass_mean)
        self.mass_std = float(mass_std) if float(mass_std) > 1e-6 else 1.0
        self.seed = int(seed)
        self.augment = bool(augment)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Запоминает номер эпохи для детерминированных аугментаций."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> dict:
        row = self.frame.iloc[idx]
        dish_id = str(row["dish_id"])
        # Шаблон задания: data/images/<dish_id>/rgb.png
        img_path = row["image_path"]
        image = Image.open(img_path).convert("RGB")
        if self.augment:
            sample_seed = self.seed + self.epoch * 1_000_003 + int(idx)
            self.transform.set_random_seed(sample_seed)
        image_t = self.transform(image=np.array(image))["image"]
        text = str(row["ingredients_text"])
        mass = float(row["total_mass"])
        item = {
            "image": image_t,
            "text": text,
            "calories": float(row["total_calories"]),
            "mass": mass,
            "mass_norm": (mass - self.mass_mean) / self.mass_std,
            "dish_id": dish_id,
            "ingredients_raw": str(row["ingredients"]),
        }
        if self.tokenizer is not None:
            encoded = self.tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            item["input_ids"] = encoded["input_ids"].squeeze(0)
            item["attention_mask"] = encoded["attention_mask"].squeeze(0)
        return item


def collate_calories(batch: list[dict]) -> dict:
    """Собирает батч тензоров и списков метаданных."""
    out = {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "calories": torch.tensor(
            [item["calories"] for item in batch], dtype=torch.float32
        ),
        "mass": torch.tensor(
            [item["mass"] for item in batch], dtype=torch.float32
        ),
        "mass_norm": torch.tensor(
            [item["mass_norm"] for item in batch], dtype=torch.float32
        ),
        "text": [item["text"] for item in batch],
        "dish_id": [item["dish_id"] for item in batch],
    }
    if "input_ids" in batch[0]:
        out["input_ids"] = torch.stack(
            [item["input_ids"] for item in batch], dim=0
        )
        out["attention_mask"] = torch.stack(
            [item["attention_mask"] for item in batch], dim=0
        )
    return out


def seed_worker(worker_id: int) -> None:
    """Фиксирует random и numpy внутри воркера DataLoader."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(
    frame: pd.DataFrame,
    transform: A.Compose,
    tokenizer,
    cfg: Config,
    shuffle: bool,
    mass_mean: float,
    mass_std: float,
) -> DataLoader:
    """Создаёт DataLoader для одного сплита."""
    dataset = CaloriesDataset(
        frame,
        transform,
        tokenizer=tokenizer,
        max_length=cfg.MAX_LENGTH,
        mass_mean=mass_mean,
        mass_std=mass_std,
        seed=cfg.SEED,
        augment=bool(shuffle and cfg.USE_AUG),
    )
    generator = torch.Generator()
    generator.manual_seed(cfg.SEED)
    return DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=cfg.NUM_WORKERS,
        collate_fn=collate_calories,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
    )


def make_synthetic_dataset(
    root: str | Path,
    n_train: int = 8,
    n_test: int = 4,
    seed: int = 42,
) -> Path:
    """Создаёт крошечный синтетический датасет для тестов и FAST-режима."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    ingredients = pd.DataFrame(
        {
            "id": [1, 2, 26, 122],
            "ingr": ["olive oil", "salt", "zucchini", "salmon"],
        }
    )
    ingredients.to_csv(root / "ingredients.csv", index=False)

    rows = []
    total = n_train + n_test
    for i in range(total):
        dish_id = f"dish_{i:04d}"
        split = "train" if i < n_train else "test"
        mass = float(rng.uniform(80, 400))
        calories = float(0.9 * mass + rng.normal(0, 8))
        dish_dir = images_dir / dish_id
        dish_dir.mkdir(parents=True, exist_ok=True)
        color = tuple(int(x) for x in rng.integers(40, 220, size=3))
        Image.new("RGB", (80, 80), color=color).save(dish_dir / "rgb.png")
        if i % 2 == 0:
            raw = "ingr_0000000122;ingr_0000000026"
        else:
            raw = "ingr_0000000001;ingr_0000000002"
        rows.append(
            {
                "dish_id": dish_id,
                "total_calories": calories,
                "total_mass": mass,
                "ingredients": raw,
                "split": split,
            }
        )
    pd.DataFrame(rows).to_csv(root / "dish.csv", index=False)
    return root


def set_seed_numpy(seed: int) -> None:
    """Фиксирует генераторы numpy и random для разбиения таблиц."""
    random.seed(seed)
    np.random.seed(seed)
