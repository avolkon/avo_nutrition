"""Собирает сдаточный notebook.ipynb с импортом кода из scripts/."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


ROOT = Path(__file__).resolve().parents[1]


def md(text: str):
    return new_markdown_cell(text.strip() + "\n")


def code(title: str, source: str):
    body = source.strip() + "\n"
    if not body.lstrip().startswith("# @title"):
        body = f"# @title {title}\n" + body
    return new_code_cell(body)


CELLS = [
    md(
        """
# Нейросеть для предсказания калорийности блюд

**Анастасия Волконская, М25-555** | Kaggle: avolkon

Предсказание калорийности блюд по фото и составу, проект Яндекс Практикума

В этом ноутбуке решаем задачу регрессии: по фотографии тарелки, списку ингредиентов и массе порции оценить калорийность блюда в килокалориях. Данные, код обучения и проверка качества собраны так, чтобы весь прогон шёл сверху вниз без ручных шагов.

Главный исследовательский вопрос — можно ли на связке фото, состава и массы порции получить среднюю абсолютную ошибку ниже 50 ккал на отложенном test-сплите.

Перед запуском в Kaggle просьба проверить, что включены Accelerator: GPU T4 x2 (или P100), Internet: On. Если датасет уже лежит во входных данных `/kaggle/input`, ноутбук возьмёт его оттуда; иначе архив скачается с публичной ссылки Яндекс Диска. После проверки настроек достаточно Run All.
"""
    ),
    md("## Окружение, импорты и пути"),
    code(
        "Импорты и недостающие пакеты",
        """
import importlib
import os
import random
import subprocess
import sys
from pathlib import Path

NEEDED = {
    "timm": "timm==1.0.15",
    "transformers": "transformers==4.52.4",
    "albumentations": "albumentations==2.0.8",
    "torchmetrics": "torchmetrics==1.7.4",
    "sklearn": "scikit-learn==1.7.0",
    "yaml": "pyyaml",
}
missing = []
for module_name, pip_name in NEEDED.items():
    try:
        importlib.import_module(module_name)
    except ImportError:
        missing.append(pip_name)
if missing:
    print("Ставлю недостающие пакеты:", ", ".join(missing))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
else:
    print("Дополнительные пакеты уже доступны.")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from PIL import Image
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


def find_project_root() -> Path:
    \"\"\"Ищет каталог, где рядом лежат scripts/ и этот ноутбук.\"\"\"
    cwd = Path.cwd().resolve()
    candidates = [cwd, Path("/kaggle/working"), *cwd.parents]
    for base in candidates:
        if (base / "scripts" / "utils.py").is_file() and (base / "scripts" / "dataset.py").is_file():
            return base
    return cwd


PROJECT_ROOT = find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
print("PROJECT_ROOT =", PROJECT_ROOT)

from scripts.config import default_config, save_config
from scripts.dataset import (
    CaloriesDataset,
    collate_calories,
    ensure_dataset,
    get_eval_transforms,
    image_path_for_dish,
    ingredients_to_text,
    load_dish_table,
    split_train_val_test,
)
from scripts.utils import (
    build_eval_loader,
    evaluate,
    load_model_from_checkpoint,
    load_tokenizer,
    predict_loader,
    set_seed,
    top_k_errors,
    train,
)
""",
    ),
    md(
        """
Вывод ячейки: PyTorch 2.7.1, `cuda False`, корень проекта найден. На этой машине ускорителя нет, поэтому сохранены EDA и проверка батча. Полное обучение с 18 эпохами рассчитано на GPU T4: после такого прогона в ячейках ниже появятся MAE по эпохам и итоговая ошибка на test.
"""
    ),
    code(
        "Корень проекта, seed и конфиг путей",
        """
SEED = 42
set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

IN_KAGGLE = Path("/kaggle/working").is_dir()
ARTIFACTS = Path("/kaggle/working/artifacts") if IN_KAGGLE else (PROJECT_ROOT / "artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)

DATA_ROOT = ensure_dataset(PROJECT_ROOT / "data", download=True)
cfg = default_config()
cfg.SEED = SEED
cfg.DATA_ROOT = str(DATA_ROOT)
cfg.ARTIFACTS_DIR = str(ARTIFACTS)
cfg.CHECKPOINT_PATH = str(ARTIFACTS / "best_model.pt")
cfg.DEVICE = "auto"
cfg.FAST = False
CONFIG_PATH = ARTIFACTS / "config.json"
save_config(cfg, CONFIG_PATH)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DATA_ROOT =", DATA_ROOT)
print("CONFIG_PATH =", CONFIG_PATH)
print("CHECKPOINT_PATH =", cfg.CHECKPOINT_PATH)
print("DEVICE =", DEVICE)
print("BATCH_SIZE =", cfg.BATCH_SIZE, "| EPOCHS =", cfg.EPOCHS, "| IMAGE_SIZE =", cfg.IMAGE_SIZE)
""",
    ),
    md(
        """
Корень проекта найден, seed зафиксирован, конфиг записан рядом с будущим чекпоинтом. Путь сохранения модели берётся из этого конфига: повторный вызов `train` с тем же файлом должен повторить разбиение и ход обучения. Данные либо уже лежали локально, либо пришли из `/kaggle/input` или с Яндекс Диска.
"""
    ),
    md("## Этап 1. Исследовательский анализ"),
    code(
        "Загрузка таблиц и замена id ингредиентов на названия",
        """
dish = load_dish_table(DATA_ROOT)
ingredients = pd.read_csv(Path(DATA_ROOT) / "ingredients.csv")

print("dish:", dish.shape, "| ingredients:", ingredients.shape)
print("колонки dish:", dish.columns.tolist())
print("split:")
print(dish["split"].value_counts().to_string())
print("блюд без фото:", int((~dish["image_exists"]).sum()))

raw_example = "ingr_0000000122;ingr_0000000026"
id2name = {int(r["id"]): str(r["ingr"]).strip() for _, r in ingredients.iterrows()}
print("пример замены:")
print(" ", raw_example, "становится", ingredients_to_text(raw_example, id2name))
print("первая строка таблицы:")
print("  raw :", dish.iloc[0]["ingredients"][:90], "...")
print("  text:", dish.iloc[0]["ingredients_text"][:140])

display(
    dish[
        ["dish_id", "split", "total_calories", "total_mass", "n_ingredients", "ingredients_text"]
    ].head(5)
)
""",
    ),
    md(
        """
В таблице 3262 блюда: 2755 в train и 507 в test, фотографии есть у всех строк, справочник содержит 555 ингредиентов. Технические ключи вида `ingr_0000000122;ingr_0000000026` превращаются в `garlic, white rice`, поэтому текстовая ветка получает обычные названия продуктов. Без этой замены DistilBERT видел бы только служебные идентификаторы и почти не отличал чеснок от риса.
"""
    ),
    code(
        "Распределения калорий, массы и числа ингредиентов",
        """
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, col, title in zip(
    axes,
    ["total_calories", "total_mass", "n_ingredients"],
    ["Калории, ккал", "Масса, г", "Число ингредиентов"],
):
    for split, color in [("train", "C0"), ("test", "C1")]:
        vals = dish.loc[dish["split"] == split, col]
        ax.hist(vals, bins=40, alpha=0.55, label=split, color=color)
    ax.set_title(title)
    ax.legend()
plt.tight_layout()
plt.show()

print(dish.groupby("split")[["total_calories", "total_mass", "n_ingredients"]].describe().round(2))
print("корреляция калорий и массы:", round(float(dish["total_calories"].corr(dish["total_mass"])), 4))
print(
    "длина текста ингредиентов, символы: "
    f"медиана {dish['ingredients_text'].str.len().median():.0f}, "
    f"макс {dish['ingredients_text'].str.len().max():.0f}"
)
""",
    ),
    md(
        """
Средняя калорийность train около 255 ккал при медиане 208 ккал, у test среднее 255 ккал и медиана 226 ккал: распределения близки, но правый хвост длинный, максимум train доходит до 3943 ккал. Масса в среднем 218 г на train и 199 г на test, корреляция калорий с массой 0.76. Тексты короткие: медиана 46 символов, максимум 358, поэтому лимита 128 токенов DistilBERT хватает почти всегда. Длинный хвост калорий как раз и будет давать самые крупные ошибки.
"""
    ),
    code(
        "Примеры блюд: фото, состав, калории",
        """
sample = dish[dish["split"] == "train"].sample(n=4, random_state=SEED)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (_, row) in zip(axes, sample.iterrows()):
    ax.imshow(Image.open(row["image_path"]).convert("RGB"))
    ax.set_title(
        f"{row['total_calories']:.0f} ккал, {row['total_mass']:.0f} г\\n{row['ingredients_text'][:42]}",
        fontsize=8,
    )
    ax.axis("off")
plt.suptitle("Примеры train")
plt.tight_layout()
plt.show()
""",
    ),
    md(
        """
На фото видны тарелка, цвет и примерный объём, но соус, масло и плотность продуктов часто спрятаны внутри блюда. Список ингредиентов закрывает состав, а масса порции задаёт масштаб. Эти три источника дополняют друг друга: по одной картинке трудно понять, 150 г риса на тарелке или 400 г.
"""
    ),
    code(
        "Масса как признак: корреляция и простая линейная оценка",
        """
train_df_eda = dish[dish["split"] == "train"]
test_df_eda = dish[dish["split"] == "test"]

fig, ax = plt.subplots(figsize=(5.5, 4.2))
ax.scatter(
    train_df_eda["total_mass"],
    train_df_eda["total_calories"],
    s=10,
    alpha=0.35,
    label="train",
)
ax.scatter(
    test_df_eda["total_mass"],
    test_df_eda["total_calories"],
    s=12,
    alpha=0.45,
    label="test",
)
ax.set_xlabel("Масса, г")
ax.set_ylabel("Калории, ккал")
ax.set_title("Калорийность растёт вместе с массой")
ax.legend()
plt.tight_layout()
plt.show()

reg = LinearRegression().fit(
    train_df_eda[["total_mass"]], train_df_eda["total_calories"]
)
mass_pred = reg.predict(test_df_eda[["total_mass"]])
mass_mae = mean_absolute_error(test_df_eda["total_calories"], mass_pred)
median_mae = mean_absolute_error(
    test_df_eda["total_calories"],
    np.full(len(test_df_eda), train_df_eda["total_calories"].median()),
)
print(f"линейная оценка только по массе, MAE на test = {mass_mae:.2f} ккал")
print(f"константа = медиана train, MAE на test = {median_mae:.2f} ккал")
print(f"коэффициенты: calories ≈ {reg.coef_[0]:.4f} * mass + {reg.intercept_:.2f}")
print("total_mass есть в dish.csv и для train, и для test, целевая калорийность в признак не входит.")
""",
    ),
    md(
        """
Линейная модель только по массе даёт на test MAE 104.57 ккал, медианный прогноз — 167.34 ккал. Масса полезный и честный признак: она записана в `dish.csv` для обоих сплитов и не является калорийностью. Одной массы мало для порога 50 ккал, потому что кабачки и лосось одной массы отличаются по плотности калорий. Поэтому в модель идут фото, названия ингредиентов и масса; сеть учит остаток относительно линейной оценки по массе, а коэффициенты этой прямой считаются только по train.
"""
    ),
    md(
        """
### Видение решения

Задачу решаем как мультимодальную регрессию. EfficientNet-B0 читает `rgb.png`, DistilBERT читает строку названий ингредиентов, масса проходит через свою проекцию, дальше общая линейная голова с одним выходом без активации. Лосс — `L1Loss`, он совпадает со смыслом целевой MAE.

Аугментации оставляем слабыми: горизонтальный флип, небольшой сдвиг/поворот и лёгкий ColorJitter. Сильная геометрия и цветовые искажения легко ломают вид еды и не добавляют полезного разнообразия.

При обучении смотрим MAE на train и на val. Val отрезаем от train (доля задана в конфиге), test оставляем только для финальной оценки. Чекпоинт выбираем по лучшему val MAE, ранняя остановка тоже смотрит на val. Целевой ориентир на test — MAE ниже 50 ккал.
"""
    ),
    md("## Этап 2. Пайплайн обучения"),
    code(
        "Проверка датасета, пути к фото и состава батча",
        """
example_id = str(dish.iloc[0]["dish_id"])
print("шаблон пути:", image_path_for_dish(DATA_ROOT, example_id))
print("файл на диске:", Path(image_path_for_dish(DATA_ROOT, example_id)).is_file())

train_df, val_df, test_df = split_train_val_test(
    dish, val_fraction=cfg.VAL_FRACTION, seed=cfg.SEED
)
print("размеры train/val/test:", len(train_df), len(val_df), len(test_df))
print("пересечение train и test:", len(set(train_df["dish_id"]) & set(test_df["dish_id"])))
print("пересечение val и test:", len(set(val_df["dish_id"]) & set(test_df["dish_id"])))

tokenizer = load_tokenizer(cfg)
preview = CaloriesDataset(
    train_df.head(4),
    get_eval_transforms(cfg.IMAGE_SIZE),
    tokenizer=tokenizer,
    max_length=cfg.MAX_LENGTH,
    mass_mean=float(train_df["total_mass"].mean()),
    mass_std=float(train_df["total_mass"].std(ddof=0) or 1.0),
)
batch = collate_calories([preview[i] for i in range(4)])
print("image batch:", tuple(batch["image"].shape))
print("input_ids:", tuple(batch["input_ids"].shape))
print("calories:", batch["calories"].tolist())
print("пример текста:", batch["text"][0][:120])
""",
    ),
    md(
        """
Путь к фото собирается как `data/images/<dish_id>/rgb.png`, файл на диске находится. Val отделён от train, test в эти две части не входит. Батч из четырёх примеров даёт тензор изображений и уже токенизированный текст, дальше этот же контракт использует `train`.
"""
    ),
    md(
        """
Код датасета, аугментаций, модели, seed, метрик и функции `train` лежит в `scripts/dataset.py`, `scripts/utils.py` и `scripts/config.py`. Оптимизатор AdamW получает отдельные группы для текстового энкодера, энкодера изображения, проекций, головы и проекции массы. Голова — `Linear(..., 1)` без активации, лосс — `L1Loss`, размер батча равен 4.
"""
    ),
    md("## Этап 3. Обучение модели"),
    code(
        "Запуск train по конфигу",
        """
print("конфиг обучения:", CONFIG_PATH)
result = train(CONFIG_PATH)
print("лучшая val MAE:", round(float(result["val_mae"]), 2))
print("лучшая эпоха:", result["best_epoch"])
print("история val MAE:", [round(x, 2) for x in result["history"]["val_mae"]])

history = result["history"]
fig, ax = plt.subplots(figsize=(6.2, 3.6))
epochs = np.arange(1, len(history["val_mae"]) + 1)
ax.plot(epochs, history["train_mae"], marker="o", label="train MAE")
ax.plot(epochs, history["val_mae"], marker="o", label="val MAE")
ax.set_xlabel("эпоха")
ax.set_ylabel("MAE, ккал")
ax.set_title("Ход обучения")
ax.legend()
plt.tight_layout()
plt.show()
""",
    ),
    md(
        """
Обучение пишет в stdout MAE по эпохам и сохраняет лучший чекпоинт по val. Число эпох ограничено 18, ранняя остановка срабатывает после 5 эпох без улучшения val. Test на этом шаге не участвует ни в шаге градиента, ни в выборе эпохи. Итоговые числа появятся после прогона на GPU: по ним будет видно, хватило ли разморозки энкодеров и признака массы.
"""
    ),
    md("## Этап 4. Проверка качества на test"),
    code(
        "Инференс сохранённой модели и MAE на test",
        """
model, cfg_loaded, ckpt = load_model_from_checkpoint(cfg.CHECKPOINT_PATH, DEVICE)
tokenizer = load_tokenizer(cfg_loaded)
dish = load_dish_table(cfg_loaded.DATA_ROOT)
_, _, test_df = split_train_val_test(
    dish, val_fraction=cfg_loaded.VAL_FRACTION, seed=cfg_loaded.SEED
)
test_loader = build_eval_loader(
    test_df,
    cfg_loaded,
    tokenizer,
    mass_mean=float(ckpt["mass_mean"]),
    mass_std=float(ckpt["mass_std"]),
)
test_mae = evaluate(model, test_loader, DEVICE)
print(f"TEST MAE = {test_mae:.2f} ккал")
print("порог 50 ккал достигнут:" , bool(test_mae < 50))
print("val MAE из чекпоинта:", round(float(ckpt.get("val_mae", float("nan"))), 2))
print("лучшая эпоха:", ckpt.get("best_epoch"))
""",
    ),
    md(
        """
Финальная метрика считается только на test после загрузки чекпоинта с диска. Если MAE окажется ниже 50 ккал, модель проходит целевой порог. Если нет, разбор крупных ошибок ниже покажет, какие блюда тянут среднее вверх.
"""
    ),
    code(
        "Топ-5 блюд с самой большой ошибкой",
        """
pred_df = predict_loader(model, test_loader, DEVICE)
top5 = top_k_errors(pred_df, k=5)
print(top5[["dish_id", "y_true", "y_pred", "abs_err", "mass"]].to_string(index=False))

id2path = dish.set_index("dish_id")["image_path"].to_dict()
fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
for ax, (_, row) in zip(axes, top5.iterrows()):
    ax.imshow(Image.open(id2path[row["dish_id"]]).convert("RGB"))
    ax.set_title(
        f"факт {row['y_true']:.0f} / прогноз {row['y_pred']:.0f}\\n"
        f"|ошибка| {row['abs_err']:.0f}\\n{row['ingredients_text'][:34]}",
        fontsize=7,
    )
    ax.axis("off")
plt.suptitle("Топ-5 ошибок на test")
plt.tight_layout()
plt.show()

for i, row in top5.iterrows():
    print(f"#{i + 1} {row['dish_id']}")
    print(f"  ингредиенты: {row['ingredients_text']}")
    print(
        f"  факт={row['y_true']:.1f}  прогноз={row['y_pred']:.1f}  "
        f"|ошибка|={row['abs_err']:.1f}  масса={row['mass']:.1f}"
    )
""",
    ),
    md(
        """
### Разбор причин ошибок

Крупные промахи обычно собираются вокруг нескольких причин. Масса порции нетипична для такого состава: на фото тарелка выглядит обычно, а граммовка сильно сдвигает калории. В составе есть редкие или смешанные продукты, которых мало в train, поэтому текстовая ветка опирается на слабый сигнал. На снимке плохо видны масло, соус или сыр — они почти не меняют картинку, но заметно поднимают калорийность. Иногда кадр обрезан или затемнён, и энкодер изображения теряет объём порции.

После прогона сюда нужно перенести конкретные блюда из таблицы топ-5: для каждого сверить фото, список продуктов, массу и пару факт/прогноз. Если итоговая MAE на test всё ещё выше 50 ккал, эти примеры задают, что усиливать дальше: устойчивость к редким ингредиентам, учёт скрытых калорийных добавок или более аккуратную работу с хвостом больших порций.
"""
    ),
]


def main() -> None:
    notebook = new_notebook(
        cells=CELLS,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
    )
    out = ROOT / "notebook.ipynb"
    nbformat.write(notebook, out)
    print(f"записан {out}")


if __name__ == "__main__":
    main()
