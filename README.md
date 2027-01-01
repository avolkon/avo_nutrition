# Предсказание калорийности блюд

Проект Яндекс Практикума: по фотографии блюда, списку ингредиентов и массе порции предсказать калорийность. Целевой ориентир — MAE ниже 50 ккал на test-сплите.

## Структура

```text
.
├── data/                      # dish.csv, ingredients.csv, images/<dish_id>/rgb.png
├── scripts/
│   ├── config.py              # пути данных, путь сохранения модели, гиперпараметры
│   ├── dataset.py             # датасет, загрузчики, аугментации, скачивание архива
│   └── utils.py               # модель, train(config), seed, метрики, инференс
├── tools/
│   ├── build_kaggle_notebook.py
│   └── make_notebook.py
├── notebooks_kaggle/
│   └── avo_nutrition_kaggle.ipynb
├── tests/                     # pytest: датасет, модель, короткий train
├── notebook.ipynb             # EDA, обучение, инференс; импорт из scripts/
├── requirements.txt
└── README.md
```

Данные в репозиторий не входят. Архив: https://disk.yandex.ru/d/kz9g5msVqtahiw (`nutrition.zip`, 1 427 106 338 байт). После распаковки файлы лежат в `data/`.

Веса модели в git не коммитятся: файл больше 100 МБ. Чекпоинт пишется по пути из конфига, по умолчанию `artifacts/best_model.pt`. Рядом сохраняется `artifacts/config.json`.

## Как запустить

Локально:

```bash
python -m pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Ноутбук ищет `scripts/` рядом с собой, готовит `data/` и вызывает `train` с конфигом. Для полного обучения нужен GPU.

На Kaggle откройте `notebooks_kaggle/avo_nutrition_kaggle.ipynb`, включите Accelerator: GPU T4 x2 (или P100) и Internet: On, затем Run All. Первые ячейки записывают `scripts/*.py`, дальше код совпадает со сдаточным ноутбуком. Если датасет уже есть в `/kaggle/input`, он берётся оттуда; иначе архив скачивается с Яндекс Диска.

Повторно собрать Kaggle-ноутбук:

```bash
python tools/make_notebook.py
python tools/build_kaggle_notebook.py
```

Проверки без полного обучения:

```bash
pytest -q
NUTRITION_FAST=1 python tools/smoke_fast.py
```

`NUTRITION_FAST=1` включает короткий CPU-прогон на синтетике. Для сдачи этот режим должен быть выключен.

## Результаты

EDA: 3262 блюда, из них 2755 train и 507 test, у всех есть `rgb.png`. Корреляция калорий и массы 0.76. Линейная оценка только по массе даёт на test MAE 104.57 ккал, поэтому в модель дополнительно идут фото и названия ингредиентов, а масса используется как признак без утечки целевой переменной.

Полное обучение рассчитано на GPU T4, 18 эпох, batch size 4, ранняя остановка по val MAE. Итоговая MAE на test и разбор топ-5 ошибок появятся в `notebook.ipynb` после прогона.
