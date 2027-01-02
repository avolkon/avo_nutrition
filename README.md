# Предсказание калорийности блюд

Проект Яндекс Практикума: по фотографии блюда, списку ингредиентов и массе порции предсказать калорийность. На отложенной выборке `test` модель получила среднюю абсолютную ошибку 44.64 ккал при целевом пороге 50 ккал. Два одинаковых запуска дали одинаковые метрики.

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

Веса модели в репозитории не хранятся. Путь к файлу задаётся в конфиге, по умолчанию это `artifacts/best_model.pt`. Рядом сохраняется `artifacts/config.json`.

## Как запустить

Локально:

```bash
python -m pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Ноутбук ищет модули рядом с собой, готовит `data/` и вызывает `train` с конфигом. Для полного обучения нужен GPU.

На Kaggle откройте `notebooks_kaggle/avo_nutrition_kaggle.ipynb`, включите Accelerator: GPU T4 и Internet: On. Данные скачиваются с Яндекс Диска автоматически, если их ещё нет во входных данных. Первые ячейки записывают модули, дальше код совпадает со сдаточным ноутбуком.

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

EDA: 3262 блюда, из них 2755 train и 507 test, у всех есть `rgb.png`. Линейная оценка только по массе даёт на test MAE 104.57 ккал, медианный прогноз — 167.34 ккал.

Обучение шло на GPU T4, 18 эпох, batch size 4. Лучшая ошибка на val равна 35.40 ккал на эпохе 15. Итоговая MAE на test равна 44.64 ккал. Два одинаковых запуска дали одинаковые результаты. Разбор пяти самых тяжёлых блюд сохранён в `notebook.ipynb`.
