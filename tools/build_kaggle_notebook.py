"""Собирает самодостаточный Kaggle-ноутбук: scripts/*.py пишутся в первые ячейки."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_FILES = [
    "scripts/__init__.py",
    "scripts/config.py",
    "scripts/dataset.py",
    "scripts/utils.py",
]


def _writefile_source(rel_path: str, content: str) -> str:
    """Готовит код ячейки, которая записывает файл на диск."""
    return (
        "# @title Запись "
        + rel_path
        + "\n"
        + "from pathlib import Path\n"
        + f"Path({rel_path!r}).parent.mkdir(parents=True, exist_ok=True)\n"
        + f"Path({rel_path!r}).write_text({content!r}, encoding='utf-8')\n"
        + f"print('записан', {rel_path!r}, 'символов', len(Path({rel_path!r}).read_text(encoding='utf-8')))\n"
    )


def build_kaggle_notebook(
    source_notebook: Path,
    output_path: Path,
    root: Path = ROOT,
) -> Path:
    """Встраивает scripts/*.py в начало копии сдаточного ноутбука."""
    src = nbformat.read(source_notebook, as_version=4)
    cells = [
        new_markdown_cell(
            "## Подготовка модулей\n\n"
            "Следующие ячейки записывают `scripts/*.py` рядом с ноутбуком, "
            "чтобы обучение запускалось без отдельной загрузки репозитория."
        )
    ]
    for rel in SCRIPT_FILES:
        text = (root / rel).read_text(encoding="utf-8")
        cells.append(new_code_cell(_writefile_source(rel, text)))

    # Дальше идут те же ячейки, что и в сдаточном notebook.ipynb.
    cells.extend(src.cells)
    nb = new_notebook(cells=cells, metadata=src.metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка Kaggle-ноутбука")
    parser.add_argument(
        "--source",
        default=str(ROOT / "notebook.ipynb"),
        help="Сдаточный ноутбук с импортом из scripts/",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "notebooks_kaggle" / "avo_nutrition_kaggle.ipynb"),
        help="Куда сохранить самодостаточный ноутбук",
    )
    args = parser.parse_args()
    out = build_kaggle_notebook(Path(args.source), Path(args.output))
    print(f"Kaggle-ноутбук записан: {out}")


if __name__ == "__main__":
    main()
