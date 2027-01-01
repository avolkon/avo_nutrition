"""Тесты датасета: замена id ингредиентов и путь к rgb.png."""

from pathlib import Path

from scripts.dataset import (
    CaloriesDataset,
    get_eval_transforms,
    image_path_for_dish,
    ingredients_to_text,
    load_dish_table,
    make_synthetic_dataset,
    parse_ingredient_ids,
    split_train_val_test,
)


def test_ingredient_ids_replaced_with_names(tmp_path: Path) -> None:
    make_synthetic_dataset(tmp_path, n_train=4, n_test=2, seed=0)
    dish = load_dish_table(tmp_path)
    raw = "ingr_0000000122;ingr_0000000026"
    mapping = {122: "salmon", 26: "zucchini"}
    assert parse_ingredient_ids(raw) == [122, 26]
    assert ingredients_to_text(raw, mapping) == "salmon, zucchini"
    sample = dish.loc[dish["ingredients"] == raw, "ingredients_text"]
    assert not sample.empty
    assert sample.iloc[0] == "salmon, zucchini"


def test_image_path_template(tmp_path: Path) -> None:
    make_synthetic_dataset(tmp_path, n_train=2, n_test=1, seed=1)
    dish_id = "dish_0000"
    expected = str(tmp_path / "images" / dish_id / "rgb.png")
    # Шаблон задания: data/images/<dish_id>/rgb.png
    assert image_path_for_dish("data", dish_id) == "data/images/dish_0000/rgb.png"
    dish = load_dish_table(tmp_path)
    row = dish.loc[dish["dish_id"] == dish_id].iloc[0]
    assert row["image_path"] == expected
    assert Path(row["image_path"]).is_file()

    dataset = CaloriesDataset(
        dish.head(1),
        get_eval_transforms(32),
        tokenizer=None,
        max_length=8,
    )
    item = dataset[0]
    assert item["image"].shape[0] == 3
    assert item["dish_id"] == dish_id


def test_split_keeps_test_out_of_train(tmp_path: Path) -> None:
    make_synthetic_dataset(tmp_path, n_train=8, n_test=4, seed=2)
    dish = load_dish_table(tmp_path)
    train_df, val_df, test_df = split_train_val_test(dish, val_fraction=0.25, seed=42)
    train_ids = set(train_df["dish_id"])
    val_ids = set(val_df["dish_id"])
    test_ids = set(test_df["dish_id"])
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(val_ids)
    assert set(test_df["split"]) == {"test"}
    assert set(train_df["split"]) == {"train"}
    assert set(val_df["split"]) == {"train"}
