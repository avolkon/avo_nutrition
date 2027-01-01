"""Тесты короткого обучения и изоляции test-сплита."""

from pathlib import Path

import torch

from scripts.config import Config, apply_fast_mode
from scripts.dataset import make_synthetic_dataset
from scripts.utils import load_model_from_checkpoint, train


def test_train_one_step_cpu_and_test_split_unused(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    ckpt = tmp_path / "artifacts" / "best_model.pt"
    make_synthetic_dataset(data_root, n_train=8, n_test=4, seed=3)

    cfg = apply_fast_mode(Config())
    cfg.DATA_ROOT = str(data_root)
    cfg.CHECKPOINT_PATH = str(ckpt)
    cfg.ARTIFACTS_DIR = str(tmp_path / "artifacts")
    cfg.MAX_STEPS = 1
    cfg.EPOCHS = 1
    cfg.DEVICE = "cpu"
    cfg.PRETRAINED = False

    result = train(cfg)
    assert ckpt.is_file()
    assert result["history"]["train_mae"]
    assert result["best_epoch"] == 1

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    train_ids = set(payload["train_ids"])
    val_ids = set(payload["val_ids"])
    test_ids = set(payload["test_ids"])
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(val_ids)

    model, loaded_cfg, _ = load_model_from_checkpoint(ckpt, torch.device("cpu"))
    assert loaded_cfg.BATCH_SIZE == cfg.BATCH_SIZE
    model.eval()
    image = torch.zeros(2, 3, loaded_cfg.IMAGE_SIZE, loaded_cfg.IMAGE_SIZE)
    ids = torch.ones(2, loaded_cfg.MAX_LENGTH, dtype=torch.long)
    mask = torch.ones(2, loaded_cfg.MAX_LENGTH, dtype=torch.long)
    mass = torch.zeros(2)
    with torch.no_grad():
        out = model(image, ids, mask, mass_norm=mass)
    assert tuple(out.shape) == (2, 1)
