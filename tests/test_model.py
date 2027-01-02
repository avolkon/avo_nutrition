"""Тесты модели и оптимизатора."""

import torch

from scripts.config import Config, apply_fast_mode
from scripts.utils import MultimodalCalorieModel, build_optimizer, set_seed


def _fast_cfg() -> Config:
    cfg = apply_fast_mode(Config())
    cfg.PRETRAINED = False
    cfg.USE_MASS = True
    return cfg


def test_model_output_shape() -> None:
    set_seed(0)
    cfg = _fast_cfg()
    model = MultimodalCalorieModel(cfg)
    model.eval()
    batch = 3
    image = torch.zeros(batch, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
    input_ids = torch.ones(batch, cfg.MAX_LENGTH, dtype=torch.long)
    attention_mask = torch.ones(batch, cfg.MAX_LENGTH, dtype=torch.long)
    mass_norm = torch.zeros(batch)
    with torch.no_grad():
        out = model(image, input_ids, attention_mask, mass_norm=mass_norm)
    assert tuple(out.shape) == (batch, 1)


def test_optimizer_contains_all_groups() -> None:
    cfg = _fast_cfg()
    model = MultimodalCalorieModel(cfg)
    optimizer = build_optimizer(model, cfg)
    grouped = []
    for group in optimizer.param_groups:
        grouped.extend(list(group["params"]))
    grouped_ids = {id(p) for p in grouped}

    parts = {
        "text_encoder": model.text_encoder,
        "image_encoder": model.image_encoder,
        "text_projection": model.text_projection,
        "image_projection": model.image_projection,
        "classifier": model.classifier,
        "mass_projection": model.mass_projection,
    }
    for name, module in parts.items():
        params = [p for p in module.parameters() if p.requires_grad]
        assert params, f"нет обучаемых параметров у {name}"
        missing = [p for p in params if id(p) not in grouped_ids]
        assert not missing, f"параметры {name} не попали в оптимизатор"

    # В оптимизаторе должны быть отдельные группы энкодеров, проекций и головы.
    assert len(optimizer.param_groups) >= 5
