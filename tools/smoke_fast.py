"""CPU-smoke: FAST-режим на синтетике, один короткий прогон train."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["NUTRITION_FAST"] = "1"

from scripts.config import Config, apply_fast_mode
from scripts.dataset import make_synthetic_dataset
from scripts.utils import evaluate, load_tokenizer, train, build_eval_loader


def main() -> None:
    work = ROOT / "artifacts" / "fast_smoke"
    data_root = work / "data"
    make_synthetic_dataset(data_root, n_train=8, n_test=4, seed=42)
    cfg = apply_fast_mode(Config())
    cfg.DATA_ROOT = str(data_root)
    cfg.CHECKPOINT_PATH = str(work / "best_model.pt")
    cfg.ARTIFACTS_DIR = str(work)
    result = train(cfg)
    tokenizer = result["tokenizer"] or load_tokenizer(result["cfg"])
    test_loader = build_eval_loader(
        result["test_df"],
        result["cfg"],
        tokenizer,
        result["mass_mean"],
        result["mass_std"],
    )
    test_mae = evaluate(result["model"], test_loader, result["device"])
    print(f"FAST smoke test_mae={test_mae:.2f}")
    print("FAST smoke OK")


if __name__ == "__main__":
    main()
