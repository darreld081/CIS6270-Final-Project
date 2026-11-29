"""Train an unconditional masked-DFM base denoiser with validation checkpointing.

Selects the checkpoint with lowest validation masked cross-entropy on chr2
(Section 4.3 of the project outline) while keeping chr1 strictly held out for
final test evaluation. Writes a reproducibility manifest and run config to
``--out-dir``.

Example:
    python scripts/train_base.py --seed 0 --epochs 200 --out-dir runs/base_seed0
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dfm.data import build_splits_with_manifest, download, load_table
from dfm.model import DEFAULT_DILATIONS
from dfm.module import MaskedDFM


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "base_seed0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--kernel-size", type=int, default=9)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--no-center-logits", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pl.seed_everything(args.seed, workers=True)

    raw_path = download(args.raw_dir)
    frame = load_table(raw_path)
    splits, manifest = build_splits_with_manifest(frame, raw_path=raw_path)

    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    train_loader = DataLoader(
        torch.from_numpy(splits["train"]).long(),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(splits["train"]) >= args.batch_size,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        torch.from_numpy(splits["val"]).long(),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
    )

    module = MaskedDFM(
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        kernel_size=args.kernel_size,
        dilations=DEFAULT_DILATIONS,
        center_logits=not args.no_center_logits,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_seed=args.val_seed,
    )

    checkpoint_cb = ModelCheckpoint(
        dirpath=args.out_dir,
        filename="best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )

    precision = "bf16-mixed" if torch.cuda.is_available() else "32-true"
    val_check_interval = (
        args.max_steps
        if 0 < args.max_steps < len(train_loader)
        else 1.0
    )
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        max_steps=args.max_steps,
        val_check_interval=val_check_interval,
        gradient_clip_val=args.grad_clip,
        precision=precision,
        logger=False,
        callbacks=[checkpoint_cb],
        enable_model_summary=True,
    )

    start = time.perf_counter()
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    elapsed_sec = time.perf_counter() - start

    best_score = (
        float(checkpoint_cb.best_model_score.item())
        if checkpoint_cb.best_model_score is not None
        else None
    )

    run_config = {
        "git_commit": _git_commit(),
        "seed": args.seed,
        "val_seed": args.val_seed,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim,
        "kernel_size": args.kernel_size,
        "dilations": list(DEFAULT_DILATIONS),
        "center_logits": not args.no_center_logits,
        "precision": precision,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_seconds": round(elapsed_sec, 2),
        "best_val_loss": best_score,
        "best_checkpoint": str(checkpoint_cb.best_model_path),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "pytorch_lightning": pl.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (args.out_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"Training finished in {elapsed_sec:.1f}s | "
        f"best val_loss={best_score} | saved to {checkpoint_cb.best_model_path}"
    )


if __name__ == "__main__":
    main()
