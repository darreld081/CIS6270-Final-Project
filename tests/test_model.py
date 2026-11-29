from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dfm.alphabet import MASK_ID, NUM_BASES, SEQ_LENGTH
from dfm.model import CNNDenoiser
from dfm.module import MaskedDFM

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CKPT = REPO_ROOT / "checkpoints" / "base_dfm_20261127_020259.ckpt"


def test_cnn_denoiser_shapes_centering_and_gradients():
    model = CNNDenoiser(embed_dim=32, hidden_dim=32, dilations=(1, 4))
    x = torch.randint(0, MASK_ID + 1, (4, SEQ_LENGTH), dtype=torch.long)
    t = torch.rand(4)

    logits = model(x, t)
    assert logits.shape == (4, SEQ_LENGTH, NUM_BASES)
    assert torch.isfinite(logits).all()
    assert logits.mean(dim=-1).abs().max().item() < 1e-5

    logits.sum().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_masked_dfm_training_and_deterministic_validation_step():
    module = MaskedDFM(embed_dim=32, hidden_dim=32, dilations=(1, 4), val_seed=7)
    batch = torch.randint(0, NUM_BASES, (8, SEQ_LENGTH), dtype=torch.long)

    train_loss = module.training_step(batch, batch_idx=0)
    assert train_loss.ndim == 0 and torch.isfinite(train_loss)

    module.eval()
    with torch.no_grad():
        val_loss_1 = module.validation_step(batch, batch_idx=0)
        val_loss_2 = module.validation_step(batch, batch_idx=0)
    assert torch.isfinite(val_loss_1)
    assert torch.allclose(val_loss_1, val_loss_2)


@pytest.mark.skipif(not BASE_CKPT.exists(), reason="base DFM checkpoint not present")
def test_existing_checkpoint_loads_and_validates():
    module = MaskedDFM.load_from_checkpoint(BASE_CKPT, map_location="cpu")
    module.eval()
    batch = torch.randint(0, NUM_BASES, (2, SEQ_LENGTH), dtype=torch.long)
    with torch.no_grad():
        logits = module(batch, 0.5)
        val_loss = module.validation_step(batch, batch_idx=0)
    assert logits.shape == (2, SEQ_LENGTH, NUM_BASES)
    assert torch.isfinite(val_loss)
