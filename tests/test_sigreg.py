import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loss import SIGReg


@pytest.mark.parametrize(
    "input_dtype,expected_out_dtype",
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
    ],
)
@pytest.mark.parametrize("module_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_sigreg_forward_backward_across_dtypes(input_dtype, expected_out_dtype, module_dtype):
    sigreg = SIGReg(knots=17, num_proj=32).to(dtype=module_dtype)
    proj = torch.randn(3, 8, 16, dtype=input_dtype, requires_grad=True)

    loss = sigreg(proj)

    assert loss.ndim == 0
    assert loss.dtype == expected_out_dtype
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0

    loss.backward()
    assert proj.grad is not None
    assert proj.grad.dtype == input_dtype
    assert torch.isfinite(proj.grad).all()


def test_sigreg_matches_float32_under_autocast_and_direct_bf16():
    torch.manual_seed(0)
    proj_fp32 = torch.randn(3, 16, 32)
    proj_bf16 = proj_fp32.to(torch.bfloat16)
    sigreg = SIGReg(knots=17, num_proj=64)

    torch.manual_seed(42)
    ref = sigreg(proj_fp32)

    torch.manual_seed(42)
    out_bf16 = sigreg(proj_bf16)

    assert out_bf16.dtype == torch.float32
    assert torch.allclose(out_bf16, ref, rtol=1e-2, atol=1e-2)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.manual_seed(42)
        out_ac = sigreg(proj_bf16)
    assert torch.isfinite(out_ac)


def test_sigreg_normalize_by_n_scaling():
    torch.manual_seed(0)
    proj = torch.randn(2, 12, 8, dtype=torch.bfloat16)
    sig_unnorm = SIGReg(knots=17, num_proj=32, normalize_by_n=False)
    sig_norm = SIGReg(knots=17, num_proj=32, normalize_by_n=True)

    torch.manual_seed(7)
    loss_unnorm = sig_unnorm(proj)
    torch.manual_seed(7)
    loss_norm = sig_norm(proj)

    assert torch.allclose(loss_unnorm, loss_norm * proj.size(-2), rtol=1e-5, atol=1e-6)


def test_sigreg_zero_norm_direction_guard(monkeypatch):
    sigreg = SIGReg(knots=17, num_proj=4)
    proj = torch.randn(2, 6, 4, requires_grad=True)

    def zero_col_randn(*size, **kwargs):
        out = torch.ones(*size, **kwargs)
        out[:, 0] = 0.0
        return out

    monkeypatch.setattr(torch, "randn", zero_col_randn)
    loss = sigreg(proj)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(proj.grad).all()


def test_sigreg_gradcheck_float64():
    sigreg = SIGReg(knots=9, num_proj=8)
    proj = torch.randn(2, 4, 5, dtype=torch.float64, requires_grad=True)

    def fn(x):
        torch.manual_seed(123)
        return sigreg(x)

    assert torch.autograd.gradcheck(fn, (proj,))
