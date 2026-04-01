import torch
import torch.nn as nn
import torch.nn.functional as F


class ToyModule(nn.Module):
    """
    Toy module used to validate test contracts:
    - has parameters + buffers (covers serialization via state_dict)
    - has common numeric layers (Linear/LayerNorm/GELU)
    - forward works on CPU/GPU and supports gradient checks
    """

    def __init__(self, in_features=16, out_features=8):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features, bias=True)
        self.res = nn.Linear(in_features, out_features, bias=False)
        self.norm = nn.LayerNorm(out_features)
        self.scale = nn.Parameter(torch.tensor(0.9))
        self.register_buffer("buf", torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc(x)
        y = self.norm(y)
        y = F.gelu(y)
        y = y * self.scale + self.res(x)
        # include buffer so state_dict roundtrip affects outputs
        return y * self.buf


def _assert_finite(t: torch.Tensor):
    assert torch.isfinite(t).all(), "Output contains NaN/Inf"


def test_determinism_forward(seeded, device):
    m = ToyModule().to(device).eval()

    x = torch.randn(4, 16, device=device)
    with torch.no_grad():
        y1 = m(x)
        y2 = m(x)

    _assert_finite(y1)
    assert torch.allclose(y1, y2, rtol=1e-6, atol=1e-7), "Forward is not deterministic (too different)"


def test_state_dict_roundtrip(seeded, device, tmp_path):
    m1 = ToyModule().to(device).eval()
    x = torch.randn(3, 16, device=device)

    y1 = m1(x)

    p = tmp_path / "model.pt"
    torch.save(m1.state_dict(), p)

    m2 = ToyModule().to(device).eval()
    m2.load_state_dict(torch.load(p, map_location=device))

    y2 = m2(x)
    _assert_finite(y2)
    assert torch.allclose(y1, y2, rtol=1e-6, atol=1e-7), "state_dict roundtrip changed outputs"


def test_noncontiguous_input_equivalence(seeded, device):
    m = ToyModule().to(device).eval()

    x_base = torch.randn(16, 4, device=device)  # (in, B)
    x_nc = x_base.t()  # (B, in), typically a non-contiguous view
    assert not x_nc.is_contiguous()

    y_nc = m(x_nc)
    y_c = m(x_nc.contiguous())

    _assert_finite(y_nc)
    assert torch.allclose(y_nc, y_c, rtol=1e-6, atol=1e-7), "Non-contiguous input produced different outputs"


def test_gradcheck_toymodule_cpu():
    """
    gradcheck is more stable on CPU with double.
    """

    m = ToyModule().double().cpu()

    x = torch.randn(2, 16, dtype=torch.double, requires_grad=True)

    def func(inp):
        return m(inp)

    torch.autograd.gradcheck(func, (x,), eps=1e-6, atol=1e-4, rtol=1e-4)

