"""The closed-form write must reproduce informed states exactly when lam -> 0,
leave inputs orthogonal (in C^-1) to the written keys unchanged, and avoid
previously written keys when protection is on."""
import os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
from infra.model import GPT                                   # noqa: E402
from lalgo.consolidation import ConsolidatedReading, gather    # noqa: E402


def _model():
    torch.manual_seed(0)
    return GPT(vocab=50, d=32, n_layers=3, n_heads=4, d_ff=64).eval()


def test_single_layer_write_is_exact():
    m = _model()
    C = [torch.eye(64) for _ in range(3)]
    cr = ConsolidatedReading(m, layers=[1], C=C, lam=1e-6)
    inf = torch.randint(1, 50, (4, 9))
    un = torch.randint(1, 50, (4, 3))
    pi, pu = torch.full((4,), 8), torch.full((4,), 2)
    target, _ = gather(m, inf, pi)
    cr.write(inf, pi, un, pu)
    after, _ = gather(m, un, pu)
    assert torch.allclose(after[1], target[1], atol=1e-3), (after[1] - target[1]).abs().max()


def test_multi_layer_write_reaches_top_layer_target():
    m = _model()
    C = [torch.eye(64) for _ in range(3)]
    cr = ConsolidatedReading(m, layers=[0, 1, 2], C=C, lam=1e-6)
    inf = torch.randint(1, 50, (3, 7))
    un = torch.randint(1, 50, (3, 2))
    pi, pu = torch.full((3,), 6), torch.full((3,), 1)
    target, _ = gather(m, inf, pi)
    cr.write(inf, pi, un, pu)
    after, _ = gather(m, un, pu)
    assert torch.allclose(after[2], target[2], atol=1e-3)


def test_protection_shrinks_response_to_old_keys():
    m = _model()
    C = [torch.eye(64) for _ in range(3)]
    cr = ConsolidatedReading(m, layers=[1], C=C, lam=1e-6, protect=1e3)
    un = torch.randint(1, 50, (2, 3))
    pu = torch.full((2,), 2)
    _, keys = gather(m, un, pu)
    cr._absorb(1, keys[1])
    k = keys[1][0]
    plain = k @ C[1].inverse() @ k
    protected = k @ cr.Cinv[1] @ k
    assert protected < 0.01 * plain


if __name__ == "__main__":
    test_single_layer_write_is_exact()
    test_multi_layer_write_reaches_top_layer_target()
    test_protection_shrinks_response_to_old_keys()
    print("ok")
