import os
from pathlib import Path

import numpy as np
import pytest

from breath_gate.config import Run, read_config
from breath_gate.data.audit import audit, prepare
from breath_gate.models.base import Spec
from breath_gate.models.pipeline import build


def test_gru_round_trip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from breath_gate.models.neural import pinball

    assert pinball(
        torch.zeros(1, 1, 1), torch.ones(1, 1), torch.tensor([0.1])
    ).item() == pytest.approx(0.1)
    cfg = read_config()
    cfg["neural"]["epochs"] = 1
    cfg["models"]["samples_per_record"] = 4
    run = Run(cfg, tmp_path, tmp_path / "unused", True)
    audit(run)
    prepare(run)
    (tmp_path / "models").mkdir()
    x = np.arange(250, dtype=float)[None, :]
    fitted = build(run, Spec("gru", 10), fit=True).predict(x)
    rebuilt = build(run, Spec("gru", 10)).predict(x)
    assert fitted.quantiles.shape == (1, 2, 7)
    np.testing.assert_array_equal(fitted.quantiles, rebuilt.quantiles)
    assert np.all(np.diff(rebuilt.quantiles, axis=-1) >= 0)


@pytest.mark.skipif(
    not os.environ.get("BREATH_CHRONOS_DIR"), reason="requires pinned local weights"
)
def test_chronos_independent_contexts(tmp_path: Path) -> None:
    pytest.importorskip("chronos")
    cfg = read_config()
    run = Run(cfg, tmp_path, tmp_path / "unused", True)
    m = build(run, Spec("chronos", 10))
    x = np.random.default_rng(42).standard_normal((2, 250))
    q = m.predict(x).quantiles
    x[1] += 10000
    np.testing.assert_allclose(q[0], m.predict(x).quantiles[0], atol=1e-4)
    assert q.shape == (2, 2, 7)
