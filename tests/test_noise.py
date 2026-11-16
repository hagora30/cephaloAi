import json
from pathlib import Path

import pytest

from cephaloai.data.noise import machine_noise, main


def test_noise_is_summarised_per_machine_in_mm(mini_aariz: Path) -> None:
    result = machine_noise(mini_aariz)
    assert list(result) == ["ART Plus"]
    stats = result["ART Plus"]
    assert stats["images"] == 3.0
    # every junior/senior pair differs by exactly 1 px = 0.1 mm in the synthetic dataset
    assert stats["mean_mm"] == pytest.approx(0.1)
    assert stats["median_mm"] == pytest.approx(0.1)
    assert stats["p95_mm"] == pytest.approx(0.1)
    assert stats["pct_above_2mm"] == 0.0
    assert stats["mean_excl_contested_mm"] == pytest.approx(0.1)


def test_cli_prints_a_table_next_to_model_metrics(mini_aariz: Path, tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"per_machine": {"ART Plus": {"mre": 1.23}}}), encoding="utf-8")
    assert main([str(mini_aariz), "--metrics", str(metrics)]) == 0
