import math
from typing import Any

from cephaloai.registry import epoch_metrics, hyperparameters, model_card, report_metrics

CONFIG = {
    "backbone": "hrnet_w32",
    "epochs": "60",
    "lr": "0.0005",
    "manifest": "/kaggle/input/x/manifest.csv",  # machine-specific: must not be logged
}
REPORT: dict[str, Any] = {
    "split": "test",
    "n_images": 150,
    "official": {"mre": 1.09, "sdr_2": 87.4, "n": 4350.0},
    "clean": {"mre": 1.08, "sdr_2": 87.5, "n": 4343.0},
    "per_landmark_mre_mm": {"A": 0.85, "N`": 1.04, "R": None},
    "per_machine": {
        "ART Plus": {"n_images": 55.0, "mre": 1.41, "sdr_2": 81.8},
        "Hyperion X5": {"n_images": 21.0, "mre": 0.43, "sdr_2": 99.5},
        "Rotograph EVO": {"n_images": 13.0, "mre": 1.87, "sdr_2": 68.3},
        "Smart3D": {"n_images": 9.0, "mre": 0.43, "sdr_2": 99.6},
    },
}


def test_only_training_hyperparameters_are_logged() -> None:
    logged = hyperparameters(CONFIG)
    assert logged == {"backbone": "hrnet_w32", "epochs": "60", "lr": "0.0005"}


def test_epoch_history_becomes_steps_without_non_finite_values() -> None:
    history = [
        {"epoch": 0.0, "train_loss": 0.05, "valid_mre": 12.0},
        {"epoch": 1.0, "train_loss": 0.04, "valid_mre": math.nan},
    ]
    steps = epoch_metrics(history)
    assert [step for step, _ in steps] == [0, 1]
    assert steps[0][1] == {"train_loss": 0.05, "valid_mre": 12.0}
    assert steps[1][1] == {"train_loss": 0.04}


def test_report_metrics_use_safe_names_and_skip_missing_values() -> None:
    flat = report_metrics(REPORT, "test")
    assert flat["test_mre"] == 1.09
    assert flat["test_clean_sdr_2"] == 87.5
    assert flat["test_machine_ART_Plus_mre"] == 1.41
    assert flat["test_landmark_N_st_mre_mm"] == 1.04  # the backtick is not a legal metric char
    assert "test_landmark_R_mre_mm" not in flat  # None is skipped, never logged as NaN
    assert all(name.replace("_", "").replace(".", "").isalnum() for name in flat)


def test_model_card_states_scope_limits_and_weakest_machines() -> None:
    card = model_card(CONFIG, REPORT, epoch=59)
    assert card["model"]["selected_epoch"] == 59
    assert card["evaluation"]["weakest_machines"] == ["Rotograph EVO", "ART Plus"]
    assert set(card["evaluation"]["strongest_machines"]) == {"Hyperion X5", "Smart3D"}
    assert any("single-center" in item for item in card["limitations"])
    assert "Not a medical device" in card["intended_use"]
    assert "not yet recorded" in card["provenance"]["license_status"]
    assert "/kaggle" not in str(card)  # no machine-specific paths leak into the card
