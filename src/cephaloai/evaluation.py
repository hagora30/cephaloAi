from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cephaloai.data.records import Record
from cephaloai.metrics import per_landmark_mre, radial_errors_mm, summarize


@dataclass
class Evaluation:
    errors: NDArray[np.float64]  # (N, L) radial errors in mm
    keep: NDArray[np.bool_]  # (N, L) True where the landmark is NOT contested

    def metrics(self, prefix: str) -> dict[str, float]:
        """Flat metric dict, e.g. valid_mre, valid_sdr_2, valid_clean_mre, valid_clean_sdr_2."""
        result = {f"{prefix}_{key}": value for key, value in summarize(self.errors).items()}
        for key, value in summarize(self.errors, self.keep).items():
            result[f"{prefix}_clean_{key}"] = value
        return result

    def per_landmark(self) -> list[float | None]:
        """Mean error per landmark over non-contested samples (None where nothing remains)."""
        values = per_landmark_mre(self.errors, self.keep)
        return [None if np.isnan(v) else float(v) for v in values]


def build_evaluation(predictions: NDArray[np.float64], records: list[Record]) -> Evaluation:
    """predictions (N, L, 2) in ORIGINAL pixels, one row per record, in the same order."""
    truth = np.stack([record.landmarks for record in records])
    pixel_size = np.array([record.pixel_size_mm for record in records], dtype=np.float64)
    keep = np.stack([~record.contested for record in records])
    errors = np.asarray(radial_errors_mm(predictions, truth, pixel_size), dtype=np.float64)
    return Evaluation(errors, keep)
