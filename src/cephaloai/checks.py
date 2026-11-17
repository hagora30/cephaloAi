from __future__ import annotations

from cephaloai.measurements import Measurement

# A lateral cephalogram covers roughly the whole head; these bounds are generous on purpose.
FIELD_OF_VIEW_MM = (100.0, 450.0)
SELLA_NASION_MM = (40.0, 120.0)


def plausibility_warnings(
    width: int,
    height: int,
    pixel_size_mm: float | None,
    measurements: list[Measurement],
) -> list[str]:
    if pixel_size_mm is None:
        return [
            "pixel_size_mm was not provided: distances in mm are null. Angles do not depend on it."
        ]
    warnings: list[str] = []
    span = max(width, height) * pixel_size_mm
    low, high = FIELD_OF_VIEW_MM
    if not low <= span <= high:
        warnings.append(
            f"At pixel_size_mm={pixel_size_mm:g} the image spans {span:.0f} mm; a lateral "
            f"cephalogram usually spans about {low:g}-{high:g} mm. Check the pixel size."
        )
    sn = next((m.value for m in measurements if m.name == "S-N length"), None)
    low, high = SELLA_NASION_MM
    if sn is not None and not low <= sn <= high:
        warnings.append(
            f"S-N length is {sn:g} mm, outside {low:g}-{high:g} mm. "
            "Either the pixel size or the landmark detection is wrong."
        )
    return warnings
