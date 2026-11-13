from pathlib import Path

import numpy as np

from cephaloai.data.cache import build_cache
from cephaloai.data.manifest import build_manifest, write_manifest
from cephaloai.data.preview import draw_landmarks, main
from cephaloai.data.records import read_manifest


def test_draw_landmarks_marks_normal_and_contested_points() -> None:
    image = np.zeros((20, 30), dtype=np.uint8)
    points = np.array([[10.0, 10.0], [20.0, 10.0]])
    canvas = np.asarray(draw_landmarks(image, points, np.array([False, True]), radius=3))
    assert canvas.shape == (20, 30, 3)
    assert tuple(canvas[10, 13]) == (60, 255, 60)  # right edge of the green circle
    assert tuple(canvas[10, 23]) == (255, 60, 60)  # right edge of the red circle


def test_preview_writes_one_image_per_machine(mini_aariz: Path, tmp_path: Path) -> None:
    manifest, cache, out = tmp_path / "m.csv", tmp_path / "c.npy", tmp_path / "out"
    write_manifest(build_manifest(mini_aariz), manifest)
    build_cache(mini_aariz, read_manifest(manifest), (32, 40), cache)
    assert main([str(manifest), str(cache), str(out)]) == 0
    assert [p.name for p in out.iterdir()] == ["ART_Plus_id_train.png"]
