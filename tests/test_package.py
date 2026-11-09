from importlib.metadata import version

import cephaloai


def test_version_matches_installed_metadata() -> None:
    """__version__ is the single source of truth; packaging metadata must agree with it."""
    assert cephaloai.__version__ == version("cephaloai")
