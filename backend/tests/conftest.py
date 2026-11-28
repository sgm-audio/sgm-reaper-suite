"""Pytest session fixtures for deterministic WAV fixture bootstrap on cold checkouts."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from tests.fixtures.generate_fixtures import (
    DEFAULT_OUTPUT_DIR,
    GROUND_TRUTH,
    generate_all_fixtures,
)


@pytest.fixture(scope="session", autouse=True)
def ensure_wav_fixtures() -> Iterator[None]:
    """Auto-generate deterministic WAV fixtures on a cold checkout and clean up if created."""
    existed_dir = DEFAULT_OUTPUT_DIR.exists()
    missing = [name for name in GROUND_TRUTH if not (DEFAULT_OUTPUT_DIR / name).exists()]
    if missing:
        generate_all_fixtures(DEFAULT_OUTPUT_DIR)
    try:
        yield
    finally:
        for name in missing:
            fixture_path = DEFAULT_OUTPUT_DIR / name
            if fixture_path.exists():
                fixture_path.unlink()
        if not existed_dir and DEFAULT_OUTPUT_DIR.exists():
            try:
                DEFAULT_OUTPUT_DIR.rmdir()
            except OSError:
                pass
