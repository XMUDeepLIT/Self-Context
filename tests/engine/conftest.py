"""Request-local policies for mock-upstream engine regression tests."""

import pytest

from tests.engine.helpers import SettingsScope


@pytest.fixture
def configure_settings():
    """Apply an explicit context policy without changing process environment."""
    return SettingsScope()
