"""UI state fixtures without starting a Streamlit server."""
from unittest.mock import MagicMock

import pytest


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


@pytest.fixture
def views(monkeypatch):
    from ui import user_mode
    from ui.admin_mode import panel_operational
    ui = MagicMock()
    ui.session_state = SessionState()
    monkeypatch.setattr(user_mode, "st", ui)
    monkeypatch.setattr(panel_operational, "st", ui)
    return user_mode, panel_operational, ui
