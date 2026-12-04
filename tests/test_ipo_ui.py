from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from ui.ipo_pages import (
    render_ipo_discovery,
    render_ipo_research,
    render_ipo_results,
)


@pytest.mark.parametrize(
    "page",
    (render_ipo_discovery, render_ipo_research, render_ipo_results),
)
def test_ipo_pages_render_without_live_services(page):
    app = AppTest.from_string(
        f"from ui.ipo_pages import {page.__name__}\n{page.__name__}()"
    ).run()

    assert not app.exception
