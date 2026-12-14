import re

import pytest

from ova.bus import STATES, orb_html

HTML = orb_html().decode()
THEMES = ["ember", "sage", "dusk", "lagoon", "sand", "frost"]


def test_every_state_and_theme_is_defined():
    for s in STATES:
        assert f"['{s}'," in HTML, s
        assert re.search(rf"\b{s}:\{{power:", HTML), s
    for t in THEMES:
        assert f"html[data-theme={t}]" in HTML and f"{t}:[[" in HTML, t


def test_event_source_is_limited_to_this_machine():
    assert "/^\\/[a-z]+$/.test(source)" in HTML
    assert "/^http:\\/\\/127\\.0\\.0\\.1:\\d+\\//.test(source)" in HTML


def test_no_external_resources():
    assert not re.search(r"""(src|href)=["']https?:""", HTML)


def test_renders_every_state_without_errors(tmp_path):
    pw = pytest.importorskip("playwright.sync_api")
    errors = []
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except pw.Error as e:   # no browser installed: not a failure of the orb
            pytest.skip(f"no Chromium for Playwright: {e}")
        page = browser.new_page(viewport={"width": 400, "height": 400})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.set_content(HTML)
        for t in THEMES:
            for s in STATES:
                page.evaluate(f"orb.theme('{t}'); orb.state('{s}')")
                page.wait_for_timeout(30)
        lit = page.evaluate("""() => { const c = document.getElementById('orb');
            const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
            let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++; return n; }""")
        browser.close()
    assert errors == []
    assert lit > 1000
