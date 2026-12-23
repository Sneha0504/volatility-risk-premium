"""Save PNG screenshots of the dashboard for the README.

This renders docs/index.html in a headless browser, waits for the Plotly charts
to draw, and writes one image per panel plus a full-page overview into
docs/screenshots/. It is a one-off helper for the README, not part of the
pipeline, so it is not wired into run_all.py and playwright is not a project
dependency. To use it:

    .venv/bin/pip install playwright
    .venv/bin/playwright install chromium
    .venv/bin/python scripts/screenshot_dashboard.py
"""

import pathlib
import time

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "index.html"
OUT = ROOT / "docs" / "screenshots"

# Section index (1-based) in the dashboard -> output file name.
PANELS = {
    1: "01_forecast_skill.png",
    2: "02_volatility_risk_premium.png",
    3: "03_backtest.png",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        # Use the system Google Chrome so no browser download is needed.
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(
            viewport={"width": 1250, "height": 1000},
            device_scale_factor=2,
        )
        page.goto(PAGE.as_uri())
        # Wait for the Plotly CDN to load and the charts to be created and drawn.
        page.wait_for_load_state("networkidle")
        page.wait_for_selector("#equity .main-svg")
        time.sleep(2)

        # Full-page overview.
        page.screenshot(path=str(OUT / "00_overview.png"), full_page=True)

        # One image per chart panel.
        sections = page.query_selector_all("section")
        for idx, name in PANELS.items():
            sections[idx - 1].screenshot(path=str(OUT / name))
            print("wrote", OUT / name)

        browser.close()
    print("done")


if __name__ == "__main__":
    main()
