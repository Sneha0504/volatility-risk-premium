"""Light test that the dashboard generator produces a real, non-empty page.

It checks that build_dashboard writes a non-empty HTML file, loads Plotly, and
contains metric values pulled from the result CSVs (not hardcoded), so the page
stays in sync with the latest run.
"""

import os

import pandas as pd

from scripts.build_dashboard import TABLES_DIR, build, build_html


def test_dashboard_has_real_numbers_and_charts(tmp_path):
    html = build_html()
    assert len(html) > 5000

    # Plotly is loaded and the four charts are drawn.
    assert "cdn.plot.ly" in html
    assert html.count("Plotly.newPlot") == 4

    # The GARCH out-of-sample R-squared from the CSV appears in the page, so the
    # numbers come from the tables rather than being hardcoded.
    mm = pd.read_csv(os.path.join(TABLES_DIR, "model_metrics.csv")).set_index("model")
    garch_r2 = f"{float(mm.loc['garch', 'r2']):.3f}"
    assert garch_r2 in html

    # No em dashes and no AI attribution.
    assert "\u2014" not in html
    assert "claude" not in html.lower()

    # build() writes a non-empty file.
    out = build(out_path=str(tmp_path / "index.html"))
    assert os.path.getsize(out) > 5000
