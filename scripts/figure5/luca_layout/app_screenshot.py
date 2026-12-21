#!/usr/bin/env python
"""Screenshots of the app for the "Web interface" box of Luca's layout: the home page with the three applications
(Luca, 9 Dec 2026; used in the figure) and the screen-design page's power and cost grid (8 Dec version).

Starts the app headless (run_app.sh, bundled reference fits), opens the start page and clicks the sidebar link (opening
/screen-designs directly shows a "Page not found" popup), and saves the page at 2x and the grid crop:

    app_screenshot.py --out <dir>      # run with the perturbo-rc12 python on a compute node

Writes app.log, app_home_viewport.png, app_home.png (cropped), app_screen_designs_viewport.png and
app_screen_designs_grid.png. The crop boxes are in pixels of the 1440 x 1300 viewport at 2x; check them if a page changes.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GRID_CROP = (770, 1505, 1845, 2390)
HOME_CROP = (0, 160, 2731, 1290)     # sidebar, title and the three application cards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8597)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    from playwright.sync_api import sync_playwright
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")   # this env's streamlit
    log = open(args.out / "app.log", "w")
    app = subprocess.Popen(["bash", str(ROOT / "run_app.sh"), "--server.headless", "true", "--server.port", str(args.port),
                            "--browser.gatherUsageStats", "false", "--client.toolbarMode", "viewer"],
                           env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://localhost:{args.port}/healthz", timeout=2)
                break
            except Exception:  # noqa: BLE001 - not up yet
                time.sleep(2)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1300}, device_scale_factor=2)
            page.goto(f"http://localhost:{args.port}/", timeout=120_000)
            page.get_by_role("link", name="Compare screen designs for power and cost").first.wait_for(timeout=240_000)
            page.wait_for_timeout(4000)
            page.screenshot(path=str(args.out / "app_home_viewport.png"))
            page.get_by_role("link", name="Compare screen designs for power and cost").first.click(timeout=240_000)
            page.wait_for_selector(".js-plotly-plot", timeout=240_000)
            page.wait_for_timeout(8000)                  # let the charts finish drawing
            page.screenshot(path=str(args.out / "app_screen_designs_viewport.png"))
            browser.close()
    finally:
        app.terminate()
    Image.open(args.out / "app_screen_designs_viewport.png").crop(GRID_CROP).save(args.out / "app_screen_designs_grid.png")
    home = Image.open(args.out / "app_home_viewport.png")
    (home.crop(HOME_CROP) if HOME_CROP else home).save(args.out / "app_home.png")
    print(f"[screenshot] {args.out / 'app_screen_designs_grid.png'}")


if __name__ == "__main__":
    main()
