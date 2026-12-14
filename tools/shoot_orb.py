"""Screenshots and a GIF of the orb, rendered headless with Playwright (Chromium).

    python tools/shoot_orb.py --out docs
"""

import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
STATES = ["idle", "listening", "thinking", "speaking", "confirm", "muted", "quiet", "error"]
THEMES = ["ember", "sage", "dusk", "lagoon", "sand", "frost"]


def sheet(images, labels, cols, size):
    w, h = size
    out = Image.new("RGB", (cols * w, -(-len(images) // cols) * (h + 28)), "#111")
    d = ImageDraw.Draw(out)
    for i, (im, label) in enumerate(zip(images, labels, strict=True)):
        x, y = (i % cols) * w, (i // cols) * (h + 28)
        out.paste(im.resize((w, h)), (x, y))
        d.text((x + 10, y + h + 7), label, fill="#ddd")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    url = (ROOT / "ova" / "orb.html").as_uri() + "?label=no&lang=en"
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 360, "height": 360}, device_scale_factor=1)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)

        def shot():
            return Image.open(io.BytesIO(page.screenshot())).convert("RGB")

        states = []
        for s in STATES:
            page.evaluate(f"orb.theme('ember'); orb.state('{s}')")
            page.wait_for_timeout(1500)
            states.append(shot())
        sheet(states, STATES, 4, (240, 240)).save(out / "orb_states.png", optimize=True)
        themes = []
        for t in THEMES:
            page.evaluate(f"orb.theme('{t}'); orb.state('speaking')")
            page.wait_for_timeout(1500)
            themes.append(shot())
        sheet(themes, THEMES, 3, (240, 240)).save(out / "orb_themes.png", optimize=True)

        frames = []
        page.evaluate("orb.theme('dusk'); orb.state('idle')")
        page.wait_for_timeout(800)
        for s in ["idle", "listening", "thinking", "speaking", "idle"]:
            page.evaluate(f"orb.state('{s}')")
            for _ in range(14):
                page.wait_for_timeout(70)
                frames.append(shot().resize((240, 240)).quantize(128))
        frames[0].save(out / "orb.gif", save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)

        demo = b.new_page(viewport={"width": 390, "height": 760})
        demo.goto((ROOT / "ova" / "orb.html").as_uri() + "?mode=demo&lang=es&theme=sand&state=listening")
        demo.wait_for_timeout(1500)
        demo.screenshot(path=str(out / "orb_demo_mobile.png"))
        b.close()
    print("errors:", errors or "none")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
