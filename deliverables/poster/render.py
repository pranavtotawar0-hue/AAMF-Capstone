"""Render poster.html to an A3-landscape PDF and a PNG preview with headless Chrome (Playwright)."""
import pathlib, sys
from playwright.sync_api import sync_playwright
here = pathlib.Path(__file__).resolve().parent
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome") if "--chrome" in sys.argv else p.chromium.launch()
    pg = b.new_page(viewport={"width": 1588, "height": 1123})
    pg.goto((here / "poster.html").as_uri()); pg.wait_for_load_state("networkidle")
    over = pg.evaluate("""() => { const out=[]; document.querySelectorAll('.col').forEach((c,i)=>{const r=c.getBoundingClientRect(); out.push([i, Math.round(r.bottom)]);}); return {cols: out, page: document.body.getBoundingClientRect().height}; }""")
    print("column bottoms (px, page=1123):", over)
    small = pg.evaluate("""() => [...document.querySelectorAll('body *')].filter(e=>e.childNodes.length&&[...e.childNodes].some(n=>n.nodeType===3&&n.textContent.trim())).map(e=>parseFloat(getComputedStyle(e).fontSize)*0.75).filter(s=>s<17.9)""")
    print("text below 18pt:", small)
    pg.pdf(path=str(here / "AAMF_CPG340_Poster_A3.pdf"), width="420mm", height="297mm", print_background=True)
    pg.screenshot(path=str(here / "AAMF_CPG340_Poster_A3_preview.png"))
    b.close()
