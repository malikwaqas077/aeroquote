"""Record a captioned walkthrough of AeroQuote (screenshots + ffmpeg).

    streamlit run app.py --server.port 8650 --server.headless true
    python scripts/record_demo.py docs/AeroQuote_Demo_Waqas_Ahmad.mp4
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = "http://localhost:8650"
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "docs" / "AeroQuote_Demo_Waqas_Ahmad.mp4"
TMP = OUT.parent / "_video_tmp"
W, H = 1440, 900
M = json.loads((ROOT / "results" / "metrics.json").read_text())

OVERLAY_JS = """
([kind, title, sub]) => {
  let el = document.getElementById('tl-cap');
  if (!el) { el = document.createElement('div'); el.id = 'tl-cap'; document.body.appendChild(el); }
  if (kind === 'none') { el.style.display = 'none'; return; }
  if (kind === 'card') {
    el.style.cssText = 'display:flex;position:fixed;inset:0;z-index:2147483647;background:linear-gradient(135deg,#0f2742,#1f4e79);' +
      'color:#fff;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:60px;' +
      'font-family:Segoe UI,Arial,sans-serif;';
    el.innerHTML = '<div style="font-size:52px;font-weight:700;margin-bottom:22px">' + title + '</div>' +
                   '<div style="font-size:26px;line-height:1.5;max-width:1150px;opacity:.93">' + sub + '</div>';
  } else {
    el.style.cssText = 'display:block;position:fixed;left:50%;bottom:22px;transform:translateX(-50%);z-index:2147483647;width:1150px;' +
      'background:rgba(15,39,66,.94);color:#fff;padding:16px 26px;border-radius:12px;max-width:1150px;' +
      'font-family:Segoe UI,Arial,sans-serif;box-shadow:0 8px 30px rgba(0,0,0,.35);';
    el.innerHTML = '<div style="font-size:15px;letter-spacing:.08em;text-transform:uppercase;color:#9cc3ea;margin-bottom:6px">' +
                   title + '</div><div style="font-size:22px;line-height:1.45">' + sub + '</div>';
  }
}
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    frames: list[tuple[Path, float]] = []
    V, O, Q = M["vector"], M["ocr"], M["quote_model"]

    with sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="chrome", headless=True)
        except Exception:
            b = p.chromium.launch(headless=True)
        page = b.new_page(viewport={"width": W, "height": H})
        page.goto(URL)
        page.get_by_text("Checks needing review").wait_for(timeout=180_000)
        page.wait_for_timeout(2500)

        def snap(kind, title="", sub="", hold=3.0):
            page.evaluate(OVERLAY_JS, [kind, title, sub])
            page.wait_for_timeout(400)
            path = TMP / f"frame_{len(frames):03d}.png"
            page.screenshot(path=str(path), full_page=False)
            frames.append((path, hold))
            page.wait_for_timeout(200)

        def tab(name):
            page.get_by_role("tab", name=name).click()
            page.wait_for_timeout(1800)

        def scroll(px):
            page.mouse.move(900, 600)
            page.mouse.wheel(0, px)
            page.wait_for_timeout(900)

        snap("card", "AeroQuote",
             "From customer RFQ and engineering drawing to a validated, explainable quote"
             "<br><br><span style='font-size:22px'>A self-initiated demo by <b>Waqas Ahmad</b><br>"
             "for the NTU × Midland Aerospace KTP (ref 552608)"
             "<br><br>Synthetic customers, parts and drawings · real public spec numbers used as labels</span>", 5.5)
        snap("bar", "Step 1 · RFQ inbox",
             "A customer email and an A3 detail drawing. This one is a noisy, skewed scan, so it is read with OCR, "
             "not the PDF text layer.", 6.0)
        tab("2 · Drawing interpretation")
        snap("bar", "Step 2 · Drawing interpretation",
             "Part number, revision, material, finish, size and quantities. Every value keeps the text it was read "
             "from and the OCR confidence, so an estimator can check it at a glance.", 6.0)
        scroll(500)
        snap("bar", "Step 2 · Tolerances, specs and process notes",
             "Toleranced features, AMS / MIL / ASTM / AS specifications and process notes (FAI, NDT, peening, ITAR) "
             "pulled out automatically.", 5.0)
        tab("3 · Technical validation")
        snap("bar", "Step 3 · Technical validation",
             "Each requirement is checked against the shop's capability and compliance matrix: machines, tolerances, "
             "approved materials, NADCAP routes. Result: quote, quote with technical queries, or no-bid.", 6.5)
        scroll(500)
        snap("bar", "Step 3 · Compliance obligations",
             "The quote pack checklist is built from the drawing: AS9102 first article report, NADCAP certificates, "
             "material certs, Certificate of Conformity.", 5.0)
        tab("4 · Quote")
        snap("bar", "Step 4 · Quote",
             f"A gradient-boosted model predicts cycle and setup time from the extracted features: "
             f"{Q['cycle_mape_model_pct']:.0f}% error vs {Q['cycle_mape_rule_pct']:.0f}% for a rule of thumb, "
             "with a P10-P90 price range for each quantity break.", 6.5)
        tab("5 · Customer reply")
        page.get_by_role("button", name="Draft reply").click()
        page.locator("textarea").first.wait_for(timeout=90_000)
        page.wait_for_timeout(1200)
        snap("bar", "Step 5 · Customer reply",
             "Claude drafts the reply with numbered technical queries and options, using only facts from the checks "
             "and prices. An offline template is used if no API key is set. An estimator reviews before sending.", 7.0)
        tab("6 · Batch accuracy")
        snap("bar", "Step 6 · Measured, not assumed",
             f"40 RFQs scored against ground truth: {V['field_accuracy_pct']:.0f}% field accuracy from vector PDFs, "
             f"{O['field_accuracy_pct']:.1f}% from OCR scans, and the same bid decision on "
             f"{O['decision_agreement_pct']:.0f}% of scanned packages.", 6.5)
        tab("7 · Limits & KTP plan")
        snap("bar", "Step 7 · Honest limits and the KTP plan",
             "Synthetic, simplified drawings. Next: real Midland drawings and quotes, Azure AI Document Intelligence "
             "for GD&T and title blocks, Azure Functions on the M365 RFQ mailbox, estimator feedback loop.", 7.0)
        snap("card", "github.com/malikwaqas077/aeroquote",
             "Python · OCR · NLP · scikit-learn · Claude API · Streamlit · pytest · CI · v0.1.0"
             "<br><br><span style='font-size:22px'>Built for NTU × Midland Aerospace"
             "<br><br>Waqas Ahmad · malikwaqas077@gmail.com</span>", 5.0)
        b.close()

    # Build concat list for ffmpeg
    list_path = TMP / "frames.txt"
    lines = []
    for path, dur in frames:
        lines.append(f"file '{path}'")
        lines.append(f"duration {dur:.2f}")
    # last frame must be repeated for concat demuxer
    lines.append(f"file '{frames[-1][0]}'")
    list_path.write_text("\n".join(lines) + "\n")

    ffm = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffm,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-vf",
            f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "30",
            "-crf",
            "22",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            str(OUT),
        ],
        check=True,
    )
    shutil.rmtree(TMP, ignore_errors=True)
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB", "frames", len(frames))


if __name__ == "__main__":
    main()
