"""Generate the synthetic RFQ set, train the quote model and score the pipeline.

    python scripts/build.py            # 40 packages, vector + OCR (about 3 minutes on CPU)
    python scripts/build.py --fast     # 8 packages, vector only
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aeroquote import quote  # noqa: E402
from aeroquote.pipeline import evaluate  # noqa: E402
from aeroquote.synth import generate  # noqa: E402


def main() -> None:
    fast = "--fast" in sys.argv
    t0 = time.time()
    data = ROOT / "data" / "rfqs"
    generate(data, n=8 if fast else 40, scans=not fast)
    model = quote.train()
    quote.save(model, ROOT / "results" / "quote_model.pkl")
    ev = evaluate(data, model, scans=not fast, cache_dir=ROOT / "results" / "extractions")
    ev["quote_model"] = model.metrics
    ev["build_seconds"] = round(time.time() - t0, 1)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(ev, indent=2))
    for m in ["vector", "ocr"]:
        if m in ev:
            print(m, {k: round(v, 1) for k, v in ev[m].items()})
    print("quote", {k: round(v, 2) for k, v in model.metrics.items()})
    print("truth decisions", ev["truth_decisions"], "in", ev["build_seconds"], "s")


if __name__ == "__main__":
    main()
