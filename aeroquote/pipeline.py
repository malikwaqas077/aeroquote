"""RFQ in -> requirements -> capability/compliance checks -> quote. Plus batch evaluation."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .extract import Extraction, extract_package
from .quote import QuoteModel, price
from .validate import validate

FIELDS = ["part_no", "rev", "material", "finish", "ra", "envelope_mm", "quantities", "lead_weeks", "coc"]


def requirements(ex: Extraction) -> dict:
    return {"material": ex.get("material"), "finish": ex.get("finish"), "envelope_mm": ex.get("envelope_mm"),
            "dims": ex.dims, "ra": ex.get("ra"), "note_keys": ex.note_keys, "lead_weeks": ex.get("lead_weeks"),
            "coc": ex.get("coc"), "quantities": ex.get("quantities") or [1]}


def truth_requirements(t: dict) -> dict:
    return {"material": t["material_key"], "finish": t["finish_key"], "envelope_mm": tuple(t["envelope_mm"]),
            "dims": t["dims"], "ra": t["ra"], "note_keys": t["note_keys"], "lead_weeks": t["lead_weeks"],
            "coc": t["coc"], "quantities": t["quantities"]}


def analyse(folder: Path, model: QuoteModel, use_scan: bool = False) -> dict:
    ex = extract_package(Path(folder), use_scan)
    req = requirements(ex)
    checks, obligations, decision = validate(req)
    q = price(req, model, req["quantities"])
    return {"extraction": ex, "requirements": req, "checks": [asdict(c) for c in checks],
            "obligations": obligations, "decision": decision, "quote": q}


def _dimset(dims) -> set:
    return {(d["kind"], round(d["nominal"], 3), round(d["plus"], 3)) for d in dims}


def score(ex: Extraction, truth: dict) -> dict:
    tr = truth_requirements(truth)
    tvals = {"part_no": truth["part_no"], "rev": truth["rev"], **tr}
    out = {}
    for f in FIELDS:
        v = ex.get(f)
        tv = tvals[f]
        if f == "envelope_mm" and v is not None:
            v, tv = tuple(v), tuple(tv)
        out[f] = float(v == tv)
    ds, ts = _dimset(ex.dims), _dimset(truth["dims"])
    tp = len(ds & ts)
    out["dims_f1"] = 2 * tp / (len(ds) + len(ts)) if ds or ts else 1.0
    ss, st = set(ex.specs), set(truth["specs"])
    out["specs_f1"] = 2 * len(ss & st) / (len(ss) + len(st)) if ss or st else 1.0
    ns, nt = set(ex.note_keys), set(truth["note_keys"])
    out["notes_f1"] = 2 * len(ns & nt) / (len(ns) + len(nt)) if ns or nt else 1.0
    return out


def evaluate(data_dir: Path, model: QuoteModel, scans: bool = True, cache_dir: Path | None = None) -> dict:
    """Score extraction and the bid decision against ground truth, for vector and scanned drawings."""
    folders = sorted(p for p in Path(data_dir).iterdir() if (p / "truth.json").exists())
    res = {"n_packages": len(folders), "per_package": []}
    modes = ["vector", "ocr"] if scans else ["vector"]
    agg = {m: [] for m in modes}
    dec = {m: [] for m in modes}
    flags = {m: {"tp": 0, "fn": 0, "fp": 0} for m in modes}
    for f in folders:
        truth = json.loads((f / "truth.json").read_text())
        tchecks, _, tdec = validate(truth_requirements(truth))
        tflag = {(c.area, c.status) for c in tchecks if c.status != "OK"}
        row = {"rfq_id": truth["rfq_id"], "truth_decision": tdec}
        for m in modes:
            ex = extract_package(f, use_scan=(m == "ocr"))
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / f"{truth['rfq_id']}_{m}.json").write_text(json.dumps(ex.to_json(), default=list))
            s = score(ex, truth)
            agg[m].append(s)
            checks, _, d = validate(requirements(ex))
            dec[m].append(d == tdec)
            pflag = {(c.area, c.status) for c in checks if c.status != "OK"}
            flags[m]["tp"] += len(pflag & tflag)
            flags[m]["fn"] += len(tflag - pflag)
            flags[m]["fp"] += len(pflag - tflag)
            row[f"{m}_decision"] = d
            row[f"{m}_field_acc"] = float(np.mean([s[k] for k in FIELDS]))
        res["per_package"].append(row)
    for m in modes:
        keys = agg[m][0].keys()
        res[m] = {k: float(np.mean([a[k] for a in agg[m]]) * 100) for k in keys}
        res[m]["field_accuracy_pct"] = float(np.mean([np.mean([a[k] for k in FIELDS]) for a in agg[m]]) * 100)
        res[m]["decision_agreement_pct"] = float(np.mean(dec[m]) * 100)
        fl = flags[m]
        res[m]["flag_recall_pct"] = 100 * fl["tp"] / max(1, fl["tp"] + fl["fn"])
        res[m]["flag_precision_pct"] = 100 * fl["tp"] / max(1, fl["tp"] + fl["fp"])
    res["truth_decisions"] = {d: sum(r["truth_decision"] == d for r in res["per_package"])
                              for d in ["QUOTE", "QUOTE WITH TECHNICAL QUERIES", "NO-BID"]}
    return res
