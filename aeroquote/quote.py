"""Cost and quote estimation.

A gradient-boosted model learns machining cycle time and setup hours from (synthetic)
historical jobs, with quantile models for a P10-P90 range. It is compared to a single
rule-of-thumb estimate (the kind of thing done in a spreadsheet today).
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from .validate import load_capability

MATS = ["AL7075", "AL2024", "TI64", "SS174", "IN718", "ALLI2050"]
FEATS = ["removal_cm3", "machinability", "n_dims", "n_holes", "tightest_band", "ra", "height",
         *[f"mat_{m}" for m in MATS]]


def features(req: dict, cap: dict | None = None) -> dict:
    cap = cap or load_capability()
    L, W, H = req.get("envelope_mm") or (100, 50, 20)
    dims = req.get("dims") or []
    m = req.get("material") or "AL7075"
    bands = [d["plus"] + d["minus"] for d in dims] or [0.2]
    row = {
        "removal_cm3": L * W * H * 0.55 / 1000,
        "machinability": cap["materials"].get(m, {"machinability": 1.5})["machinability"],
        "n_dims": len(dims),
        "n_holes": sum(d["kind"] == "dia" for d in dims),
        "tightest_band": min(bands),
        "ra": req.get("ra") or 1.6,
        "height": H,
    }
    for mm in MATS:
        row[f"mat_{mm}"] = float(mm == m)
    return row


def _true_cycle_min(r: dict, rng: np.random.Generator) -> float:
    tb = r["tightest_band"]
    tol = 12 if tb <= 0.012 else 6 if tb <= 0.024 else 2 if tb <= 0.05 else 0
    rough = 8 if r["ra"] <= 0.4 else 3 if r["ra"] <= 0.8 else 0
    base = 4 + r["removal_cm3"] * 0.025 * r["machinability"] ** 1.1 + 1.2 * r["n_dims"] + 0.8 * r["n_holes"]
    return (base + tol + rough) * float(rng.lognormal(0, 0.12))


def _true_setup_h(r: dict, rng: np.random.Generator) -> float:
    s = 1.5 + 0.25 * r["n_dims"] + (1.5 if r["height"] > 40 else 0) + (1.0 if r["tightest_band"] <= 0.012 else 0)
    return s * float(rng.lognormal(0, 0.1))


def rule_of_thumb_cycle(r: dict) -> float:
    """What a busy estimator might use: volume-based, ignores material and tolerance."""
    return 10 + r["removal_cm3"] * 0.04


def make_history(n: int = 800, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        L = int(rng.integers(30, 600)); W = int(rng.integers(20, min(L, 300) + 1)); H = int(rng.integers(6, 80))
        nd = int(rng.integers(4, 9)); nh = int(rng.integers(0, nd - 1))
        dims = [{"kind": "dia" if k < nh else "lin", "plus": float(rng.choice([0.005, 0.01, 0.02, 0.05, 0.1])),
                 "minus": 0.0 if k < nh else None} for k in range(nd)]
        for d in dims:
            if d["minus"] is None:
                d["minus"] = d["plus"]
        req = {"envelope_mm": (L, W, H), "dims": dims, "material": str(rng.choice(MATS, p=[.3, .2, .17, .15, .12, .06])),
               "ra": float(rng.choice([0.2, 0.4, 0.8, 1.6, 3.2]))}
        r = features(req)
        r["cycle_min"] = _true_cycle_min(r, rng)
        r["setup_h"] = _true_setup_h(r, rng)
        rows.append(r)
    return pd.DataFrame(rows)


@dataclass
class QuoteModel:
    cycle: GradientBoostingRegressor
    cycle_lo: GradientBoostingRegressor
    cycle_hi: GradientBoostingRegressor
    setup: GradientBoostingRegressor
    metrics: dict

    def predict(self, req: dict) -> dict:
        X = pd.DataFrame([features(req)])[FEATS]
        mid = float(np.exp(self.cycle.predict(X)[0]))
        lo = float(np.exp(self.cycle_lo.predict(X)[0]))
        hi = float(np.exp(self.cycle_hi.predict(X)[0]))
        # separately trained quantile models can cross; keep the band ordered around the estimate
        return {"cycle_min": mid, "cycle_lo": min(lo, mid), "cycle_hi": max(hi, mid),
                "setup_h": float(self.setup.predict(X)[0])}


def train(seed: int = 11) -> QuoteModel:
    df = make_history(seed=seed)
    tr, te = train_test_split(df, test_size=0.2, random_state=seed)
    kw = dict(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=seed)
    y = np.log(tr["cycle_min"])
    cyc = GradientBoostingRegressor(**kw).fit(tr[FEATS], y)
    lo = GradientBoostingRegressor(loss="quantile", alpha=0.1, **kw).fit(tr[FEATS], y)
    hi = GradientBoostingRegressor(loss="quantile", alpha=0.9, **kw).fit(tr[FEATS], y)
    st = GradientBoostingRegressor(**kw).fit(tr[FEATS], tr["setup_h"])
    pred = np.exp(cyc.predict(te[FEATS]))
    rot = te.apply(lambda r: rule_of_thumb_cycle(r.to_dict()), axis=1).to_numpy()
    yt = te["cycle_min"].to_numpy()
    plo, phi = np.exp(lo.predict(te[FEATS])), np.exp(hi.predict(te[FEATS]))
    metrics = {
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "cycle_mape_model_pct": float(np.mean(np.abs(pred - yt) / yt) * 100),
        "cycle_mape_rule_pct": float(np.mean(np.abs(rot - yt) / yt) * 100),
        "p10_p90_coverage_pct": float(np.mean((yt >= plo) & (yt <= phi)) * 100),
        "setup_mae_h": float(np.mean(np.abs(st.predict(te[FEATS]) - te["setup_h"]))),
    }
    return QuoteModel(cyc, lo, hi, st, metrics)


def price(req: dict, model: QuoteModel, quantities: list[int], cap: dict | None = None) -> dict:
    cap = cap or load_capability()
    pred = model.predict(req)
    rate = cap["machines"]["machine_rate_gbp_per_h"]
    margin = cap["commercial"]["margin"]
    L, W, H = req.get("envelope_mm") or (100, 50, 20)
    m = cap["materials"].get(req.get("material") or "", {"price_gbp_kg": 10})
    dens = {"AL7075": 2810, "AL2024": 2780, "TI64": 4430, "SS174": 7800, "IN718": 8190, "ALLI2050": 2700}
    kg = (L + 6) * (W + 6) * (H + 6) * 1e-9 * dens.get(req.get("material"), 3000)
    material = kg * m["price_gbp_kg"] * 1.1
    procs = cap["processes"]
    keys = [k for k in [req.get("finish"), *(req.get("note_keys") or [])] if k in procs]
    per_part_proc = sum(procs[k].get("per_part", 0) for k in keys)
    lot = sum(procs[k].get("lot", 0) for k in keys)
    lines = []
    for q in quantities or [1]:
        def unit(cyc):
            fixed = pred["setup_h"] * rate + lot
            return (fixed / q + material + cyc / 60 * rate + per_part_proc) * (1 + margin)
        lines.append({"qty": q, "unit_gbp": unit(pred["cycle_min"]), "unit_lo": unit(pred["cycle_lo"]),
                      "unit_hi": unit(pred["cycle_hi"]), "total_gbp": unit(pred["cycle_min"]) * q})
    return {"prediction": pred, "material_kg": kg, "material_gbp": material, "process_per_part_gbp": per_part_proc,
            "process_lot_gbp": lot, "lines": lines}


def save(model: QuoteModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(model))
    (path.parent / "quote_model_metrics.json").write_text(json.dumps(model.metrics, indent=2))


def load(path: Path) -> QuoteModel:
    return pickle.loads(path.read_bytes())
