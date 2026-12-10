"""Check extracted requirements against the shop's capability and compliance matrix.

Each check returns OK / REVIEW / NO-BID with a reason, so the estimator sees *why*,
and every compliance obligation (FAI report, NADCAP certs, CoC) lands on a checklist.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

CAP_PATH = Path(__file__).resolve().parents[1] / "data" / "capability.yaml"
ORDER = {"OK": 0, "REVIEW": 1, "NO-BID": 2}


@lru_cache(maxsize=4)
def load_capability(path: str = str(CAP_PATH)) -> dict:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class Check:
    area: str
    item: str
    status: str
    reason: str
    obligation: str = ""


def validate(req: dict, cap: dict | None = None) -> tuple[list[Check], list[str], str]:
    """req keys: material, finish, envelope_mm, dims, ra, note_keys, lead_weeks, coc."""
    cap = cap or load_capability()
    checks: list[Check] = []
    obligations: list[str] = []

    # material
    m = req.get("material")
    mat = cap["materials"].get(m) if m else None
    if not mat:
        checks.append(Check("Material", "Material", "REVIEW", "Material not read from drawing - confirm manually"))
    elif mat["status"] == "stocked":
        checks.append(Check("Material", mat["label"], "OK", "Stocked, approved mill source"))
        obligations.append(f"Material certs (mill cert) for {mat['label']} on CoC pack")
    elif mat["status"] == "approved":
        checks.append(Check("Material", mat["label"], "REVIEW",
                            f"Approved but not stocked: about {mat.get('lead_weeks', 6)} weeks to source"))
        obligations.append(f"Material certs (mill cert) for {mat['label']} on CoC pack")
    else:
        checks.append(Check("Material", mat["label"], "NO-BID", "Not on approved material list - no qualified source"))

    # envelope
    env = req.get("envelope_mm")
    lim = cap["machines"]["five_axis_envelope_mm"]
    if not env:
        checks.append(Check("Machining", "Envelope", "REVIEW", "Overall size not read - confirm fits machines"))
    elif any(a > b for a, b in zip(sorted(env, reverse=True), sorted(lim, reverse=True))):
        checks.append(Check("Machining", f"{env[0]} x {env[1]} x {env[2]} mm", "NO-BID",
                            f"Exceeds largest machine envelope {lim[0]} x {lim[1]} x {lim[2]} mm"))
    else:
        checks.append(Check("Machining", f"{env[0]} x {env[1]} x {env[2]} mm", "OK", "Fits 5-axis envelope"))

    # tolerances
    tl = cap["tolerances"]
    dims = req.get("dims") or []
    tight_lin = [d for d in dims if d["kind"] == "lin" and d["plus"] < tl["tightest_linear_pm_mm"] - 1e-9]
    tight_dia = [d for d in dims if d["kind"] == "dia" and d["plus"] + d["minus"] < tl["tightest_bore_band_mm"] - 1e-9]
    if tight_lin:
        checks.append(Check("Tolerance", ", ".join(f"{d['nominal']:.2f} ±{d['plus']:.3f}" for d in tight_lin),
                            "REVIEW", f"Tighter than ±{tl['tightest_linear_pm_mm']} mm: needs grinding or a TQ to relax",
                            "CMM report for critical dimensions"))
    if tight_dia:
        checks.append(Check("Tolerance", ", ".join(f"Ø{d['nominal']:.3f}" for d in tight_dia), "REVIEW",
                            f"Bore band below {tl['tightest_bore_band_mm']} mm: hone/ream + gauge required",
                            "Bore gauge records"))
    if dims and not tight_lin and not tight_dia:
        checks.append(Check("Tolerance", f"{len(dims)} toleranced features", "OK", "All within capability"))
    if not dims:
        checks.append(Check("Tolerance", "Dimensions", "REVIEW", "No toleranced dimensions read"))

    ra = req.get("ra")
    if ra is not None:
        if ra < tl["best_ra_um"]:
            checks.append(Check("Surface", f"Ra {ra}", "REVIEW", f"Better than Ra {tl['best_ra_um']}: needs lapping/polish"))
        else:
            checks.append(Check("Surface", f"Ra {ra}", "OK", "Achievable by machining"))

    # finish + notes
    procs = cap["processes"]
    lead = cap["commercial"]["base_lead_weeks"] + (mat.get("lead_weeks", 0) if mat else 0)
    for key, area in [(req.get("finish"), "Finish"), *[(k, "Note") for k in req.get("note_keys") or []]]:
        if key is None:
            checks.append(Check(area, "Finish", "REVIEW", "Finish not read from drawing"))
            continue
        p = procs.get(key)
        if p is None:
            continue
        route = p["route"]
        lead += p.get("weeks", 0)
        if route == "in_house":
            if key != "NONE":
                checks.append(Check(area, p["label"], "OK", "In-house"))
        elif route == "subcontract_nadcap":
            checks.append(Check(area, p["label"], "OK", "Approved NADCAP subcontractor"))
            obligations.append(f"NADCAP-accredited cert for {p['label']}")
        elif route == "review":
            checks.append(Check(area, p["label"], "REVIEW", p.get("why", "Needs review")))
        else:
            checks.append(Check(area, p["label"], "NO-BID", p.get("why", "No source")))
        if key == "FAI":
            obligations.append("AS9102 First Article Inspection report with first delivery")

    want = req.get("lead_weeks")
    if want is not None:
        if lead > want:
            checks.append(Check("Delivery", f"{want} weeks requested", "REVIEW",
                                f"Estimated route needs about {lead} weeks"))
        else:
            checks.append(Check("Delivery", f"{want} weeks requested", "OK", f"Estimated route about {lead} weeks"))
    if req.get("coc"):
        obligations.append("Certificate of Conformity with each delivery")

    worst = max((c.status for c in checks), key=ORDER.get, default="OK")
    decision = {"OK": "QUOTE", "REVIEW": "QUOTE WITH TECHNICAL QUERIES", "NO-BID": "NO-BID"}[worst]
    return checks, obligations, decision
