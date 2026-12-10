"""AeroQuote dashboard: RFQ -> drawing interpretation -> technical validation -> quote."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from aeroquote import quote as qm
from aeroquote.assistant import MODEL, claude_available, draft_reply
from aeroquote.pipeline import analyse

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "rfqs"
RES = ROOT / "results"

try:  # copy the key from Streamlit secrets into the environment for the SDK
    if "ANTHROPIC_API_KEY" in st.secrets and not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = st.secrets["ANTHROPIC_API_KEY"]
except Exception:
    pass

st.set_page_config(page_title="AeroQuote", page_icon="✈️", layout="wide")


@st.cache_resource
def ensure_built():
    if not (RES / "quote_model.pkl").exists() or not DATA.exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build.py")], check=True)
    return qm.load(RES / "quote_model.pkl")


@st.cache_resource(show_spinner="Reading the drawing…")
def run(rfq: str, scan: bool):
    return analyse(DATA / rfq, ensure_built(), use_scan=scan)


model = ensure_built()
metrics = json.loads((RES / "metrics.json").read_text())
rfqs = sorted(p.name for p in DATA.iterdir() if (p / "truth.json").exists())

st.title("AeroQuote")
st.caption("AI-assisted drawing interpretation, technical validation and quotation for aerospace RFQs · "
           "self-initiated demo by Waqas Ahmad for the NTU × Midland Aerospace KTP · all customers, parts and "
           "drawings are synthetic")

with st.sidebar:
    st.header("RFQ")
    default = rfqs.index("RFQ-2601") if "RFQ-2601" in rfqs else 0
    rfq = st.selectbox("Package", rfqs, index=default)
    scan = st.toggle("Read the scanned copy (OCR)", value=True,
                     help="Off: text layer of the vector PDF. On: OCR of a noisy, skewed scan.")
    st.markdown(f"Assistant: **{'Claude' if claude_available() else 'offline template'}**")

res = run(rfq, scan)
ex, req = res["extraction"], res["requirements"]
pkg = DATA / rfq
truth = json.loads((pkg / "truth.json").read_text())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Decision", res["decision"].replace("QUOTE WITH TECHNICAL QUERIES", "QUOTE + TQs"))
c2.metric("Checks needing review", sum(c["status"] != "OK" for c in res["checks"]))
first = res["quote"]["lines"][0]
c3.metric(f"Unit price @ {first['qty']} off", f"£{first['unit_gbp']:,.0f}",
          help=f"P10–P90 £{first['unit_lo']:,.0f} – £{first['unit_hi']:,.0f}")
c4.metric("Reading path", "OCR (scan)" if scan else "Vector PDF")

tabs = st.tabs(["1 · RFQ inbox", "2 · Drawing interpretation", "3 · Technical validation", "4 · Quote",
                "5 · Customer reply", "6 · Batch accuracy", "7 · Limits & KTP plan"])

with tabs[0]:
    a, b = st.columns([1, 2])
    a.subheader("Customer email")
    a.code((pkg / "email.txt").read_text(), language=None, wrap_lines=True)
    b.subheader("Drawing" + (" (scanned copy)" if scan else ""))
    if scan:
        b.image(str(pkg / "drawing_scan.png"), use_container_width=True)
    else:
        import pdfplumber
        with pdfplumber.open(pkg / "drawing.pdf") as pdf:
            b.image(pdf.pages[0].to_image(resolution=90).original, use_container_width=True)

with tabs[1]:
    st.subheader("Fields read from the drawing and email")
    st.caption("Every value keeps the text it came from and the reader's confidence, so an estimator can check it at a glance.")
    rows = [{"field": k, "value": str(v.value), "evidence": v.evidence, "confidence": round(v.conf, 2),
             "matches truth": "✅" if (tuple(v.value) if k == "envelope_mm" else v.value) ==
             (tuple(truth[k]) if k == "envelope_mm" else truth.get({"material": "material_key",
                                                                    "finish": "finish_key"}.get(k, k))) else "❌"}
            for k, v in ex.fields.items() if k != "from"]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    a, b = st.columns(2)
    a.subheader("Toleranced features")
    a.dataframe(pd.DataFrame([{"type": "Ø bore" if d["kind"] == "dia" else "linear", "nominal": d["nominal"],
                               "+": d["plus"], "-": d["minus"], "conf": round(d["conf"], 2)} for d in ex.dims]),
                use_container_width=True, hide_index=True)
    b.subheader("Specifications referenced")
    b.write(", ".join(ex.specs) or "none")
    b.subheader("Process notes")
    b.write(", ".join(ex.note_keys) or "none")

with tabs[2]:
    st.subheader(f"Decision: {res['decision']}")
    df = pd.DataFrame(res["checks"])[["status", "area", "item", "reason"]]
    colour = {"OK": "#d9f2e3", "REVIEW": "#fff1c2", "NO-BID": "#f8d0d0"}
    st.dataframe(df.style.apply(lambda r: [f"background-color:{colour[r['status']]}"] * len(r), axis=1),
                 use_container_width=True, hide_index=True)
    st.subheader("Compliance obligations for the quote pack")
    for o in res["obligations"]:
        st.checkbox(o, value=False, key=f"ob-{rfq}-{o}")
    st.caption("Rules come from data/capability.yaml (machines, tolerances, approved materials, NADCAP "
               "subcontract routes). Quality owns that file; the code only applies it.")

with tabs[3]:
    q = res["quote"]
    p = q["prediction"]
    st.subheader("Price by quantity")
    st.dataframe(pd.DataFrame([{"qty": l["qty"], "unit £": round(l["unit_gbp"], 2),
                                "P10 £": round(l["unit_lo"], 2), "P90 £": round(l["unit_hi"], 2),
                                "total £": round(l["total_gbp"], 2)} for l in q["lines"]]),
                 use_container_width=True, hide_index=True)
    a, b, c = st.columns(3)
    a.metric("Cycle time (ML)", f"{p['cycle_min']:.1f} min", help=f"P10–P90 {p['cycle_lo']:.1f}–{p['cycle_hi']:.1f} min")
    b.metric("Setup (ML)", f"{p['setup_h']:.1f} h")
    c.metric("Material", f"{q['material_kg']:.2f} kg · £{q['material_gbp']:,.2f}")
    st.write(f"Outside processing: £{q['process_per_part_gbp']:.2f}/part + £{q['process_lot_gbp']:.0f} lot charges")
    m = metrics["quote_model"]
    st.subheader("How good is the time model?")
    st.write(f"Gradient-boosted model trained on {m['n_train']} synthetic historical jobs, tested on {m['n_test']}: "
             f"**{m['cycle_mape_model_pct']:.1f}%** mean error on cycle time vs **{m['cycle_mape_rule_pct']:.1f}%** "
             f"for a volume-only rule of thumb. P10–P90 band covers {m['p10_p90_coverage_pct']:.0f}% of actuals "
             "(should be 80%: the band is a little narrow, so it is shown as a guide, not a guarantee).")

with tabs[4]:
    st.subheader("Draft reply with technical queries")
    if st.button("Draft reply", type="primary"):
        text, engine = draft_reply(res, truth["customer"], ex.get("part_no") or truth["part_no"], ex.get("rev") or "?")
        st.session_state[f"reply-{rfq}"] = (text, engine)
    if f"reply-{rfq}" in st.session_state:
        text, engine = st.session_state[f"reply-{rfq}"]
        st.caption(f"Written by: {'Claude (' + MODEL + ')' if engine == 'claude' else 'offline template'} · "
                   "an estimator reviews before anything is sent")
        st.text_area("Email", text, height=420)

with tabs[5]:
    st.subheader(f"All {metrics['n_packages']} synthetic RFQs, scored against ground truth")
    rows = []
    for mode in ["vector", "ocr"]:
        if mode in metrics:
            mm = metrics[mode]
            rows.append({"reading path": "Vector PDF" if mode == "vector" else "OCR of scan",
                         "field accuracy %": round(mm["field_accuracy_pct"], 1),
                         "tolerances F1 %": round(mm["dims_f1"], 1), "specs F1 %": round(mm["specs_f1"], 1),
                         "flag recall %": round(mm["flag_recall_pct"], 1),
                         "flag precision %": round(mm["flag_precision_pct"], 1),
                         "same bid decision as truth %": round(mm["decision_agreement_pct"], 1)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.write("Ground-truth decisions:", metrics["truth_decisions"])
    st.dataframe(pd.DataFrame(metrics["per_package"]), use_container_width=True, hide_index=True)

with tabs[6]:
    st.markdown("""
**What this is:** a two-day, self-initiated prototype of the KTP's core loop: read the customer's RFQ and drawing,
pull out the technical requirements, check them against what the shop can make and certify, and produce a
priced, explainable quote with the technical queries already written.

**Honest limits**
- Drawings are synthetic and simpler than real ones (no GD&T frames, views, sections or revision tables).
- The 99%+ OCR numbers are on clean generated text; real scans, handwriting and dense drawings will be much harder.
- The capability matrix, prices and the "historical jobs" for the time model are invented.
- Rules-based parsing works because the format is known; real drawings need a learned layout model.

**What the KTP would do next (Midland Aerospace, Microsoft stack)**
1. Collect real drawings, RFQs and past quotes; build a labelled set with the estimators.
2. Swap the OCR for **Azure AI Document Intelligence** custom models (title blocks, notes, GD&T), keeping the same evidence-and-confidence output.
3. Train the time model on Midland's own job history and capture estimator corrections as new training data.
4. Run the pipeline as an **Azure Function** on RFQs arriving in a shared **M365** mailbox; store packages in Blob; review in Teams or a web app.
5. Use **Azure OpenAI / Copilot** for TQ drafting with the same "facts only from the checks" guardrail.
6. Track quote turnaround, hit rate and estimate accuracy as the KTP's success measures.
""")
