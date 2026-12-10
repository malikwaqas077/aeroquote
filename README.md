# AeroQuote

**From customer RFQ and engineering drawing to a validated, explainable quote.**

[![CI](https://github.com/malikwaqas077/aeroquote/actions/workflows/ci.yml/badge.svg)](https://github.com/malikwaqas077/aeroquote/actions/workflows/ci.yml)

A working demonstrator built by Waqas Ahmad for the Nottingham Trent University × Midland Aerospace Knowledge
Transfer Partnership (AI & Automation Solutions Developer, ref 552608). The KTP's goal is an AI-enabled technical
quotation and validation capability: interpret customer drawings and information, identify technical
requirements, check compliance obligations, and quote faster and more consistently. AeroQuote is a small,
end-to-end version of that loop.

```
customer email ─────────────► email parser (quantities, delivery, CoC)
                                         │
drawing (vector PDF) ─► text layer ─┐    ▼
                                    ├─► requirement parser ─► requirements + evidence + confidence
drawing (scan) ─────────► OCR ──────┘          │
                                               ▼
              capability & compliance matrix ─► checks: OK / REVIEW / NO-BID + obligations
                                               │
                   gradient-boosted time model ─► price per quantity with P10–P90 range
                                               │
                         Claude (or template) ─► customer reply with numbered technical queries
```

🌐 **Live demo:** https://waqas-thinkcentre-m91p.tail92ae0.ts.net/aeroquote/ (hosted from a home server, so it may occasionally be offline)

▶ **Demo video:** see the [v0.1.0 release](https://github.com/malikwaqas077/aeroquote/releases/tag/v0.1.0) (about 70 seconds)

> Everything here is synthetic: the customers, part numbers, drawings, prices, capability matrix and "historical
> jobs" are invented. Real public specification numbers (AMS, MIL, ASTM, AS) are used only as labels.
> The output is advisory; an estimator reviews every quote.

![Technical validation](docs/validation.png)

## Results on 40 synthetic RFQ packages

Scored against ground truth (`python scripts/build.py`, about 209 s on a laptop CPU):

| | Vector PDF | OCR of noisy scan |
|---|---|---|
| Field accuracy (part no, rev, material, finish, Ra, size, qty, delivery, CoC) | 100% | 99.2% |
| Toleranced features F1 | 100% | 100% |
| Specifications F1 | 100% | 99.4% |
| Review / no-bid flags: recall / precision | 100% / 100% | 100% / 98.7% |
| Same bid decision as ground truth | 100% | 100% |

Ground-truth decisions across the set: 1 quote, 28 quote with technical queries, 11 no-bid.

Quote model (gradient boosting on 640 synthetic historical jobs, tested on 160): cycle-time error
**11%** against **42%** for a volume-only rule of thumb. The P10–P90 band covers 69% of actuals,
short of the 80% target, so it is shown as a guide rather than a guarantee.

## What it does

1. **Reads the RFQ.** The email gives quantities, required delivery and whether a CoC is needed. The drawing
   is read from its PDF text layer, or by OCR (RapidOCR, ONNX on CPU) when it is a scan.
2. **Interprets the drawing.** Part number, revision, material, finish, overall size, toleranced features
   (linear ± and bore +/−), surface finish, specifications and process notes (FAI, NDT, peening, heat treat,
   ITAR). Each value keeps the line it came from and a confidence score. OCR often drops spaces
   ("PERAMS4078"), so matching is space-tolerant.
3. **Validates it.** [`data/capability.yaml`](data/capability.yaml) holds the machine envelope, tolerance and
   surface capability, approved materials and process routes (in-house, NADCAP subcontract, review, none).
   Each requirement gets OK / REVIEW / NO-BID with a reason, plus the compliance obligations for the quote
   pack (AS9102 FAI report, NADCAP certs, material certs, CoC). Quality owns the file; the code just applies it.
4. **Prices it.** Gradient-boosted models predict cycle time (with quantile models for a range) and setup
   time; material, outside processing, lot charges and margin give a unit price per quantity break.
5. **Drafts the reply.** Claude writes the customer email with numbered technical queries and suggested
   options, using only the facts from the checks and prices. Without an API key a template is used.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/build.py          # generate RFQs, train the quote model, score everything
streamlit run app.py             # dashboard
pytest                           # 14 tests
```

Optional: put `ANTHROPIC_API_KEY = "..."` in `.streamlit/secrets.toml` to let Claude draft the replies.

## Honest limits

- Drawings are synthetic and simpler than real ones: one view, no GD&T frames, sections, revision tables or
  multi-sheet sets. Real drawings will need a learned layout model, not regular expressions.
- The OCR numbers are on clean, generated text with added noise and skew. Real scans, faxes and hand
  mark-ups will be much harder.
- The capability matrix, prices and historical job data are invented. The time model is only as good as the
  job history it is trained on.
- The validation rules are a starting point to agree with Midland's engineers and quality team, not a
  certified compliance check.

## What the KTP would do next

1. Collect real drawings, RFQs and past quotes; label a set with the estimators.
2. Replace the OCR + rules with **Azure AI Document Intelligence** custom models for title blocks, notes and
   GD&T, keeping the same evidence-and-confidence output and accuracy scoring.
3. Train the time model on Midland's own job history; capture estimator corrections as training data.
4. Run the pipeline as an **Azure Function** on RFQs arriving in a shared **Microsoft 365** mailbox, store
   packages in Blob Storage, and review in Teams or a web app.
5. Use **Azure OpenAI / Copilot** for reply drafting with the same "facts only from the checks" guardrail.
6. Measure quote turnaround, hit rate and estimate accuracy as the KTP's success measures.

## Layout

```
aeroquote/synth.py       synthetic RFQ emails + A3 drawings (vector PDF and noisy scan) with ground truth
aeroquote/extract.py     text layer / OCR reading, requirement parser with evidence and confidence
aeroquote/validate.py    capability and compliance checks, obligations, bid decision
aeroquote/quote.py       time model (gradient boosting + quantiles) and pricing
aeroquote/assistant.py   reply drafting (Claude with offline fallback)
aeroquote/pipeline.py    end-to-end analysis and ground-truth evaluation
app.py                   Streamlit dashboard
scripts/build.py         build data, model and metrics
scripts/record_demo.py   captioned walkthrough video
```

MIT licence · Waqas Ahmad · [malikwaqas077@gmail.com](mailto:malikwaqas077@gmail.com)
