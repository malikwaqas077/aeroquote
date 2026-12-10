import json

from aeroquote.extract import Line, extract_package, find_specs, parse, parse_email
from aeroquote.pipeline import FIELDS, score


def test_vector_extraction_matches_truth(pkgs):
    d, ps = pkgs
    for p in ps:
        ex = extract_package(d / p.rfq_id)
        s = score(ex, json.loads((d / p.rfq_id / "truth.json").read_text()))
        assert all(s[f] == 1.0 for f in FIELDS), (p.rfq_id, s)
        assert s["dims_f1"] == 1.0 and s["specs_f1"] == 1.0 and s["notes_f1"] == 1.0


def test_ocr_reads_a_scanned_drawing(pkgs):
    d, ps = pkgs
    p = ps[0]
    ex = extract_package(d / p.rfq_id, use_scan=True)
    s = score(ex, json.loads((d / p.rfq_id / "truth.json").read_text()))
    assert ex.source == "ocr"
    assert s["dims_f1"] >= 0.8 and s["material"] == 1.0
    assert all(0 <= x["conf"] <= 1 for x in ex.dims)


def test_specs_found_when_ocr_drops_spaces():
    txt = "MATERIAL:ALALLOY7075-T7351PLATEPERAMS4078 1.FINISH:ANODISEPERMIL-A-8625TYPEIICLASS1 PERASTME1417"
    assert find_specs(txt) == ["AMS 4078", "MIL-A-8625", "ASTM E1417"]
    assert find_specs("PER AMS-QQ-A-250/4 AND DEF STAN 03-24, BMS 10-11") == [
        "AMS-QQ-A-250/4", "DEF STAN 03-24", "BMS 10-11"]


def test_parse_keeps_evidence_and_handles_ocr_symbols():
    lines = [Line("PARTNO:KI-26-6146-08REV:E", 0.97, 0.7, 0.8), Line("22.95 士0.005", 0.9, 0.1, 0.5),
             Line("@22.191 +0.050/-0.000", 0.9, 0.1, 0.55), Line("UNLESS STATED TOL ±0.1", 1, 0.7, 0.9),
             Line("3.BREAKALLSHARPEDGES0.2-0.5MM", 0.95, 0.6, 0.1)]
    ex = parse(lines, "ocr")
    assert ex.get("part_no") == "KI-26-6146-08" and ex.get("rev") == "E"
    assert ex.fields["part_no"].evidence.startswith("PARTNO")
    assert {(d["kind"], d["nominal"], d["plus"]) for d in ex.dims} == {("lin", 22.95, 0.005), ("dia", 22.191, 0.05)}
    assert "DEBURR" in ex.note_keys


def test_email_parsing():
    e = parse_email("From: a@b.example\n\nPlease quote 10 / 50 / 100 off part X. Delivery required within 6 weeks. "
                    "A Certificate of Conformity is required.")
    assert e["quantities"].value == [10, 50, 100]
    assert e["lead_weeks"].value == 6 and e["coc"].value is True
