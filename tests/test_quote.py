from aeroquote.assistant import template_reply
from aeroquote.pipeline import analyse
from aeroquote.quote import price

REQ = {"material": "TI64", "finish": "NONE", "envelope_mm": (150, 60, 30), "ra": 1.6, "note_keys": ["FAI"],
       "dims": [{"kind": "lin", "nominal": 150.0, "plus": 0.02, "minus": 0.02}] * 5}


def test_model_beats_rule_of_thumb(model):
    m = model.metrics
    assert m["cycle_mape_model_pct"] < m["cycle_mape_rule_pct"] / 2
    assert m["p10_p90_coverage_pct"] > 50


def test_price_breaks_and_ranges(model):
    q = price(REQ, model, [5, 50, 250])
    units = [l["unit_gbp"] for l in q["lines"]]
    assert units == sorted(units, reverse=True)
    for l in q["lines"]:
        assert l["unit_lo"] <= l["unit_gbp"] <= l["unit_hi"]


def test_harder_material_costs_more(model):
    al = price({**REQ, "material": "AL7075"}, model, [10])["lines"][0]["unit_gbp"]
    inco = price({**REQ, "material": "IN718"}, model, [10])["lines"][0]["unit_gbp"]
    assert inco > al


def test_end_to_end_and_template_reply(pkgs, model):
    d, ps = pkgs
    res = analyse(d / ps[0].rfq_id, model)
    assert res["decision"] in {"QUOTE", "QUOTE WITH TECHNICAL QUERIES", "NO-BID"}
    txt = template_reply(res, ps[0].customer, ps[0].part_no, ps[0].rev)
    assert ps[0].part_no in txt
    if any(c["status"] != "OK" for c in res["checks"]):
        assert "TQ1." in txt


def test_daily_claude_quota(tmp_path, monkeypatch):
    from aeroquote import assistant
    monkeypatch.setattr(assistant, "_COUNTER", tmp_path / "c.json")
    monkeypatch.setattr(assistant, "DAILY_LIMIT", 2)
    assert [assistant._take_quota() for _ in range(3)] == [True, True, False]
