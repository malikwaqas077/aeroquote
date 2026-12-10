from aeroquote.validate import validate

BASE = {"material": "AL7075", "finish": "ANODISE_II", "envelope_mm": (120, 80, 25),
        "dims": [{"kind": "lin", "nominal": 120.0, "plus": 0.1, "minus": 0.1},
                 {"kind": "dia", "nominal": 6.35, "plus": 0.025, "minus": 0.0}],
        "ra": 1.6, "note_keys": ["FAI", "DEBURR", "MARKING"], "lead_weeks": 8, "coc": True}


def status(req, area):
    checks, _, _ = validate(req)
    return [c.status for c in checks if c.area == area]


def test_clean_part_is_quoted_with_obligations():
    checks, obligations, decision = validate(BASE)
    assert decision == "QUOTE"
    assert any("AS9102" in o for o in obligations)
    assert any("NADCAP" in o for o in obligations)
    assert any("Certificate of Conformity" in o for o in obligations)


def test_material_rules():
    assert status({**BASE, "material": "IN718", "lead_weeks": 20}, "Material") == ["REVIEW"]
    assert validate({**BASE, "material": "ALLI2050"})[2] == "NO-BID"
    assert status({**BASE, "material": None}, "Material") == ["REVIEW"]


def test_envelope_and_tolerance_rules():
    assert validate({**BASE, "envelope_mm": (1200, 100, 30)})[2] == "NO-BID"
    tight = {**BASE, "dims": [{"kind": "lin", "nominal": 20.0, "plus": 0.005, "minus": 0.005},
                              {"kind": "dia", "nominal": 8.0, "plus": 0.006, "minus": 0.0}]}
    assert status(tight, "Tolerance") == ["REVIEW", "REVIEW"]
    assert status({**BASE, "ra": 0.2}, "Surface") == ["REVIEW"]


def test_process_rules():
    assert validate({**BASE, "finish": "CADMIUM"})[2] == "NO-BID"
    assert validate({**BASE, "finish": "CAA"})[2] == "QUOTE WITH TECHNICAL QUERIES"
    assert validate({**BASE, "note_keys": BASE["note_keys"] + ["ITAR"]})[2] == "QUOTE WITH TECHNICAL QUERIES"


def test_delivery_too_short_is_flagged():
    assert status({**BASE, "note_keys": BASE["note_keys"] + ["NDT_PENETRANT", "SHOT_PEEN"], "lead_weeks": 4},
                  "Delivery") == ["REVIEW"]
