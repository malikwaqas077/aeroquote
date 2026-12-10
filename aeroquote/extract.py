"""Read an RFQ package (email + drawing) and pull out the technical requirements.

Two reading paths feed one parser:
  * vector PDFs: text layer via pdfplumber (exact, confidence 1.0)
  * scanned drawings: OCR via RapidOCR (ONNX, runs on CPU) with per-line confidence
Every extracted value keeps the line of text it came from, so an estimator can check it.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass
class Line:
    text: str
    conf: float
    x: float  # left edge, fraction of page width
    y: float  # top edge, fraction of page height


@dataclass
class Field:
    value: object
    evidence: str
    conf: float


@dataclass
class Extraction:
    source: str                      # "vector" or "ocr"
    fields: dict = field(default_factory=dict)
    dims: list = field(default_factory=list)   # dicts: kind, nominal, plus, minus, evidence, conf
    specs: list = field(default_factory=list)
    note_keys: list = field(default_factory=list)
    lines: list = field(default_factory=list)

    def get(self, name, default=None):
        f = self.fields.get(name)
        return f.value if f else default

    def to_json(self) -> dict:
        return {"source": self.source, "fields": {k: asdict(v) for k, v in self.fields.items()},
                "dims": self.dims, "specs": self.specs, "note_keys": self.note_keys}


# ---------------------------------------------------------------- reading
def _group(items: list[tuple[str, float, float, float, float]]) -> list[Line]:
    """items: (text, conf, x0, x1, top) in page fractions. Merge into lines and column segments."""
    items = sorted(items, key=lambda t: (round(t[4] / 0.006), t[2]))
    lines: list[list] = []
    for it in items:
        if lines and abs(lines[-1][-1][4] - it[4]) < 0.006 and it[2] - lines[-1][-1][3] < 0.03:
            lines[-1].append(it)
        else:
            lines.append([it])
    out = []
    for grp in lines:
        txt = " ".join(g[0] for g in grp)
        conf = sum(g[1] for g in grp) / len(grp)
        out.append(Line(txt, conf, grp[0][2], grp[0][4]))
    return sorted(out, key=lambda l: (l.y, l.x))


def read_vector_pdf(path: Path) -> list[Line]:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        page = pdf.pages[0]
        W, H = page.width, page.height
        words = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=1.5)
        items = [(w["text"], 1.0, w["x0"] / W, w["x1"] / W, w["top"] / H) for w in words]
    return _group(items)


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def read_scan(path: Path) -> list[Line]:
    from PIL import Image

    W, H = Image.open(path).size
    result, _ = _ocr_engine()(str(path))
    items = []
    for box, text, conf in result or []:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append((text, float(conf), min(xs) / W, max(xs) / W, min(ys) / H))
    return _group(items)


# ---------------------------------------------------------------- parsing
# No leading word boundary and optional spaces, because OCR often drops them ("PERAMS4078").
SPEC_RE = re.compile(
    r"(AMS\s?-?\s?QQ-[A-Z]-\d{3}(?:/\d+)?|AMS\s?\d{4}|MIL-[A-Z]-\d{3,5}|ASTM\s?[A-Z]\d{2,4}"
    r"|AS\s?\d{3,4}|DEF\s?STAN\s?\d{2}-\d{2}|BMS\s?\d{1,2}-\d{1,2})(?![\d/])"
)


def norm_spec(s: str) -> str:
    s = compact(s)
    s = re.sub(r"^AMS(\d)", r"AMS \1", s)
    s = re.sub(r"^AMS-?QQ", "AMS-QQ", s)
    s = re.sub(r"^ASTM", "ASTM ", s)
    s = re.sub(r"^DEFSTAN", "DEF STAN ", s)
    s = re.sub(r"^BMS", "BMS ", s)
    return s


def compact(t: str) -> str:
    return re.sub(r"\s+", "", t.upper())


def find_specs(text: str) -> list[str]:
    return [norm_spec(m.group(1)) for m in SPEC_RE.finditer(clean(text).upper())]


def clean(t: str) -> str:
    t = t.replace("士", "±").replace("土", "±").replace("+-", "±").replace("+/-", "±")
    t = t.replace("—", "-").replace("–", "-").replace("~", "-")
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    return t


MATERIAL_KEYS = [("ALLI2050", ["2050"]), ("AL7075", ["7075"]), ("AL2024", ["2024"]),
                 ("TI64", ["6AL-4V", "6AL4V", "TI-6", "4911"]), ("SS174", ["17-4", "5643"]),
                 ("IN718", ["718", "INCONEL", "5662"])]
FINISH_KEYS = [("CAA", ["CHROMIC", "03-24"]), ("ANODISE_II", ["8625", "TYPE II"]),
               ("PASSIVATE", ["PASSIVAT", "2700"]), ("CADMIUM", ["CADMIUM", "416"]),
               ("BMS_PRIME", ["BMS", "PRIME"]), ("NONE", ["NONE"])]
NOTE_KEYS = [("FAI", ["AS9102", "FIRST ARTICLE"]), ("DEBURR", ["SHARP EDGES"]),
             ("MARKING", ["AS478", "MARK PART"]), ("NDT_PENETRANT", ["E1417", "PENETRANT"]),
             ("SHOT_PEEN", ["SHOT PEEN", "2430"]), ("HEAT_TREAT", ["HEAT TREAT", "2770"]),
             ("ITAR", ["ITAR", "EXPORT CONTROL"])]

LIN_RE = re.compile(r"(\d{1,4}\.\d{2})\s*[±+]\s*(\d?\.\d{3})(?!\d)(?!\s*/)")
DIA_RE = re.compile(r"(\d{1,3}\.\d{3})\s*\+\s*(\d?\.\d{3})\s*/\s*-\s*(\d?\.\d{3})")
PART_RE = re.compile(r"(?<![A-Z])([A-Z]{2})\s?-\s?(\d{2})\s?-\s?(\d{4})\s?-\s?(\d{2})(?!\d)")


def _keyed(text: str, table) -> str | None:
    u = compact(text)
    for key, kws in table:
        if any(compact(k) in u for k in kws):
            return key
    return None


def parse(lines: list[Line], source: str) -> Extraction:
    ex = Extraction(source=source, lines=[asdict(l) for l in lines])
    F = ex.fields
    for ln in lines:
        t = clean(ln.text)
        u = t.upper()
        if "part_no" not in F and (m := PART_RE.search(u)):
            F["part_no"] = Field("-".join(m.groups()), t, ln.conf)
        if "rev" not in F and (m := re.search(r"REV[:.\s]+([A-F])\b", u)):
            F["rev"] = Field(m.group(1), t, ln.conf)
        if "material" not in F and "MATERIAL" in u:
            raw = t.split(":", 1)[-1].strip()
            F["material"] = Field(_keyed(raw, MATERIAL_KEYS), raw, ln.conf)
        if "finish" not in F and "FINISH" in u:
            raw = t.split(":", 1)[-1].strip()
            F["finish"] = Field(_keyed(raw, FINISH_KEYS), raw, ln.conf)
        if "ra" not in F and (m := re.search(r"\bRa\s*(\d?\.\d)\b", t)):
            F["ra"] = Field(float(m.group(1)), t, ln.conf)
        if "envelope_mm" not in F and (m := re.search(
                r"OVERALL[:\s]+(\d+)\s*[xX×*]\s*(\d+)\s*[xX×*]\s*(\d+)", u)):
            F["envelope_mm"] = Field(tuple(int(g) for g in m.groups()), t, ln.conf)
        if "TOL" in u and "UNLESS" in u:
            continue  # general tolerance line, not a feature
        for m in DIA_RE.finditer(t):
            ex.dims.append({"kind": "dia", "nominal": float(m.group(1)), "plus": float(m.group(2)),
                            "minus": float(m.group(3)), "evidence": t, "conf": ln.conf})
        for m in LIN_RE.finditer(t):
            ex.dims.append({"kind": "lin", "nominal": float(m.group(1)), "plus": float(m.group(2)),
                            "minus": float(m.group(2)), "evidence": t, "conf": ln.conf})
        k = _keyed(u, NOTE_KEYS)
        if k and k not in ex.note_keys:
            ex.note_keys.append(k)
        ex.specs.extend(find_specs(t))
    ex.specs = sorted(set(ex.specs))
    return ex


def parse_email(text: str) -> dict:
    out: dict = {}
    if m := re.search(r"quote\s+([\d\s/]+?)\s+off", text, re.I):
        out["quantities"] = Field([int(x) for x in re.findall(r"\d+", m.group(1))], m.group(0), 1.0)
    if m := re.search(r"within\s+(\d+)\s+weeks", text, re.I):
        out["lead_weeks"] = Field(int(m.group(1)), m.group(0), 1.0)
    out["coc"] = Field(bool(re.search(r"certificate of conformity", text, re.I)),
                       "Certificate of Conformity" if re.search(
                           r"certificate of conformity", text, re.I) else "(not requested)", 1.0)
    if m := re.search(r"^From:\s*(\S+)", text, re.M):
        out["from"] = Field(m.group(1), m.group(0), 1.0)
    return out


def extract_package(folder: Path, use_scan: bool = False) -> Extraction:
    folder = Path(folder)
    if use_scan:
        ex = parse(read_scan(folder / "drawing_scan.png"), "ocr")
    else:
        ex = parse(read_vector_pdf(folder / "drawing.pdf"), "vector")
    ex.fields.update(parse_email((folder / "email.txt").read_text()))
    return ex
