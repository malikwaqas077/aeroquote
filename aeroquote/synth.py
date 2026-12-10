"""Synthetic RFQ packages: a customer email plus an engineering drawing.

Everything here is invented. The customers, part numbers and drawings are made up so the
pipeline can be tested end to end with known ground truth. The specifications quoted
(AMS, MIL, ASTM, AS) are real public standard numbers, used only as labels.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

CUSTOMERS = [
    ("Northwing Aerostructures", "NW"),
    ("Skyline Rotorcraft", "SR"),
    ("Avonlea Engine Services", "AE"),
    ("Kestrel Interiors", "KI"),
]
TITLES = ["BRACKET, SUPPORT", "FITTING, HINGE", "SPACER, FLANGED", "BUSH, BEARING",
          "CLIP, HARNESS", "LUG, ATTACHMENT", "PLATE, DOUBLER", "BLOCK, MOUNTING"]

# (drawing text, key, density kg/m3)
MATERIALS = [
    ("AL ALLOY 7075-T7351 PLATE PER AMS 4078", "AL7075", 2810),
    ("AL ALLOY 2024-T351 PER AMS-QQ-A-250/4", "AL2024", 2780),
    ("TI-6AL-4V ANNEALED PER AMS 4911", "TI64", 4430),
    ("STAINLESS 17-4PH H1025 PER AMS 5643", "SS174", 7800),
    ("INCONEL 718 PER AMS 5662", "IN718", 8190),
    ("AL-LI 2050-T84 PER AMS 4413", "ALLI2050", 2700),
]
MATERIAL_WEIGHTS = [0.32, 0.18, 0.16, 0.14, 0.12, 0.08]

FINISHES = [
    ("ANODISE PER MIL-A-8625 TYPE II CLASS 1", "ANODISE_II"),
    ("CHROMIC ACID ANODISE PER DEF STAN 03-24", "CAA"),
    ("PASSIVATE PER AMS 2700", "PASSIVATE"),
    ("CADMIUM PLATE PER AMS-QQ-P-416", "CADMIUM"),
    ("PRIME PER BMS 10-11", "BMS_PRIME"),
    ("NONE", "NONE"),
]
FINISH_FOR = {  # finishes that make sense per material family
    "AL": [0, 1, 4, 5], "TI": [5, 4], "SS": [2, 3], "IN": [5],
}

OPTIONAL_NOTES = [
    ("PENETRANT INSPECT PER ASTM E1417", "NDT_PENETRANT", 0.45),
    ("SHOT PEEN PER AMS 2430", "SHOT_PEEN", 0.2),
    ("HEAT TREAT PER AMS 2770", "HEAT_TREAT", 0.15),
    ("EXPORT CONTROLLED - ITAR", "ITAR", 0.1),
]


@dataclass
class Dim:
    kind: str          # "lin" or "dia"
    nominal: float
    plus: float
    minus: float

    def text(self) -> str:
        if self.kind == "lin":
            return f"{self.nominal:.2f} ±{self.plus:.3f}"
        return f"Ø{self.nominal:.3f} +{self.plus:.3f}/-{self.minus:.3f}"

    @property
    def band(self) -> float:
        return self.plus + self.minus


@dataclass
class Package:
    rfq_id: str
    customer: str
    part_no: str
    rev: str
    title: str
    material: str
    material_key: str
    finish: str
    finish_key: str
    envelope_mm: tuple
    dims: list = field(default_factory=list)
    ra: float = 1.6
    notes: list = field(default_factory=list)       # drawing note text
    note_keys: list = field(default_factory=list)
    quantities: list = field(default_factory=list)
    lead_weeks: int = 8
    coc: bool = True
    email: str = ""

    def specs(self) -> list[str]:
        from .extract import find_specs  # same normaliser as the extractor
        txt = " ".join([self.material, self.finish, *self.notes])
        return sorted(set(find_specs(txt)))

    def to_json(self) -> dict:
        d = asdict(self)
        d["dims"] = [asdict(x) for x in self.dims]
        d["specs"] = self.specs()
        return d


def _family(key: str) -> str:
    return {"AL7075": "AL", "AL2024": "AL", "ALLI2050": "AL", "TI64": "TI",
            "SS174": "SS", "IN718": "IN"}[key]


def make_package(i: int, rng: random.Random) -> Package:
    cust, pre = rng.choice(CUSTOMERS)
    part_no = f"{pre}-{rng.randint(20, 26)}-{rng.randint(1000, 9999)}-{rng.randint(1, 9):02d}"
    mat_txt, mat_key, _ = rng.choices(MATERIALS, MATERIAL_WEIGHTS)[0]
    fin_txt, fin_key = FINISHES[rng.choice(FINISH_FOR[_family(mat_key)])]
    big = rng.random() < 0.1
    L = rng.randint(1050, 1400) if big else rng.randint(30, 420)
    W = rng.randint(20, min(L, 300))
    H = rng.randint(6, 80)
    dims: list[Dim] = [Dim("lin", float(L), *(2 * [rng.choice([0.1, 0.2])])),
                       Dim("lin", float(W), *(2 * [rng.choice([0.05, 0.1, 0.2])]))]
    for _ in range(rng.randint(2, 6)):
        if rng.random() < 0.5:
            t = rng.choice([0.005, 0.01, 0.02, 0.05, 0.1])
            dims.append(Dim("lin", round(rng.uniform(5, min(L, 200)), 2), t, t))
        else:
            dims.append(Dim("dia", round(rng.uniform(2.5, 25), 3),
                            rng.choice([0.006, 0.012, 0.025, 0.05]), 0.0))
    notes, keys = ["INSPECT FIRST ARTICLE PER AS9102", "BREAK ALL SHARP EDGES 0.2-0.5 MM",
                   "MARK PART NO AND REV PER AS478"], ["FAI", "DEBURR", "MARKING"]
    for txt, key, p in OPTIONAL_NOTES:
        if rng.random() < p:
            notes.append(txt)
            keys.append(key)
    qtys = sorted(rng.sample([5, 10, 25, 50, 100, 250], rng.choice([1, 1, 2, 3])))
    pkg = Package(
        rfq_id=f"RFQ-{2600 + i}", customer=cust, part_no=part_no, rev=rng.choice("ABCDEF"),
        title=rng.choice(TITLES), material=mat_txt, material_key=mat_key, finish=fin_txt,
        finish_key=fin_key, envelope_mm=(L, W, H), dims=dims,
        ra=rng.choice([0.2, 0.4, 0.8, 1.6, 3.2]), notes=notes, note_keys=keys,
        quantities=qtys, lead_weeks=rng.choice([4, 6, 8, 10, 12]), coc=rng.random() < 0.85,
    )
    pkg.email = make_email(pkg, rng)
    return pkg


def make_email(p: Package, rng: random.Random) -> str:
    q = " / ".join(str(x) for x in p.quantities)
    qline = (f"Please quote {q} off" if len(p.quantities) > 1 else f"Please quote {q} off")
    greet = rng.choice(["Hi team,", "Good morning,", "Hello,"])
    coc = ("A Certificate of Conformity is required with each delivery."
           if p.coc else "Standard paperwork only.")
    return (
        f"From: procurement@{p.customer.split()[0].lower()}.example\n"
        f"Subject: {p.rfq_id} - request for quotation {p.part_no}\n\n"
        f"{greet}\n\n{qline} part number {p.part_no} rev {p.rev} ({p.title.title()}), "
        f"to the attached drawing.\nDelivery required within {p.lead_weeks} weeks of order. {coc}\n"
        f"Please confirm any deviations or technical queries with your quote.\n\n"
        f"Regards,\nPurchasing, {p.customer}\n"
    )


def render_drawing(p: Package, pdf_path: Path, png_path: Path | None = None,
                   rng: random.Random | None = None) -> None:
    """Draw a simplified A3 detail drawing. Saves a vector PDF and, optionally, a noisy 'scan'."""
    fig = plt.figure(figsize=(16.5, 11.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 420)
    ax.set_ylim(0, 297)
    ax.axis("off")
    ax.add_patch(Rectangle((10, 10), 400, 277, fill=False, lw=2))
    # part view
    L, W, _ = p.envelope_mm
    s = min(200 / L, 130 / W)
    x0, y0 = 40, 120
    ax.add_patch(Rectangle((x0, y0), L * s, W * s, fill=False, lw=1.6))
    holes = [d for d in p.dims if d.kind == "dia"]
    for k, d in enumerate(holes):
        cx = x0 + (k + 1) * L * s / (len(holes) + 1)
        ax.add_patch(Circle((cx, y0 + W * s / 2), max(2.0, d.nominal * s / 2), fill=False, lw=1.2))
    fs = 13
    ax.text(x0, y0 - 9, p.dims[0].text(), fontsize=fs)
    ax.text(x0 + L * s + 5, y0 + W * s / 2, p.dims[1].text(), fontsize=fs)
    ytxt = 100
    for d in p.dims[2:]:
        ax.text(x0, ytxt, d.text(), fontsize=fs)
        ytxt -= 9
    ax.text(x0 + L * s * 0.6, y0 + W * s + 6, f"Ra {p.ra}", fontsize=fs)
    # notes
    ax.text(270, 270, "NOTES:", fontsize=fs + 1, weight="bold")
    for k, n in enumerate([f"FINISH: {p.finish}", *p.notes]):
        ax.text(270, 260 - k * 9, f"{k + 1}. {n}", fontsize=fs - 2)
    # title block
    ax.add_patch(Rectangle((250, 10), 160, 72, fill=False, lw=1.5))
    rows = [f"CUSTOMER: {p.customer.upper()}", f"TITLE: {p.title}",
            f"PART NO: {p.part_no}    REV: {p.rev}", f"MATERIAL: {p.material}",
            f"OVERALL: {L} x {W} x {p.envelope_mm[2]} MM", "UNLESS STATED TOL ±0.1  DIMS IN MM"]
    for k, r in enumerate(rows):
        ax.text(254, 72 - k * 11, r, fontsize=fs - 3 if len(r) > 40 else fs - 1)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path)
    if png_path is not None:
        rng = rng or random.Random(0)
        fig.savefig(png_path, dpi=160)
        img = Image.open(png_path).convert("L")
        img = img.rotate(rng.uniform(-1.2, 1.2), expand=False, fillcolor=255)
        arr = np.asarray(img).astype(np.float32)
        arr = arr * rng.uniform(0.85, 0.95) + np.random.default_rng(rng.randint(0, 9999)).normal(
            12, 10, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(0.6))
        img.save(png_path)
    plt.close(fig)


def generate(out_dir: Path, n: int = 40, seed: int = 7, scans: bool = True) -> list[Package]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    pkgs = []
    for i in range(n):
        p = make_package(i, rng)
        d = out_dir / p.rfq_id
        d.mkdir(exist_ok=True)
        (d / "email.txt").write_text(p.email)
        render_drawing(p, d / "drawing.pdf", d / "drawing_scan.png" if scans else None, rng)
        (d / "truth.json").write_text(json.dumps(p.to_json(), indent=2))
        pkgs.append(p)
    return pkgs
