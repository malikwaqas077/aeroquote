import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aeroquote import quote  # noqa: E402
from aeroquote.synth import generate  # noqa: E402


@pytest.fixture(scope="session")
def pkgs(tmp_path_factory):
    d = tmp_path_factory.mktemp("rfqs")
    ps = generate(d, n=6, seed=3, scans=True)
    return d, ps


@pytest.fixture(scope="session")
def model():
    return quote.train()


@pytest.fixture
def rng():
    return random.Random(0)
