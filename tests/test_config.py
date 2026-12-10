"""The example configuration must load and must equal the defaults (it says so)."""

from pathlib import Path

import yaml

from dofmricnap.bids import IngestConfig
from dofmricnap.plan import PreprocConfig

EXAMPLE = Path(__file__).resolve().parents[1] / "config" / "example.yaml"


def test_example_config_equals_defaults():
    data = yaml.safe_load(EXAMPLE.read_text())
    assert set(data) == {"ingest", "preprocess"}
    assert IngestConfig.from_dict(data["ingest"]) == IngestConfig()
    assert PreprocConfig.from_dict(data["preprocess"]) == PreprocConfig()
