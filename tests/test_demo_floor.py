import json
from pathlib import Path

from specsearch.demo import hit_at_10

FLOORS = json.loads((Path(__file__).parents[1] / "configs" / "floors.json").read_text())


def test_titled_chunks_stay_above_the_floor():
    assert hit_at_10(titled=True) >= FLOORS["demo_titled_hit@10"]


def test_untitled_chunks_are_the_harder_case():
    assert hit_at_10(titled=False) < hit_at_10(titled=True)
