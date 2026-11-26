"""The fields that can be asked about: wording, unit family, and the labels documents use.

Labels here locate evidence for grading. The structured parser has its own patterns in
structured/, so that the grader and the system under test do not share a regex.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Kind = Literal["mass", "energy", "time", "length", "emission", "ratio", "place", "date"]


class FieldSpec(BaseModel):
    name: str
    kind: Kind
    unit: str
    question: str
    labels: list[str]
    """Lowercase substrings; at least one must sit near the value for it to count as evidence."""
    window: int = 160
    """How many characters away a label may be."""


FIELDS: dict[str, FieldSpec] = {
    f.name: f
    for f in [
        FieldSpec(
            name="gwp_total",
            kind="emission",
            unit="kg CO2e",
            question="What is the estimated total carbon footprint of the {device}?",
            labels=[
                "carbon footprint",
                "ghg",
                "greenhouse",
                "emissions",
                "life cycle",
                "kgco2",
                "kg co2",
            ],
        ),
        FieldSpec(
            name="weight",
            kind="mass",
            unit="kg",
            question="What is the product weight of the {device}?",
            labels=["weight", "mass"],
        ),
        FieldSpec(
            name="lifetime",
            kind="time",
            unit="years",
            question="What product lifetime is assumed for the {device}?",
            labels=[
                "lifetime",
                "life time",
                "lifespan",
                "years of use",
                "period of use",
                "service life",
                "of use",
                "of product use",
                "life cycle",
            ],
        ),
        FieldSpec(
            name="screen_size",
            kind="length",
            unit="inch",
            question="What is the screen size of the {device}?",
            labels=["screen", "display", "panel"],
        ),
        FieldSpec(
            name="yearly_tec",
            kind="energy",
            unit="kWh",
            question="What is the yearly energy demand of the {device}?",
            labels=["energy demand", "tec", "energy consumption", "annual energy", "yearly"],
        ),
        FieldSpec(
            name="gwp_use_ratio",
            window=25,
            kind="ratio",
            unit="fraction",
            question="What share of the carbon footprint of the {device} comes from use?",
            labels=["use"],
        ),
        FieldSpec(
            name="gwp_manufacturing_ratio",
            window=25,
            kind="ratio",
            unit="fraction",
            question="What share of the carbon footprint of the {device} comes from manufacturing?",
            labels=["manufactur", "production"],
        ),
        FieldSpec(
            name="use_location",
            kind="place",
            unit="",
            question="Which use location is assumed for the {device}?",
            labels=["use location", "location of use", "use country", "use region"],
        ),
        FieldSpec(
            name="assembly_location",
            kind="place",
            unit="",
            question="Where is the {device} assembled?",
            labels=["assembly", "assembled", "final manufacturing", "manufacturing location"],
        ),
        FieldSpec(
            name="report_date",
            window=40,
            kind="date",
            unit="",
            question="When was the carbon footprint report for the {device} produced?",
            labels=["report produced", "issue date", "published", "report date"],
        ),
    ]
}
