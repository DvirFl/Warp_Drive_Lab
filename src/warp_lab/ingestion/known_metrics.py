"""Registry of known warp/FTL-shortcut metrics from the literature.

Two entries (Natário, Van Den Broeck) have a real, working
``MetricCandidate`` behind them (see ``metrics/literature.py``) and are
fully scoreable through ``physics.scoring.score_candidate`` — the exact
same pipeline generated candidates go through. The other three
(Krasnikov, Lentz, Bobrick-Martire) are registered with accurate citation
metadata but ``candidate_factory=None``: implementing them honestly would
need either a fundamentally different representation than this
codebase's point-local ``MetricCandidate`` (Krasnikov's tube is a
path-prepared construction, not a point-evaluable bubble), a multi-field
theory beyond vacuum GR (Lentz's Einstein-Maxwell-plasma solitons), or is
a classification framework rather than a single metric (Bobrick-Martire)
— better to say so than to force a misleading simplification.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from warp_lab.metrics.base import MetricCandidate


@dataclass
class KnownMetricEntry:
    title: str
    authors: str
    year: int
    source_url: str
    abstract: str
    extracted_params: dict
    candidate_factory: Callable[[], MetricCandidate] | None


def _natario_factory() -> MetricCandidate:
    from warp_lab.metrics.literature import NatarioCandidate

    return NatarioCandidate({"v_s": 2.0, "radius": 1.0, "width": 0.3, "amplitude": 1.0, "x_s0": 0.0})


def _van_den_broeck_factory() -> MetricCandidate:
    from warp_lab.metrics.literature import VanDenBroeckCandidate

    return VanDenBroeckCandidate()


KNOWN_METRICS: dict[str, KnownMetricEntry] = {
    "natario_2002": KnownMetricEntry(
        title="Warp drive with zero expansion",
        authors="José Natário",
        year=2002,
        source_url="https://arxiv.org/abs/gr-qc/0110086",
        abstract=(
            "Constructs a warp-drive shift vector as an exact curl (divergence-free by "
            "construction), so the bubble carries no volume expansion or contraction "
            "anywhere -- only shear -- unlike Alcubierre's plain-bump shift."
        ),
        extracted_params={"v_s": 2.0, "radius": 1.0, "width": 0.3, "amplitude": 1.0, "x_s0": 0.0},
        candidate_factory=_natario_factory,
    ),
    "van_den_broeck_1999": KnownMetricEntry(
        title="A 'warp drive' with more reasonable total energy requirements",
        authors="Chris Van Den Broeck",
        year=1999,
        source_url="https://arxiv.org/abs/gr-qc/9905084",
        abstract=(
            "Adds a conformal 'neck' to the Alcubierre metric: the ship's interior volume "
            "can be made macroscopically large while the exterior opening connecting to "
            "flat space stays microscopic, aiming to sharply cut the total exotic energy "
            "an Alcubierre-style bubble needs."
        ),
        extracted_params={
            "v_s": 2.0, "radius": 1.0, "sigma": 8.0,
            "b_max": 1e2, "neck_radius": 0.3, "neck_sigma": 15.0, "x_s0": 0.0,
        },  # fmt: skip
        candidate_factory=_van_den_broeck_factory,
    ),
    "krasnikov_1995": KnownMetricEntry(
        title="Hyperfast travel in general relativity (\"Krasnikov tube\")",
        authors="Serguei Krasnikov",
        year=1995,
        source_url="https://arxiv.org/abs/gr-qc/9511068",
        abstract=(
            "A tube of modified spacetime prepared in advance along a ship's outbound "
            "path: light cones inside the tube tip over so a *return* trip can be "
            "arbitrarily short in Earth time, without literal FTL travel or (Krasnikov "
            "argues) violating causality. Requires the path to be pre-established -- it "
            "cannot be used for a spontaneous trip -- and still needs negative energy "
            "density (Everett & Roman 1997, Phys. Rev. D 56, 2100)."
        ),
        extracted_params={},
        candidate_factory=None,  # path-prepared 'tube' construction, not a point-local bubble metric
    ),
    "lentz_2021": KnownMetricEntry(
        title="Breaking the warp barrier: hyper-fast solitons in Einstein-Maxwell-plasma theory",
        authors="Erik W. Lentz",
        year=2021,
        source_url="https://arxiv.org/abs/2006.07125",
        abstract=(
            "Proposes soliton solutions claimed to permit superluminal travel while "
            "satisfying the weak energy condition (positive energy only), sourced by a "
            "plasma via the Einstein-Maxwell-plasma system rather than vacuum GR. "
            "Contested: Santiago, Schuster & Visser, 'Generic warp drives violate the "
            "null energy condition' (arXiv:2105.03079), argue this and similar "
            "positive-energy claims (Bobrick-Martire, Fell-Heisenberg) do not hold up "
            "under a more careful energy-condition analysis."
        ),
        extracted_params={},
        candidate_factory=None,  # needs a multi-field (metric + EM + plasma) solver, not just g_mu_nu
    ),
    "bobrick_martire_2021": KnownMetricEntry(
        title="Introducing physical warp drives",
        authors="Alexey Bobrick, Gianni Martire",
        year=2021,
        source_url="https://arxiv.org/abs/2102.06824",
        abstract=(
            "A general classification of warp-drive spacetimes: shows any warp drive "
            "(Alcubierre included) is equivalent to a shell of matter moving inertially "
            "-- so all warp drives require propulsion -- and that a subclass of "
            "*subluminal*, spherically symmetric warp drives can be built from positive-"
            "energy matter, plus Alcubierre-metric variants cutting exotic energy "
            "requirements by roughly two orders of magnitude. A framework and family of "
            "results, not a single metric; see lentz_2021's entry for the energy-"
            "condition critique this shares."
        ),
        extracted_params={},
        candidate_factory=None,  # a classification framework / family of results, not one metric
    ),
}
