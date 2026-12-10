"""Score an application with a published JSON scorecard. Standard library only.

score = sum of the points of the bins the applicant falls into;
PD = 1 / (1 + odds), odds = exp((score - offset) / factor), with the 600 = 50:1, PDO 20 scale.
"""

import json
import math
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_VERSION = 1
_KEYS = ("version", "scale", "cutoff_pd", "meta", "features")


@dataclass
class Decision:
    score: float
    pd: float
    approved: bool
    reasons: list[str]
    points: dict[str, float]


def _is_missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _bin_points(feature: dict, x) -> tuple[float, bool]:
    """Points of the applicant's bin and whether that is the Missing bin."""
    if _is_missing(x):
        return feature["missing_points"], True
    if feature["kind"] == "numeric":
        return feature["points"][bisect_right(feature["splits"], float(x))], False  # [lo, hi)
    for group, pts in zip(feature["groups"], feature["points"], strict=True):
        if str(x) in group:
            return pts, False
    return feature["missing_points"], True  # category never seen in training


@dataclass
class Card:
    version: int
    scale: dict
    cutoff_pd: float
    meta: dict
    features: list[dict]

    @property
    def factor(self) -> float:
        return self.scale["pdo"] / math.log(2)

    @property
    def offset(self) -> float:
        return self.scale["base_score"] - self.factor * math.log(self.scale["base_odds"])

    def score(self, features: dict, top: int = 4) -> Decision:
        binned = {f["name"]: _bin_points(f, features.get(f["name"])) for f in self.features}
        points = {name: pts for name, (pts, _) in binned.items()}
        total = sum(points.values())
        pd = 1 / (1 + math.exp((total - self.offset) / self.factor))
        lost = []
        for f in self.features:
            # Best attainable points: a Missing bin ("no history") is not a target to reach.
            loss = max(0.0, max(f["points"]) - points[f["name"]])
            if loss > 1e-9:
                missing = binned[f["name"]][1]
                lost.append(
                    (loss, f.get("missing_reason", f["reason"]) if missing else f["reason"])
                )
        reasons: list[str] = []
        for _, text in sorted(lost, key=lambda t: -t[0]):
            if text not in reasons:  # two features can share one customer-facing reason
                reasons.append(text)
        return Decision(total, pd, pd <= self.cutoff_pd, reasons[:top], points)


def _check_feature(f: dict) -> None:
    """Raise ValueError naming the feature if it cannot be scored."""
    name = f.get("name", "<unnamed>")
    try:
        points, missing = f["points"], f["missing_points"]
        if f["kind"] == "numeric":
            n_bins, edges = len(f["splits"]) + 1, f["splits"]
            ok = list(edges) == sorted(edges)
        elif f["kind"] == "categorical":
            n_bins, ok = len(f["groups"]), all(isinstance(g, list) for g in f["groups"])
        else:
            raise ValueError(f"unknown kind {f['kind']!r}")
        if not ok or len(points) != n_bins:
            raise ValueError("bins and points do not match")
        if not all(isinstance(p, int | float) for p in [*points, missing]):
            raise ValueError("points must be numbers")
        f["reason"]  # noqa: B018 - required key
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"scorecard feature {name}: invalid ({e!r})") from None


def load_card(path: str | Path) -> Card:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in _KEYS if k not in data]
    if missing:
        raise ValueError(f"scorecard file is missing keys: {missing}")
    if data["version"] != SUPPORTED_VERSION:
        raise ValueError(
            f"scorecard version {data['version']} not supported (expected {SUPPORTED_VERSION})"
        )
    for f in data["features"]:
        _check_feature(f)
    return Card(**{k: data[k] for k in _KEYS})
