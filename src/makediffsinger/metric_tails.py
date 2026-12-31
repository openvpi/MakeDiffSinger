"""Review lower tails independently, without changing TIFA's diagnosis order."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from numbers import Real

import numpy as np

from .backends.tifa_statistics import QUALITY_METRICS


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value)


@dataclass
class MetricTails:
    """Automatic gap detection or reviewed cutoffs from a previous preview."""

    min_samples: int = 8
    min_gaps: dict[str, float] = field(default_factory=dict)
    reviewed: list[dict] | None = None

    def __post_init__(self):
        if type(self.min_samples) is not int or self.min_samples < 4:
            raise ValueError("min_samples must be an integer of at least four.")
        if not isinstance(self.min_gaps, dict) or any(
                k not in QUALITY_METRICS or not _finite(v) or v < 0 for k, v in self.min_gaps.items()):
            raise ValueError("min_gaps must map quality metrics to finite nonnegative values.")
        if self.reviewed is not None:
            if not isinstance(self.reviewed, list) or self.min_gaps or self.min_samples != 8:
                raise ValueError("Supply either an automatic policy or reviewed groups.")
            seen = set()
            for row in self.reviewed:
                if not isinstance(row, dict) or "group" not in row or not isinstance(row.get("cutoffs"), dict):
                    raise ValueError("Each reviewed group needs group and cutoffs.")
                group = row["group"]
                if group is not None and not isinstance(group, str):
                    raise ValueError("A group must be a name or null.")
                if group in seen:
                    raise ValueError(f"Duplicate cutoff group: {group!r}")
                seen.add(group)
                cutoffs = row["cutoffs"]
                if set(cutoffs) != set(QUALITY_METRICS) or not all(
                        value is None or _finite(value) for value in cutoffs.values()):
                    raise ValueError("Provide all four metric cutoffs as finite numbers or null.")

    @classmethod
    def from_preview(cls, report, *, group_by=None):
        """Load the editable cutoff fields, never the preview's cached decisions."""
        if not isinstance(report, dict) or report.get("group_by") != group_by or not isinstance(report.get("groups"), list):
            raise ValueError("Expected a metric preview with the same grouping.")
        groups = []
        for row in report["groups"]:
            if not isinstance(row, dict):
                raise ValueError("Invalid metric preview group.")
            groups.append({key: row[key] for key in ("group", "cutoffs", "population_sha256") if key in row})
        return cls(reviewed=groups)


def _suggest(scores, minimum, min_gap):
    if len(scores) < minimum:
        return None, {"reason": "small_group"}
    q1, median, q3 = map(float, np.quantile(scores, [.25, .5, .75]))
    spread = q3 - q1
    fence = q1 - 1.5 * spread
    required = max(min_gap, spread / 4)
    evidence = {"q1": q1, "median": median, "q3": q3, "lower_fence": fence, "required_gap": required}
    # Inspect adjacent distinct values on the low side only. A tied largest gap
    # keeps the shorter tail. The absolute guard also handles near-ceiling scores.
    best, cutoff = 0., None
    for left, right in zip(scores, scores[1:]):
        if left >= fence or median - left < 2 * min_gap:
            break
        gap = right - left
        if gap >= required and gap > best:
            best = gap
            cutoff = left + gap / 2
            if cutoff <= left:  # Adjacent floats may have no representable midpoint.
                cutoff = right
    evidence["reason"] = "low_gap" if cutoff is not None else "no_clear_gap"
    return cutoff, evidence


def evaluate_metrics(ordered, policy, reviewed=None):
    """Accept only scores at or above every active cutoff. Keep input order for display."""
    population = sorted((item.key, *(float(item.quality[m]) for m in QUALITY_METRICS),
                         int(item.quality["num_skipped_tokens"])) for item in ordered)
    signature = sha256(json.dumps(population, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
    if reviewed is not None and reviewed.get("population_sha256", signature) != signature:
        raise ValueError("Quality population changed since preview. Preview the current scope again.")
    cutoffs, evidence = {}, {}
    for i, metric in enumerate(QUALITY_METRICS, 1):
        scores = sorted(row[i] for row in population)
        if reviewed is None:
            cutoff, info = _suggest(scores, policy.min_samples, policy.min_gaps.get(metric, .01))
        else:
            cutoff = reviewed["cutoffs"][metric]
            info = {"reason": "reviewed"}
        cutoffs[metric] = cutoff
        count = sum(x < cutoff for x in scores) if cutoff is not None else 0
        evidence[metric] = {**info, "excluded": count,
                            "last_excluded": scores[count - 1] if count else None,
                            "first_retained": scores[count] if count < len(scores) else None}

    failures = {}
    for item in ordered:
        failed = {m: float(item.quality[m]) for m, cutoff in cutoffs.items()
                  if cutoff is not None and float(item.quality[m]) < cutoff}
        if failed:
            failures[item.key] = failed
    return failures, {"population_sha256": signature, "cutoffs": cutoffs, "metric_evidence": evidence}


def metric_groups(policy, group_by, ranked_groups):
    """Apply a single policy to all native groups. Catch partial or mismatched plans."""
    if not isinstance(policy, MetricTails):
        raise ValueError("Expected a MetricTails policy.")
    reviewed = None if policy.reviewed is None else {r["group"]: r for r in policy.reviewed}
    for group, ordered, unavailable in ranked_groups:
        if reviewed is not None and group not in reviewed:
            raise ValueError(f"No reviewed cutoffs for {group_by or 'collection'} group {group!r}.")
        failures, details = evaluate_metrics(ordered, policy, reviewed.pop(group) if reviewed is not None else None)
        yield group, ordered, unavailable, failures, details
    if reviewed:
        raise ValueError("Reviewed cutoffs include groups outside the current selection.")
