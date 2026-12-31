"""Explicit sample selection and separately defined duration summaries."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from fnmatch import fnmatchcase
import math
from numbers import Real

from .audio import audio_info
from .backends.tifa_statistics import QUALITY_METRICS, statistics_session
from .catalog import sample_dataset
from .metric_tails import MetricTails, metric_groups
from .types import Annotation, BatchResult


@dataclass
class QualityRule:
    bottom_fraction: float | None = None
    group_by: str | None = None
    metric_tails: MetricTails | None = None

    def __post_init__(self):
        if (self.bottom_fraction is None) == (self.metric_tails is None):
            raise ValueError("Choose either a bottom fraction or independent metric tails.")
        if self.metric_tails is not None and not isinstance(self.metric_tails, MetricTails):
            raise ValueError("metric_tails requires a MetricTails policy.")
        if self.bottom_fraction is not None and not 0 < self.bottom_fraction <= 1:
            raise ValueError("The review fraction must be in (0, 1].")
        if self.group_by not in {None, "speaker", "subset", "language"}:
            raise ValueError("group_by must be speaker, subset, language, or null.")


@dataclass
class Selection:
    samples: list[str] = field(default_factory=list)
    speakers: list[str] = field(default_factory=list)
    subsets: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)
    drop_bottom_fraction: float | None = None
    percentile_group: str | None = None
    quality_exclusions: dict[str, str] = field(default_factory=dict)
    drop_metric_tails: MetricTails | None = None


@dataclass
class Selected:
    annotations: list[Annotation]
    excluded: list[dict]
    criteria: dict
    details: dict = field(default_factory=dict)
    quality_removed: list[Annotation] = field(default_factory=list, repr=False)

    @property
    def quality_filter_applied(self):
        return (self.criteria.get("drop_bottom_fraction") is not None
                or self.criteria.get("drop_metric_tails") is not None or bool(self.criteria.get("quality_exclusions")))


def current_score(annotation, metric):
    if "quality" in annotation.stale:
        return None, "quality_outdated"
    value = annotation.quality.get(metric)
    if value is None:
        return None, "quality_missing"
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        return None, "quality_invalid"
    return float(value), None


def rank_quality(annotations, *, tifa_repo=None):
    """Return TIFA's prediction diagnosis order for the eligible population."""
    annotations = list(annotations)
    sample_dataset(a.sample for a in annotations)
    records, unavailable = [], []
    by_key = {}
    for annotation in annotations:
        if annotation.key in by_key:
            raise ValueError(f"Duplicate quality identifier: {annotation.key}")
        by_key[annotation.key] = annotation
        record = {"identifier": annotation.key}
        for field in ("num_skipped_tokens", *QUALITY_METRICS):
            value, reason = current_score(annotation, field)
            if not reason and field == "num_skipped_tokens" and (value < 0 or not value.is_integer()):
                reason = "quality_invalid"
            if reason:
                unavailable.append({"key": annotation.key, "reason": reason})
                break
            record[field] = int(value) if field == "num_skipped_tokens" else value
        else:
            records.append(record)

    keys = [r["identifier"] for r in records]
    if len(keys) > 1:
        order = statistics_session(tifa_repo).call("rank", metrics=records)
        if len(order) != len(keys) or set(order) != set(keys):
            raise RuntimeError("TIFA diagnosis identifiers differ from the quality population.")
        keys = order
    return [by_key[key] for key in keys], unavailable


def rank_quality_groups(annotations, group_by, *, tifa_repo=None):
    groups = defaultdict(list)
    for annotation in annotations:
        group = getattr(annotation.sample, group_by) if group_by else None
        groups[group].append(annotation)
    for group, entries in groups.items():
        ordered, unavailable = rank_quality(entries, tifa_repo=tifa_repo)
        yield group, ordered, unavailable


def quality_cutoff(size, fraction):
    return int(size * Decimal(str(fraction)))


def quality_groups(annotations, group_by, metric_tails=None, *, tifa_repo=None):
    ranked = rank_quality_groups(annotations, group_by, tifa_repo=tifa_repo)
    if metric_tails is not None:
        yield from metric_groups(metric_tails, group_by, ranked)
    else:
        for group, ordered, unavailable in ranked:
            yield group, ordered, unavailable, None, {}


def select_quality(annotations, rule: QualityRule, *, tifa_repo=None) -> Selected:
    """Return review candidates in TIFA order, retaining their original ranks."""
    scope = annotations if isinstance(annotations, Selected) else Selected(list(annotations), [], {})
    sample_dataset(a.sample for a in scope.annotations)
    selected, excluded = [], list(scope.excluded)
    populations, selected_details = [], []
    eligible = 0
    groups = quality_groups(scope.annotations, rule.group_by, rule.metric_tails, tifa_repo=tifa_repo)
    for group, ordered, unavailable, failures, details in groups:
        eligible += len(ordered)
        excluded.extend(unavailable)
        count = quality_cutoff(len(ordered), rule.bottom_fraction) if failures is None else len(failures)
        for rank, item in enumerate(ordered, 1):
            flagged = rank <= count if failures is None else item.key in failures
            if not flagged:
                excluded.append({"key": item.key, "reason": "outside_quality_rule"})
                continue
            selected.append(item)
            record = {"key": item.key, "group": group, "rank": rank}
            if failures is not None:
                record["failed_metrics"] = failures[item.key]
            selected_details.append(record)
        populations.append({"group": group, "eligible": len(ordered), "selected": count, **details})
    return Selected(selected, excluded, {"scope": scope.criteria, "quality": asdict(rule)}, {
        "population": len(scope.annotations), "eligible": eligible,
        "unavailable": len(scope.annotations) - eligible, "groups": populations,
        "selected": selected_details,
    })


def select(annotations, criteria: Selection | None = None, *, tifa_repo=None) -> Selected:
    criteria = criteria or Selection()
    annotations = list(annotations)
    sample_dataset(a.sample for a in annotations)
    if criteria.drop_bottom_fraction is not None and criteria.drop_metric_tails is not None:
        raise ValueError("Choose either a bottom fraction or independent metric tails.")
    if criteria.drop_bottom_fraction is not None and not 0 <= criteria.drop_bottom_fraction < 1:
        raise ValueError("drop_bottom_fraction must be in [0, 1).")
    if criteria.percentile_group not in {None, "speaker", "subset", "language"}:
        raise ValueError("percentile_group must be speaker, subset, language, or null.")
    unknown = criteria.quality_exclusions.keys() - {a.key for a in annotations}
    if unknown:
        raise ValueError(f"Unknown quality exclusion keys: {', '.join(sorted(unknown))}")
    if any(not isinstance(reason, str) or not reason.strip() for reason in criteria.quality_exclusions.values()):
        raise ValueError("Each explicit quality exclusion needs an annotation defect as its reason.")
    kept, excluded, removed = [], [], []
    for annotation in annotations:
        sample, reason = annotation.sample, None
        if criteria.samples and not any(fnmatchcase(sample.key, p) or fnmatchcase(sample.id, p) for p in criteria.samples):
            reason = "sample_filter"
        for field_name, allowed in (("speaker", criteria.speakers), ("subset", criteria.subsets),
                                    ("language", criteria.languages)):
            if allowed and not any(fnmatchcase(getattr(sample, field_name) or "", pattern) for pattern in allowed):
                reason = field_name + "_filter"
        if criteria.statuses and annotation.status not in criteria.statuses:
            reason = "status_filter"
        if reason:
            excluded.append({"key": sample.key, "reason": reason})
        elif sample.key in criteria.quality_exclusions:
            excluded.append({"key": sample.key, "reason": "annotation_defect",
                             "detail": criteria.quality_exclusions[sample.key]})
            removed.append(annotation)
        else:
            kept.append(annotation)
    if not criteria.drop_bottom_fraction and criteria.drop_metric_tails is None:
        return Selected(kept, excluded, asdict(criteria), quality_removed=removed)
    rule = QualityRule(criteria.drop_bottom_fraction, group_by=criteria.percentile_group,
                       metric_tails=criteria.drop_metric_tails)
    partition = select_quality(kept, rule, tifa_repo=tifa_repo)
    if rule.metric_tails is None:
        excluded.extend({"key": a.key, "reason": "bottom_quality_fraction"} for a in partition.annotations)
    else:
        limits = {r["group"]: r["cutoffs"] for r in partition.details["groups"]}
        for row in partition.details["selected"]:
            failed = row["failed_metrics"]
            detail = ", ".join(f"{m} {value} < {limits[row['group']][m]}" for m, value in failed.items())
            excluded.append({**row, "reason": "metric_tail", "detail": detail})
    tail_keys = {a.key for a in partition.annotations}
    return Selected([a for a in kept if a.key not in tail_keys], excluded, asdict(criteria),
                    {"quality_steps": [{"rule": asdict(rule), **partition.details}]}, removed + partition.annotations)


def summarize(items) -> dict:
    outcomes = items.outcomes if isinstance(items, BatchResult) else None
    annotations = [o.annotation for o in outcomes if o.annotation is not None] if outcomes is not None else list(items)
    samples = [o.sample for o in outcomes] if outcomes is not None else [a.sample for a in annotations]
    sources, clip_seconds, unavailable = {}, 0.0, []
    for sample in samples:
        try:
            info = audio_info(sample.audio)
            source = sample.metadata.get("origin_recording")
            if source:
                sources[source["path"]] = source["frames"] / source["sample_rate"]
            else:
                sources[sample.audio.path or sample.key] = info["source_seconds"]
            clip_seconds += info["clip_seconds"]
        except (OSError, ValueError, RuntimeError, ImportError):
            unavailable.append(sample.key)
    confidence = sorted(value for a in annotations if (value := current_score(a, "confidence")[0]) is not None)
    warnings = [{"key": o.sample.key, "code": i.code, "message": i.message}
                for o in outcomes or () for i in o.issues if i.severity == "warning"]
    return {"sample_count": len(samples), "warnings": warnings, "source_recordings": len(sources),
            "source_seconds": sum(sources.values()), "clip_seconds": clip_seconds,
            "annotation_seconds": sum(a.duration for a in annotations),
            "statuses": dict(Counter(o.status for o in outcomes)) if outcomes is not None
                        else dict(Counter(a.status for a in annotations)),
            "audio_unavailable": unavailable,
            "confidence": {"count": len(confidence), "minimum": min(confidence, default=None),
                           "maximum": max(confidence, default=None)},
            "samples_with_skipped_tokens": sum((current_score(a, "num_skipped_tokens")[0] or 0) > 0 for a in annotations)}
