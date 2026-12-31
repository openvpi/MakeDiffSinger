"""Independent score cutoffs and a separate, unchanged TIFA display order."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from makediffsinger.api import MetricTails, QualityRule, Selection, quality_tail_summary, select, select_quality
from makediffsinger.selection import QUALITY_METRICS
from makediffsinger.storage import write_annotations
from scripts import export_diffsinger, quality_tail, review_pack


def population(template, n=12):
    items = []
    for i in range(n):
        item = deepcopy(template)
        item.sample.id = f"clip_{i:02d}"
        item.quality = dict.fromkeys(QUALITY_METRICS, .9)
        item.quality["num_skipped_tokens"] = 0
        items.append(item)
    return items


@pytest.fixture
def items(annotation, monkeypatch):
    # Prescribe a display order independently of the scores for the core tests.
    class Session:
        def call(self, operation, metrics):
            assert operation == "rank"
            return [row["identifier"] for row in metrics]
    monkeypatch.setattr("makediffsinger.selection.statistics_session", lambda _: Session())
    rows = population(annotation)
    rows[1].quality["confidence"] = rows[7].quality["confidence"] = .3
    rows[7].quality["determinacy"] = .2
    rows[9].quality["monotonicity"] = .4
    return rows


def test_any_failure_flags_once_and_preserves_display_rank(items):
    preview = quality_tail_summary(items, Selection(), preview_metric_tails=MetricTails())
    group, = preview["groups"]
    assert group["cutoffs"] == pytest.approx({"agreement": None, "confidence": .6,
                                             "determinacy": .55, "monotonicity": .65})
    assert group["metric_evidence"]["confidence"]["excluded"] == 2
    assert group["metric_evidence"]["agreement"]["reason"] == "no_clear_gap"
    assert preview["preview"]["ranked_excluded"] == 3
    selected = group["preview"]["selected"]
    assert [x["rank"] for x in selected] == [2, 8, 10]
    assert selected[1]["failed_metrics"] == {"confidence": .3, "determinacy": .2}
    reviewed = MetricTails.from_preview(json.loads(json.dumps(preview)))
    chosen = select_quality(items, QualityRule(metric_tails=reviewed))
    assert [x.key for x in chosen.annotations] == [items[i].key for i in (1, 7, 9)]
    assert chosen.details["selected"] == [dict(row, group=None) for row in selected]
    for policy in (MetricTails(), reviewed):
        result = select(reversed(items), Selection(drop_metric_tails=policy))
        assert [x.key for x in result.quality_removed] == [items[i].key for i in (9, 7, 1)]
        assert len(result.annotations) == 9 and all(x["reason"] == "metric_tail" for x in result.excluded)
        assert all(x.quality == items[int(x.sample.id[-2:])].quality for x in result.annotations)


def test_equal_boundary_passes_and_reviewed_null_disables(items):
    report = quality_tail_summary(items, Selection(), preview_metric_tails=MetricTails())
    limits = report["groups"][0]["cutoffs"]
    limits.update(confidence=.3, determinacy=None, monotonicity=.401)
    removed = select(items, Selection(drop_metric_tails=MetricTails.from_preview(report))).quality_removed
    assert removed == [items[9]]
    items[5].quality["agreement"] = .8
    with pytest.raises(ValueError, match="population changed"):
        select(items, Selection(drop_metric_tails=MetricTails.from_preview(report)))


def test_missing_invalid_and_stale_are_not_dropped_or_used(items):
    items[1].stale = ["quality"]
    items[7].quality.pop("determinacy")
    items[9].quality["agreement"] = float("nan")
    result = select(items, Selection(drop_metric_tails=MetricTails()))
    assert not result.quality_removed and result.annotations == items
    step, = result.details["quality_steps"]
    assert step["eligible"] == 9 and step["unavailable"] == 3
    assert all(x is None for x in step["groups"][0]["cutoffs"].values())
    for item in items:
        item.stale = ["quality"]
    group, = quality_tail_summary(items, Selection(), preview_metric_tails=MetricTails())["groups"]
    assert group["eligible"] == 0 and group["preview"]["retained"] == len(items)


def test_multiple_groups_and_exact_exclusions(items):
    items[-1].sample.speaker = "other"
    items[-1].quality["confidence"] = -.8
    scope = Selection(percentile_group="speaker", quality_exclusions={items[1].key: "Verified defect"})
    report = quality_tail_summary(items, scope, preview_metric_tails=MetricTails())
    one, two = report["groups"]
    assert one["eligible"] == 10 and two["eligible"] == 1
    assert two["metric_evidence"]["confidence"]["reason"] == "small_group"
    assert two["preview"]["selected"] == []
    with pytest.raises(ValueError, match="same grouping"):
        MetricTails.from_preview(report, group_by="language")
    policy = MetricTails.from_preview(report, group_by="speaker")
    criteria = replace(scope, drop_metric_tails=policy)
    result = select(items, criteria)
    assert result.quality_removed == [items[i] for i in (1, 7, 9)]
    assert items[-1] in result.annotations
    with pytest.raises(ValueError, match="outside"):
        select(items[:-1], criteria)
    report["groups"].pop()
    with pytest.raises(ValueError, match="No reviewed"):
        select(items, replace(scope, drop_metric_tails=MetricTails.from_preview(report, group_by="speaker")))


def test_small_constant_and_near_ceiling_scores(items):
    for row in items:
        row.quality.update(dict.fromkeys(QUALITY_METRICS, 1.))
    items[0].quality["agreement"] = .9979
    items[1].quality["confidence"] = .95
    # Large relative variation near the ceiling alone does not justify a flag.
    assert not select(items[:7], Selection(drop_metric_tails=MetricTails())).quality_removed
    assert select(items, Selection(drop_metric_tails=MetricTails())).quality_removed == [items[1]]
    policy = MetricTails(min_gaps={"confidence": .1})
    assert not select(items, Selection(drop_metric_tails=policy)).quality_removed


def test_choose_largest_low_gap_and_prefer_shorter_tied_gap(items):
    for row in items:
        row.quality.update(dict.fromkeys(QUALITY_METRICS, .75))
    items[0].quality["confidence"] = -.25
    items[1].quality["confidence"] = .25
    assert select(items, Selection(drop_metric_tails=MetricTails())).quality_removed == items[:1]
    items[1].quality["confidence"] = .125
    assert select(items, Selection(drop_metric_tails=MetricTails())).quality_removed == items[:2]


def test_invalid_and_conflicting_rules(items):
    for config in ({"min_samples": 1}, {"min_gaps": {"score": .4}}, {"min_gaps": {"confidence": float("inf")}},
                   {"reviewed": [{"group": None, "cutoffs": {}}]}):
        with pytest.raises(ValueError):
            MetricTails(**config)
    with pytest.raises(ValueError, match="either"):
        QualityRule(.5, metric_tails=MetricTails())
    with pytest.raises(ValueError, match="either"):
        select(items, Selection(drop_bottom_fraction=0, drop_metric_tails=MetricTails()))
    with pytest.raises(ValueError, match="either"):
        quality_tail_summary(items, Selection(), preview_fraction=.05, preview_metric_tails=MetricTails())


def test_preview_file_controls_review_and_export(tmp_path, items, profiles, monkeypatch, capsys):
    root = tmp_path / "03-annotations"
    for item in items:
        write_annotations(item, root)
    policy = tmp_path / "policy.json"
    policy.write_text('{"min_samples":8,"min_gaps":{"agreement":0.02}}', encoding="utf-8")
    assert quality_tail.main([str(root), "--preview-metric-tails", str(policy), "--percentile-group", "speaker"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["preview"]["ranked_excluded"] == 3
    report["groups"][0]["cutoffs"]["monotonicity"] = None
    file = tmp_path / "reviewed.json"
    file.write_text(json.dumps(report), encoding="utf-8")
    assert review_pack.main([str(root), "--metric-tails", str(file), "--group-by", "speaker",
                             "--output", str(tmp_path / "review")]) == 0
    keys = [items[i].key for i in (1, 7)]
    assert json.loads(capsys.readouterr().out)["samples"] == keys
    saved = json.loads((tmp_path / "review/review-samples.json").read_text(encoding="utf-8"))
    assert [row["rank"] for row in saved["selection_details"]["selected"]] == [2, 8]
    monkeypatch.setattr(export_diffsinger, "get_profiles", lambda _: profiles)
    assert export_diffsinger.main([str(root), "--drop-metric-tails", str(file), "--percentile-group", "speaker",
                                   "--no-audio", "--output", str(tmp_path / "train")]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["samples"] == 10 and summary["quality_filter"]["mode"] == "metric_tails"
    assert [r["key"] for r in summary["quality_filter"]["excluded"]] == keys
    page = (tmp_path / "05-review-and-decisions/quality-review.md").read_text(encoding="utf-8")
    assert "confidence" in page and "determinacy" in page and "monotonicity" not in page
    evidence = json.loads((tmp_path / "05-review-and-decisions/quality-review.json").read_text(encoding="utf-8"))
    assert evidence["excluded"][1]["failed_metrics"] == {"confidence": .3, "determinacy": .2}
    assert len(list(root.rglob("*.TextGrid"))) == len(items)
