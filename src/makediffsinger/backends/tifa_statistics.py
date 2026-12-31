"""Use TIFA's statistics callback for both diagnosis order and report files."""

import atexit
from functools import cache
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config import Resources
from .session import BackendSession

QUALITY_METRICS = ("agreement", "confidence", "determinacy", "monotonicity")


def statistics_session(tifa_repo=None):
    repo = Path(tifa_repo).resolve() if tifa_repo else Resources().repo("tifa")
    return _session(repo, os.getpid())


@cache
def _session(repo, pid):
    # Reuse TIFA imports across groups. Never share a worker pipe across a fork.
    session = BackendSession("tifa_statistics", Resources(tifa_repo=repo)).start()
    atexit.register(lambda: session.close() if os.getpid() == pid else None)
    return session


def pronunciation_records(words):
    """Detach TIFA's JSON-formatting dict subclass before leaving the worker."""
    records = []
    for word in words:
        alternatives = []
        for native in word["alternatives"]:
            score = native["score"]
            alternatives.append(dict(native, score=score if math.isfinite(score) else str(score)))
        records.append(dict(word, alternatives=alternatives))
    return records


class StatisticsAdapter:
    """Worker for already measured diagnostics. No model or checkpoint is loaded."""

    def __init__(self, runtime):
        try:
            from inference.callbacks import StatisticsCallback
        except ImportError as exc:
            raise ImportError(f"TIFA statistics require an initialized TIFA checkout and the inference extra. {exc}") from exc
        self.callback = StatisticsCallback
        self.runtime = runtime
        self.info = {}

    def rank(self, metrics):
        # TIFA currently exposes its ordering only through the statistics writer.
        with TemporaryDirectory() as tmp:
            callback = self.callback(save_dir=Path(tmp))
            callback._metric_records = metrics
            callback._save_stat_plots = lambda records: None
            callback.on_predict_end(None, None)
            rows = json.loads((Path(tmp) / "diagnosis.json").read_text(encoding="utf-8"))
            return [row["identifier"] for row in rows]

    def write_statistics(self, metrics, scores, directory, ranked, plots):
        from inference.callbacks import _CompactDict, _CompactEncoder

        for record in scores:
            for word in record["words"]:
                word["alternatives"] = [_CompactDict(row, score=float(row["score"])) for row in word["alternatives"]]
        callback = self.callback(save_dir=directory)
        required = {"num_skipped_tokens", *QUALITY_METRICS}
        uniform = all(row.keys() == metrics[0].keys() for row in metrics)
        if not ranked and uniform and required <= metrics[0].keys():
            callback._metric_records = metrics
            callback._score_records = scores
            if not plots:
                callback._save_stat_plots = lambda records: None
            callback.on_predict_end(None, None)
            return

        # Never sort TIFA's output a second time. Its tie order depends on the
        # original input. Sparse reports keep partial diagnostics after ranked ones.
        if not ranked:
            eligible = [r for r in metrics if required <= r.keys()]
            if eligible:
                by_id = {r["identifier"]: r for r in eligible}
                partial = [r for r in metrics if not required <= r.keys()]
                metrics = [by_id[k] for k in self.rank(eligible)] + partial
        (directory / "diagnosis.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        (directory / "scores.json").write_text(_CompactEncoder(indent=2, ensure_ascii=False).encode(scores), encoding="utf-8")
        if not plots:
            return
        if uniform:
            callback._save_stat_plots(metrics)
            return
        for field in QUALITY_METRICS:
            measured = [row for row in metrics if field in row]
            paired = [{field: row[field], "num_frames": row["num_frames"]} for row in measured if "num_frames" in row]
            callback._save_stat_plots(paired)
            if len(paired) != len(measured):
                callback._save_stat_plots([{field: row[field]} for row in measured])
