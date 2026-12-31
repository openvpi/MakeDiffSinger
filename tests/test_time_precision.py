"""Delivered timestamps are rounded from absolute seconds, across native model clocks."""
from copy import deepcopy
import csv
from dataclasses import replace
from decimal import Decimal
import re

import pytest

from makediffsinger.annotations import read_textgrid, write_textgrid
from makediffsinger.exporters.diffsinger import export_diffsinger, transcription
from makediffsinger.importers import import_transcriptions
from makediffsinger.storage import load_checkpoint, read_annotations, save_checkpoint, write_annotations
from makediffsinger.timing import frame_coordinates
from makediffsinger.types import Interval


def on_clock(annotation, hop, rate):
    # Preserve the fixture's syllable assignments, including a note slur.
    item = deepcopy(annotation)
    step = hop / rate
    times = {0: 0., .1: step, .2: 2 * step, .4: 3 * step, .7: 11 * step, 1.: 15 * step}
    item.duration = times[1.]
    item.tiers = {k: [replace(i, start=times[i.start], end=times[i.end]) for i in tier]
                  for k, tier in item.tiers.items()}
    item.provenance["game_grid"] = {"hop_size": hop, "sample_rate": rate}
    return item


@pytest.mark.parametrize(("hop", "rate", "phone_times", "note_times"), [
    (441, 44100, "0.010 0.010 0.090 0.040", "0.010 0.020 0.080 0.040"),
    (256, 44100, "0.006 0.006 0.052 0.023", "0.006 0.011 0.047 0.023"),
    # 11 * .0075 is just below .0825 in binary. Both layers must choose .083.
    (360, 48000, "0.008 0.007 0.068 0.030", "0.008 0.015 0.060 0.030"),
])
def test_shared_millisecond_edges(tmp_path, annotation, profiles, hop, rate, phone_times, note_times):
    item = on_clock(annotation, hop, rate)
    original = deepcopy(item)
    row = transcription(item, profiles)
    assert row["ph_dur"] == phone_times
    assert row["note_dur"] == note_times
    assert row["ph_num"] == "1 2 1" and row["note_slur"] == "0 0 1 0"
    path = write_annotations(item, tmp_path / "03-annotations")
    times = re.findall(r"\bx(?:min|max) = (\S+)", path.read_text(encoding="utf-8"))
    assert times and all(re.fullmatch(r"\d+\.\d{3}", t) for t in times)
    saved = read_annotations(path)
    assert not saved.edited_layers and not saved.stale
    assert transcription(saved, profiles) == row
    assert (item.duration, item.tiers) == (original.duration, original.tiers)
    for key, durations in [("phones", phone_times), ("notes", note_times)]:
        cursor = Decimal(0)
        for interval, length in zip(saved.tiers[key], durations.split(), strict=True):
            assert Decimal(str(interval.start)) == cursor
            cursor += Decimal(length)
            assert Decimal(str(interval.end)) == cursor
        assert cursor == Decimal(str(saved.duration))

    export = tmp_path / "train"
    result = export_diffsinger([saved], export, profiles=profiles, copy_audio=False)
    assert not result["failed"]
    table = export / result["selected"][0]["csv"]
    with table.open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == [row]
    imported, = import_transcriptions(table).annotations
    assert transcription(imported, game_grid=item.provenance["game_grid"]) == row


def test_intermediate_seconds_and_legacy_input_keep_precision(tmp_path, annotation):
    item = on_clock(annotation, 256, 44100)
    archive = write_annotations(item, tmp_path / ".work/fa", archive_fa=True)
    assert read_textgrid(archive) == (item.duration, item.tiers)
    path = tmp_path / "state.json"
    save_checkpoint(item, path)
    saved = load_checkpoint(path)
    assert (saved.duration, saved.tiers) == (item.duration, item.tiers)
    assert item.tiers["phones"][0].end == 256 / 44100
    # A final asset may also have a PFML sidecar. That doesn't make it an intermediate.
    final = write_annotations(item, tmp_path / "03-annotations", archive_fa=True)
    assert read_annotations(final).tiers["phones"][0].end == .006
    assert read_annotations(archive).tiers == item.tiers


def test_reprojecting_saved_times_does_not_change_unedited_boundaries():
    times = [0., .35, .95, 1.91, 2.]
    positions = frame_coordinates({"phones": times}, .01, 200, 10)
    assert [positions[t] for t in times] == times
    step = 256 / 44100
    precise = frame_coordinates({"phones": [0., step]}, step, 1, 10)
    assert precise[step] == step and precise[step] != .006


def test_edited_layers_compare_against_serialized_times(tmp_path, annotation):
    item = on_clock(annotation, 256, 44100)
    item.edited_layers = ["phones"]
    root = tmp_path / "03-annotations"
    path = write_annotations(item, root)
    first = path.read_bytes()
    write_annotations(item, root, overwrite=True)
    assert path.read_bytes() == first

    # A real change to a delivered boundary is still protected.
    phones = item.tiers["phones"]
    phones[0] = replace(phones[0], end=.007)
    phones[1] = replace(phones[1], start=.007)
    with pytest.raises(RuntimeError, match="edited layers"):
        write_annotations(item, root, overwrite=True)
    assert not path.with_name(path.name + ".tmp").exists()
    assert path.read_bytes() == first


def test_import_accumulates_decimal_seconds_without_rounding_inputs(tmp_path):
    table = tmp_path / "transcriptions.csv"
    table.write_text("name,ph_seq,ph_dur\nunit,aa aa aa,0.100 0.200 0.123456789\n", encoding="utf-8")
    item, = import_transcriptions(table).annotations
    assert [p.end for p in item.tiers["phones"]] == [.1, .3, .423456789]
    path = tmp_path / "unit.TextGrid"
    write_textgrid(item, path)
    length, tiers = read_textgrid(path)
    assert item.duration == .423456789
    assert length == .423 and tiers["phones"][-1].end == length


def test_repeated_fractional_frames_do_not_drift(annotation, profiles):
    step = 256 / 44100
    annotation.provenance["game_grid"] = {"hop_size": 256, "sample_rate": 44100}
    annotation.duration = 1000 * step
    # One group with a slur, so individual note lengths must add up to the phone.
    annotation.tiers = {
        "phones": [Interval(0, annotation.duration, "aa")],
        "words": [Interval(0, annotation.duration, "aa")],
        "notes": [Interval(i * step, (i + 1) * step, "C4") for i in range(1000)],
    }
    row = transcription(annotation, profiles)
    assert row["ph_dur"] == "5.805"
    assert set(row["note_dur"].split()) == {"0.005", "0.006"}
    assert sum(map(Decimal, row["note_dur"].split())) == Decimal("5.805")


def test_submillisecond_collision_is_local_and_preserves_existing_output(tmp_path, annotation, profiles):
    path = tmp_path / "kept.TextGrid"
    write_textgrid(annotation, path)
    before = path.read_bytes()
    short = on_clock(annotation, 16, 48000)
    short.sample.id = "short"
    with pytest.raises(ValueError, match="1 ms"):
        write_textgrid(short, path)
    assert path.read_bytes() == before
    result = export_diffsinger([short, annotation], tmp_path / "export", profiles=profiles, copy_audio=False)
    assert [r["key"] for r in result["selected"]] == [annotation.key]
    failed, = result["failed"]
    assert failed["key"] == short.key and "1 ms" in failed["reason"]
