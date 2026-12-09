"""The test split is scored once: a second run must refuse unless explicitly told otherwise."""

from __future__ import annotations

import numpy as np
import pytest

import src.evaluation as ev


@pytest.fixture
def scored_doc(tmp_path, monkeypatch):
    doc = tmp_path / "phase5_results.md"
    doc.write_text("# Phase 5\n\n## Part D — Final test evaluation\n", encoding="utf-8")
    monkeypatch.setattr(ev, "RESULTS_DOC", doc)

    def _must_not_load():
        raise AssertionError("test rows were loaded")

    monkeypatch.setattr(ev, "_load_test_Xy", _must_not_load)
    return doc


def test_the_committed_results_record_a_scored_test_split():
    assert ev.already_scored_test_split()  # so the guard is live in this repo


def test_part_d_refuses_to_rescore_before_loading_test_rows(scored_doc):
    with pytest.raises(RuntimeError, match="already scored"):
        ev.part_d(model=None, prob_val=np.array([0.1]), y_val=np.array([0]), threshold=0.5)


def test_run_refuses_before_doing_any_work(scored_doc, monkeypatch):
    monkeypatch.setattr(ev, "load_winner", lambda: pytest.fail("run() went past the guard"))
    with pytest.raises(RuntimeError, match=ev.RESCORE_FLAG):
        ev.run()


def test_the_explicit_flag_or_a_fresh_project_lets_it_through(scored_doc, tmp_path, monkeypatch):
    ev.guard_test_rescore(allow_rescore=True)          # explicit flag: allowed
    monkeypatch.setattr(ev, "RESULTS_DOC", tmp_path / "missing.md")
    ev.guard_test_rescore(allow_rescore=False)         # never scored: allowed
