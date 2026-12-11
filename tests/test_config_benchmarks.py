import subprocess
import sys
from pathlib import Path

import pytest

from minicode_py.benchmarks import (
    BenchmarkResult,
    evaluate_memory_ranking,
    evaluate_memory_recall,
    load_coding_tasks,
    load_memory_cases,
    meets_acceptance_targets,
    summarize_results,
)
from minicode_py.config import AppConfig, ConfigError
from minicode_py.paths import data_home, workspace_data_dir


def test_config_reads_secret_from_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")
    config = AppConfig.default(data_dir=tmp_path)

    assert config.provider.api_key == "test-secret"
    assert "test-secret" not in config.redacted_json()


def test_config_rejects_missing_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="DEEPSEEK_API_KEY"):
        AppConfig.default(data_dir=tmp_path)


def test_benchmark_summary_calculates_pass_rates_and_cost() -> None:
    summary = summarize_results(
        [
            BenchmarkResult(task_id="1", attempts=[True], cost_usd=0.01),
            BenchmarkResult(task_id="2", attempts=[False, True], cost_usd=0.02),
            BenchmarkResult(task_id="3", attempts=[False, False, False], cost_usd=0.03),
        ]
    )

    assert summary.pass_at_1 == pytest.approx(1 / 3)
    assert summary.pass_at_3 == pytest.approx(2 / 3)
    assert summary.total_cost_usd == pytest.approx(0.06)


def test_benchmark_acceptance_targets_require_expected_pass_rates() -> None:
    passing = summarize_results(
        [
            BenchmarkResult(task_id=str(index), attempts=[index < 15, index < 18])
            for index in range(20)
        ]
    )
    failing = summarize_results(
        [BenchmarkResult(task_id=str(index), attempts=[index < 14]) for index in range(20)]
    )

    assert meets_acceptance_targets(passing)
    assert not meets_acceptance_targets(failing)


def test_fixed_coding_benchmark_contains_twenty_unique_tasks() -> None:
    path = Path(__file__).parents[1] / "benchmarks" / "coding_tasks.json"

    tasks = load_coding_tasks(path)

    assert len(tasks) == 20
    assert len({task.id for task in tasks}) == 20
    assert all(task.verification for task in tasks)


def test_fixed_memory_dataset_reaches_recall_at_five(tmp_path: Path) -> None:
    path = Path(__file__).parents[1] / "benchmarks" / "memory_dataset.json"
    cases = load_memory_cases(path)

    summary = evaluate_memory_recall(cases, database=tmp_path / "benchmark-memory.db", k=5)

    assert len(cases) == 50
    assert len({case.id for case in cases}) == 50
    assert summary.cases == 50
    assert summary.recall_at_k >= 0.8


def test_smoke_dataset_still_saturates_recall_at_five(tmp_path: Path) -> None:
    """The original fixture must keep scoring 1.0: it is the smoke baseline.

    Saturation is a property of the fixture (50 unique records, no near
    neighbours), not evidence of retrieval quality. The hard fixture exists to
    show that difference.
    """
    path = Path(__file__).parents[1] / "benchmarks" / "memory_dataset.json"
    cases = load_memory_cases(path)

    summary = evaluate_memory_recall(cases, database=tmp_path / "smoke.db", k=5)

    assert summary.recall_at_k == pytest.approx(1.0)


def test_hard_dataset_adds_mechanical_distractors() -> None:
    path = Path(__file__).parents[1] / "benchmarks" / "memory_dataset_hard.json"
    cases = load_memory_cases(path)
    targets = [case for case in cases if not case.is_distractor]
    distractors = [case for case in cases if case.is_distractor]

    assert len(cases) == 200
    assert len(targets) == 50
    assert len(distractors) == 150
    # Every distractor points back at the case it was derived from.
    assert {case.source_case for case in distractors} == {case.id for case in targets}


def test_hard_dataset_ranking_is_meaningfully_contested(tmp_path: Path) -> None:
    """Top-1 must sit inside a band that neither saturates nor collapses.

    The band is keyed to the *committed* fixture, not to an arbitrary template. That is
    safe because the fixture is byte-reproducible: the generator test fails if the
    generator or its seed changes, and `make_memory_distractors.py --check` fails if the
    committed file drifts. A template change is therefore a deliberate act that should
    revisit these numbers, not something that silently slides past them.

    Why these bounds, given the measured 0.760-0.960 spread across nine templates
    (docs/BENCHMARKS.md):

    * Upper 0.82. The shipped template scores 0.80. The next template up scores 0.82
      (fillers=2, tags kept 2), so 0.82 is the tightest bound that still admits the
      neighbouring template. Anything looser — the previous 0.85, or a relative
      "not saturated" check at 0.90 — would let a fixture whose distractors stopped
      working (0.84) pass while the smoke fixture's 0.98 stays out of reach.
    * Lower 0.72. The sparsest template scores 0.76; a partially absorbed query lands
      at 0.58. 0.72 sits between them, so a generator that stopped producing real
      competitors fails without demanding an exact 0.80.
    * MRR 0.78-0.88. Shipped 0.8490; the nine templates span 0.8190-0.9690. The upper
      bound is the part the previous assertion lacked: `mrr >= 0.75` alone let a
      degenerate run (0.954) pass.
    """
    path = Path(__file__).parents[1] / "benchmarks" / "memory_dataset_hard.json"
    cases = load_memory_cases(path)

    summary = evaluate_memory_ranking(cases, database=tmp_path / "hard.db", k=5)

    assert summary.cases == 50
    assert 0.72 <= summary.top1_accuracy <= 0.82
    assert 0.78 <= summary.mrr <= 0.88


def test_hard_dataset_recall_at_five_is_not_evidence_of_ranking(tmp_path: Path) -> None:
    """recall@5 stays saturated even though top-1 does not.

    This is the point of the exercise: a metric that never moves cannot
    distinguish a good ranker from a lucky one.
    """
    path = Path(__file__).parents[1] / "benchmarks" / "memory_dataset_hard.json"
    cases = load_memory_cases(path)

    recall = evaluate_memory_recall(cases, database=tmp_path / "recall.db", k=5)
    ranking = evaluate_memory_ranking(cases, database=tmp_path / "rank.db", k=5)

    assert recall.recall_at_k == pytest.approx(1.0)
    assert ranking.top1_accuracy < 0.95


def test_memory_distractor_generator_is_reproducible(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "scripts" / "make_memory_distractors.py"
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"

    for destination in (first, second):
        result = subprocess.run(  # noqa: S603 - fixed argv, local script, no shell
            [sys.executable, str(script), "--output", str(destination)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr

    assert first.read_bytes() == second.read_bytes()


def test_project_paths_are_deterministic_and_support_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    override = tmp_path / "state"
    monkeypatch.setenv("MINICODE_HOME", str(override))

    first = workspace_data_dir(tmp_path)
    second = workspace_data_dir(tmp_path)

    assert data_home() == override.resolve()
    assert first == second
    assert first.parent == override.resolve() / "projects"
