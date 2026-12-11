import json
from pathlib import Path

from pydantic import BaseModel, Field

from minicode_py.memory import MemoryKind, MemoryStore


class CodingBenchmarkTask(BaseModel):
    id: str = Field(min_length=1, pattern=r"^[a-z0-9-]+$")
    title: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    category: str = Field(min_length=1)
    verification: list[str] = Field(min_length=1)


class MemoryBenchmarkCase(BaseModel):
    id: str = Field(min_length=1, pattern=r"^[a-z0-9-]+$")
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    tags: list[str] = Field(min_length=1)
    query: str = Field(min_length=1)
    # Set on generated distractors. Only cases without it are scored; every
    # record still participates in the corpus.
    source_case: str | None = None

    @property
    def is_distractor(self) -> bool:
        return self.source_case is not None


class MemoryBenchmarkSummary(BaseModel):
    cases: int
    hits: int
    k: int
    recall_at_k: float


class MemoryRankingSummary(BaseModel):
    """Ranking quality that stays meaningful when every answer is in the top k."""

    cases: int
    k: int
    top1_accuracy: float
    mrr: float


class BenchmarkResult(BaseModel):
    task_id: str
    attempts: list[bool] = Field(min_length=1, max_length=3)
    cost_usd: float = Field(default=0.0, ge=0.0)
    retries: int = Field(default=0, ge=0)


class BenchmarkSummary(BaseModel):
    tasks: int
    pass_at_1: float
    pass_at_3: float
    total_cost_usd: float
    total_retries: int


def summarize_results(results: list[BenchmarkResult]) -> BenchmarkSummary:
    if not results:
        return BenchmarkSummary(
            tasks=0, pass_at_1=0.0, pass_at_3=0.0, total_cost_usd=0.0, total_retries=0
        )
    return BenchmarkSummary(
        tasks=len(results),
        pass_at_1=sum(result.attempts[0] for result in results) / len(results),
        pass_at_3=sum(any(result.attempts[:3]) for result in results) / len(results),
        total_cost_usd=sum(result.cost_usd for result in results),
        total_retries=sum(result.retries for result in results),
    )


def meets_acceptance_targets(summary: BenchmarkSummary) -> bool:
    return summary.tasks == 20 and summary.pass_at_1 >= 0.75 and summary.pass_at_3 >= 0.90


def _load_json_list(path: Path) -> list[object]:
    payload: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Benchmark fixture must contain a JSON array: {path}")
    return payload


def load_coding_tasks(path: Path) -> list[CodingBenchmarkTask]:
    tasks = [CodingBenchmarkTask.model_validate(item) for item in _load_json_list(path)]
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("Coding benchmark task IDs must be unique")
    return tasks


def load_memory_cases(path: Path) -> list[MemoryBenchmarkCase]:
    cases = [MemoryBenchmarkCase.model_validate(item) for item in _load_json_list(path)]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Memory benchmark case IDs must be unique")
    return cases


def evaluate_memory_recall(
    cases: list[MemoryBenchmarkCase], *, database: Path, k: int = 5
) -> MemoryBenchmarkSummary:
    if k < 1:
        raise ValueError("k must be at least 1")
    if database.exists():
        raise ValueError("Memory benchmark database must not already exist")
    store = MemoryStore(database)
    expected_ids: dict[str, str] = {}
    for case in cases:
        memory_id = store.propose(
            kind=MemoryKind.EXPERIENCE,
            title=case.title,
            content=case.content,
            source_session="memory-benchmark",
            tags=case.tags,
        )
        store.approve(memory_id)
        if not case.is_distractor:
            expected_ids[case.id] = memory_id

    hits = 0
    scored = 0
    for case in cases:
        if case.is_distractor:
            # Distractors are indexed but have no expected answer of their own,
            # so scoring them would report a retrieval miss that never happened.
            continue
        scored += 1
        retrieved = store.search(case.query, limit=k)
        if expected_ids[case.id] in {record.id for record in retrieved}:
            hits += 1
    recall = hits / scored if scored else 0.0
    return MemoryBenchmarkSummary(cases=scored, hits=hits, k=k, recall_at_k=recall)


def evaluate_memory_ranking(
    cases: list[MemoryBenchmarkCase], *, database: Path, k: int = 5
) -> MemoryRankingSummary:
    """Score *ordering* quality, not just presence in the result window.

    Recall@k saturates at 1.0 on a fixture without distractors, so it cannot
    distinguish a good ranker from a lucky one. Top-1 accuracy and MRR keep
    discriminating once near-neighbour records are present.

    Distractors (``source_case`` set) are indexed but not scored: they have no
    expected answer of their own.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if database.exists():
        raise ValueError("Memory benchmark database must not already exist")
    store = MemoryStore(database)
    expected_ids: dict[str, str] = {}
    for case in cases:
        memory_id = store.propose(
            kind=MemoryKind.EXPERIENCE,
            title=case.title,
            content=case.content,
            source_session="memory-benchmark",
            tags=case.tags,
        )
        store.approve(memory_id)
        if not case.is_distractor:
            expected_ids[case.id] = memory_id

    top1 = 0
    reciprocal_rank = 0.0
    for case in cases:
        if case.is_distractor:
            continue
        retrieved = [record.id for record in store.search(case.query, limit=k)]
        expected = expected_ids[case.id]
        if retrieved and retrieved[0] == expected:
            top1 += 1
        if expected in retrieved:
            reciprocal_rank += 1.0 / (retrieved.index(expected) + 1)

    total = len(expected_ids)
    return MemoryRankingSummary(
        cases=total,
        k=k,
        top1_accuracy=top1 / total if total else 0.0,
        mrr=reciprocal_rank / total if total else 0.0,
    )
