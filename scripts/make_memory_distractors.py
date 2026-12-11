"""Generate ``benchmarks/memory_dataset_hard.json`` with mechanical distractors.

Why this script exists
----------------------
The original ``memory_dataset.json`` scores recall@5 = 1.0 no matter how the
retrieval is implemented, because every record is a unique island: 50 distinct
titles, no near neighbours, and query terms covering ~96% of the target body.
A metric that is always 1.0 measures the fixture, not the retriever.

This generator keeps the 50 hand-written cases untouched and appends ``N``
distractors per case. Each distractor is built mechanically so the result is
reproducible and reviewable:

* same ``kind`` (``experience``) as the targets,
* tag profile copied from the target plus one filler tag,
* title length comparable to the target titles,
* body absorbs exactly one query term and is padded with generic filler, so it
  competes with the target without simply copying the answer.

Design note: absorbing two or more query terms makes the distractor win almost
every time (top-1 drops to 0.16), because the distractor is a short document.
One term is the setting where the ranking is genuinely contested.

The MEMnnn marker is stripped from both queries and tags. Leaving it in turns
the benchmark into an exact-match lookup: the marker is unique per record, so
any distractor derived from the same record either shares it (and ties with the
target) or does not (and can never compete). Either way the score stays 1.0.

Usage
-----
    uv run python scripts/make_memory_distractors.py            # writes the fixture
    uv run python scripts/make_memory_distractors.py --check    # verify it is current

The generator is deterministic: the same input file and seed always produce a
byte-identical output file.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "benchmarks" / "memory_dataset.json"
DESTINATION = REPO_ROOT / "benchmarks" / "memory_dataset_hard.json"

DEFAULT_SEED = 20240101
DEFAULT_COPIES = 3
_FILLER_COUNT = 1

_MEM_MARKER = re.compile(r"MEM\d+")

# Generic English verbs. They keep distractor bodies at a realistic length
# without introducing domain terms that would leak into other queries.
_FILLER_WORDS = (
    "check",
    "verify",
    "document",
    "review",
    "adjust",
    "prepare",
    "confirm",
    "inspect",
    "record",
    "report",
    "measure",
    "collect",
    "note",
    "track",
)

# Extra tags attached to distractors so their tag profile mirrors a real record
# instead of exposing "SIM" style identifiers.
_DISTRACTOR_TAGS = (
    "checklist",
    "followup",
    "notes",
    "routine",
    "backlog",
)


def _is_memory_marker(token: str) -> bool:
    return _MEM_MARKER.fullmatch(token.upper()) is not None


def strip_markers(text: str) -> str:
    """Remove ``MEMnnn`` markers while keeping the remaining wording intact."""
    words = [word for word in text.split() if not _is_memory_marker(word)]
    return " ".join(words).strip()


def strip_marker_tags(tags: list[str]) -> list[str]:
    return [tag for tag in tags if not _is_memory_marker(tag)]


def build_distractor(
    case: dict[str, object],
    index: int,
    rng: random.Random,
) -> dict[str, object]:
    """Build one distractor for ``case``.

    The distractor absorbs the *first* query term only. Absorbing the whole
    query would make every distractor outrank its target and collapse top-1 to
    ~0.16, which measures the fixture again rather than the ranker.

    The query is taken *after* marker stripping: absorbing ``MEM001`` would
    consume a token the scored query no longer contains, leaving the distractor
    trivially easy to beat.
    """
    query = strip_markers(str(case["query"]))
    query_terms = query.split()
    absorbed = query_terms[:1]
    # One absorbed term plus one filler keeps the body at a realistic length.
    # With zero fillers the distractor is too short to compete (top-1 rises to
    # 0.90 by three fillers, so the band is narrow and worth pinning).
    words = [*absorbed, *[rng.choice(_FILLER_WORDS) for _ in range(_FILLER_COUNT)]]
    rng.shuffle(words)

    tags = [*strip_marker_tags(list(case["tags"]))[:2], rng.choice(_DISTRACTOR_TAGS)]
    title = f"{rng.choice(_FILLER_WORDS).title()} {rng.choice(_FILLER_WORDS)}"
    content = " ".join(words).capitalize() + "."

    return {
        "id": f"hard-{int(str(case['id']).split('-')[-1]):03d}-{index + 1}",
        "title": title,
        "content": content,
        "tags": tags,
        "query": query,
        "source_case": case["id"],
    }


def build_hard_dataset(
    raw_cases: list[dict[str, object]],
    *,
    copies: int = DEFAULT_COPIES,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, object]]:
    """Return the 50 rewritten cases plus ``copies`` distractors per case."""
    # Deterministic fixture generation, not a security boundary: a seeded PRNG is
    # exactly what makes the committed JSON reproducible.
    rng = random.Random(seed)  # noqa: S311
    generated: list[dict[str, object]] = []

    for case in raw_cases:
        generated.append(
            {
                "id": case["id"],
                "title": case["title"],
                "content": case["content"],
                "tags": strip_marker_tags(list(case["tags"])),
                "query": strip_markers(str(case["query"])),
            }
        )

    for copy_index in range(copies):
        for case in raw_cases:
            generated.append(build_distractor(case, copy_index, rng))

    return generated


def render(dataset: list[dict[str, object]]) -> str:
    """Render deterministically so repeated runs produce byte-identical files."""
    return json.dumps(dataset, indent=2, ensure_ascii=False, sort_keys=False) + "\n"


def generate(*, copies: int = DEFAULT_COPIES, seed: int = DEFAULT_SEED) -> str:
    raw = json.loads(SOURCE.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Source fixture must be a JSON array: {SOURCE}")
    return render(build_hard_dataset(raw, copies=copies, seed=seed))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the fixture is current")
    parser.add_argument("--copies", type=int, default=DEFAULT_COPIES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args(argv)

    destination: Path = args.output
    payload = generate(copies=args.copies, seed=args.seed)

    if args.check:
        if not destination.is_file():
            print(f"missing fixture: {destination}", file=sys.stderr)
            return 1
        if destination.read_text(encoding="utf-8") != payload:
            print(f"fixture is stale: {destination}", file=sys.stderr)
            return 1
        print(f"fixture is current: {destination}")
        return 0

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(payload, encoding="utf-8")
    records = json.loads(payload)
    print(f"wrote {len(records)} records to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
