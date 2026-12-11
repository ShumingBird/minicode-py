# Benchmarks

The repository includes three offline fixtures:

- `benchmarks/coding_tasks.json`: 20 fixed task contracts with prompts and
  verification commands.
- `benchmarks/memory_dataset.json`: 50 fixed Memory records and lexical queries.
  **Smoke fixture.** It is expected to score recall@5 = 1.0.
- `benchmarks/memory_dataset_hard.json`: the same 50 cases plus 150 generated
  distractors (200 records). **Ranking fixture.** This is where the retriever is
  actually measured.

The benchmark models and helpers live in `minicode_py.benchmarks`.

## The smoke fixture saturates, and that is a fixture defect

`memory_dataset.json` reports recall@1/3/5 = 1.0000 no matter how retrieval is
implemented. That number says nothing about the retriever. Two properties of the
fixture cause it:

1. **Identifier leakage.** Every query embeds a `MEMnnn` marker (for example
   `"MEM001 pytest asyncio"`) that also appears in that record's `tags`. A single
   unique token makes the case an exact-match lookup.
2. **No near neighbours.** 50 distinct titles, no record resembling another, and
   the query terms cover ~96% of the target body. There is nothing to rank
   *against*, so the correct answer is first by construction.

Removing only the leak does not fix it. With the `MEMnnn` marker stripped from
both queries and tags, recall@5 is **still 1.0000** (recall@1 drops to 0.98, but
recall@5 does not move). The absence of distractors, not the leak, is what makes
recall@k vacuous.

## Two changes were required, and neither alone is enough

1. **Add distractors**, so the ranker has to discriminate.
2. **Change the metric** to top-1 accuracy and MRR, because recall@k saturates.

Measured on the 50 targets (distractors are indexed but not scored):

```
                                     recall@1  recall@3  recall@5   top-1     MRR
original, MEM kept in query+tags       1.0000    1.0000    1.0000  1.0000  1.0000
original, MEM stripped                 0.9800    1.0000    1.0000  0.9800  0.9900
hard fixture (150 distractors)         0.8000    0.8000    1.0000  0.8000  0.8490
```

Note the last row: **recall@5 is still 1.0000** while top-1 falls to 0.80. That
gap is the whole point. A metric pinned at 1.0 cannot tell a good ranker from a
lucky one; top-1 and MRR can.

## Template sensitivity: the same idea, four different answers

Distractor construction is not neutral. Holding N=3 (200 records) and the seed
fixed, and varying only the template:

```
template                        recall@5    top-1      MRR
fillers=0, tags kept 0           1.0000    0.9400   0.9540
fillers=1, tags kept 0           1.0000    0.9400   0.9540
fillers=2, tags kept 0           1.0000    0.9400   0.9540
fillers=2, tags kept 1           1.0000    0.9600   0.9690
fillers=1, tags kept 1           1.0000    0.9200   0.9390
fillers=0, tags kept 1           1.0000    0.9000   0.9240
fillers=2, tags kept 2           1.0000    0.8200   0.8640
fillers=1, tags kept 2           1.0000    0.8000   0.8490   <- shipped
fillers=0, tags kept 2           1.0000    0.7600   0.8190
```

Two things to read from this table:

- **top-1 spans 0.76 → 0.96 (a 0.20 spread) purely from template choice.** No
  retriever changed between rows. Any single top-1 number is a property of the
  fixture as much as of the ranker, which is why the test asserts a band rather
  than a point value.
- **recall@5 is 1.0000 in all nine rows**, including the row where top-1 is
  0.76. The metric is structurally blind here.

The shipped template absorbs exactly **one** query term and pads with one
generic filler word. Absorbing the whole query makes every distractor outrank
its target and collapses top-1 to ~0.16, which measures the fixture again rather
than the ranker; absorbing two terms lands at ~0.58. One term is the setting
where ranking is genuinely contested.

## Generating the hard fixture

```powershell
uv run python scripts/make_memory_distractors.py            # write the fixture
uv run python scripts/make_memory_distractors.py --check    # fail if stale
```

The generator is deterministic: fixed seed, sorted iteration, stable JSON
rendering. Re-running it produces a byte-identical file, so the committed
fixture is reproducible rather than a frozen artifact nobody can regenerate.
Distractors record their origin in `source_case`, which is how the evaluator
knows to index them without scoring them.

## Coding Agent results

Store one `BenchmarkResult` per task with one to three boolean attempts, cost, and
retry count. `summarize_results` calculates pass@1, pass@3, total cost, and total
retries. `meets_acceptance_targets` checks the frozen target of 20 tasks,
pass@1 >= 75%, and pass@3 >= 90%.

Do not fill result files with MockProvider output and call it a model score. A
credible score records provider/model, date, workspace fixture, prompt fingerprint,
usage, and the exact verification command output.
