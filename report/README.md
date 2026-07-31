# Agent96 evaluation and report

This folder contains the material we used to test Agent96 and prepare the
report. None of it is required when the agent is submitted.

The main folders are:

- `scripts/` for the evaluation and report scripts;
- `data/` for the small set of saved configurations and results;
- `outputs/` for the generated HTML and PDF report;
- `docs/` for the presentation and explanation notes.

## Running the evaluation

Run these commands from the repository root. A one-seed grid run is enough for
a quick check:

```bash
uv run python report/scripts/eval_hyperparams.py --mode grid --seeds 1
```

Use `--seeds 3` for a less noisy comparison. Results are written to
`report/data/eval_results.csv`.

To update the summary and plots:

```bash
uv run python report/scripts/analyze_hyperparams.py
```

There is also a short smoke test:

```bash
uv run python report/scripts/smoke_test.py
```

To rebuild the report files:

```bash
uv run python report/scripts/generate_report.py
```
