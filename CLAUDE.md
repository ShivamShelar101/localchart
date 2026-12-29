# Working rules
- Use synthetic Synthea data only. Never add real patient records.
- Files in `eval/results/` and `eval/archive/` back the README numbers. Don't edit them by hand.
- Tune on patients 0-19 only. The 36 held-out patients (`--offset 20`) are for final numbers.
- A change to retrieval, prompt or scoring makes the README numbers stale: rerun the eval or say so.
- `uv run pytest` needs no model or FHIR server.
