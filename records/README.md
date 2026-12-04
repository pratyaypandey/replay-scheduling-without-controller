# Records

Result rows extracted from the research project's results table for the experiments this paper uses. The rows
cover the MLP response curves, the span comparison, the MLP batches and the main batch at scale. They also
include every row that a script under `theory/` reads by id. The theory data comparisons read these files
(`theory/checks/t1_data.py`, `spread_check.py`, `t4_data.py`, `theory/pillars/D/checks/d5_data.py`,
`theory/pillars/F/checks/f_lib.py`).

- `results.tsv` has one row per reported value: experiment, arm, benchmark, memory, metric, value, paired
  difference and 95% interval, number of seeds, and seed class. `archive_tag` and `source_path` locate the
  source in the research repository.
- `per_seed.tsv.gz` has the per-seed values behind the rows of `results.tsv` that have them, keyed by
  `row_id`.
