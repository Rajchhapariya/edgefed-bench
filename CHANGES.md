# Changes Since the Audit

## December 2026: simulation-study fixes

Work on branch `fix/simulation-study-audit`, based on commit 8bc3565, after a second audit of the whole project. The project is now described as a simulation study, not an edge benchmark: no code runs on or measures a device.

| File | Change |
| :--- | :--- |
| results/results.duckdb | The 320 runs at 10 PyTorch threads (grid and wrong-f, seeds 0 to 4) no longer reproduced exactly on this machine, even with the code that made them. They and one incomplete run (36 of 50 round rows) were rerun at 2 threads and replaced. Every stored run now uses 2 threads, and stored 2-thread runs reproduce bit for bit. 1,748 new runs were added: grid and wrong-f seeds 10 to 19, CIFAR-10 seeds 3 to 9, and the four new experiments below. 3,372 runs in total. |
| experiments/config.yaml | The analysis plan is written at the top of the file (Holm over the 21 robust-aggregator settings as one family, the +-0.5 margin, 2 threads), fixed before the new runs. Grid and wrong-f seeds go to 0 to 19, CIFAR-10 to 0 to 9. New experiments: `clean_assumed_f` (Multi-Krum and trimmed mean told f = 2, 4 or 6 with no attackers; with f = 0 both are the plain mean), `attack_calibration` and `calibrated_attacks` (ALIE and IPM at strengths chosen by a rule fixed before the runs), and `weighted_fedavg` (FedAvg weighted by sample count). |
| engine/adversary.py | ALIE takes a strength factor `alie_z_scale` (default 1, the published attack). |
| experiments/run_grid.py | A run is written in one transaction, so a crash cannot leave a partial run; on start, runs with missing rounds are deleted and run again. New options `fedavg_weighting`, `ipm_epsilon` and `alie_z_scale`; at their defaults every stored config hash is unchanged. `--hashes FILE` runs only the listed runs. `--shard k/K` now assigns runs by config hash, so a restarted process resumes exactly its own runs. |
| experiments/merge_results.py | Each source is merged in one transaction and refused if it has incomplete runs. `--replace` replaces runs already in the target. |
| engine/storage.py | Shard and test files are written to a temporary name and then renamed, and the shared test file is written only once. Before this, a process building a new seed could rewrite `test.parquet` while another process read it. |
| experiments/stats.py | The exact permutation test builds all 2^n signed sums by doubling, so 20 seeds take well under a second. Results are identical to the old loop. |
| experiments/extended_analysis.py, experiments/make_report_assets.py | The main test uses one Holm family over the 21 robust-aggregator settings; seeds 10 to 19 are also reported alone. New tables for the four new experiments. CIFAR-10 rows get p-values. Payload units are KiB and MiB, since the values are divided by 1,024. |
| report/edgefed_bench_v2.typ, README.md | Rewritten as a simulation study with the new results: INT8 lowers coordinate median in 7 of 7 settings and trimmed mean in 3 of 7 after correction, all but one within 0.5 points, and Multi-Krum in none. |
| AUDIT_REPORT.md | Moved to `docs/AUDIT_2026-11-19.md`; it describes commit e516f09. |
| CHANGES.md, results/ENVIRONMENT.md, docs/REPORT_NOTES.md | Local file paths removed. |
| tests/ | `tests/test_fixes_2026_12.py` is new (atomic writes, default options keep hashes, stable shards); run counts in two tests updated. |
| report/edgefed_bench_v2.typ | Related work cites Pandu et al. (2026), the closest study found, with a comparison to our results, and Gorbunov et al. (2023), Rammal et al. (2023), Allouah et al. (2023) and Li et al. (2022). The introduction gives the upload cut as the generated percentage instead of "about a quarter". |
| Docstrings and command-line help | "edge" is removed where it described the simulated clients. The project name EdgeFed-Bench and the repository address stay the same. |
| report/edgefed_bench_v2.pdf, results/test_run.txt | No longer kept in the repository. Run the tests with `python -m unittest discover tests`. |
| report/edgefed_bench_v2.typ | Taken out of the repository while the text is reviewed. The tables, metrics and figures it uses (`report/tables.typ`, `report/metrics.typ`, `report/figures/`) stay. |
| experiments/stats.py, experiments/extended_analysis.py, experiments/make_report_assets.py | Every report number is formatted by one function that rounds halves up after rounding to 9 decimals, so a mean of exactly 37.335 prints as 37.34 in every table. Before, SQL and NumPy means of the same runs could round to different last digits (37.34 in Tables 1 and 2, 37.33 in Table 5). Values that sit exactly on a tie, such as p = 0.0625, now print as 0.063. |
| experiments/extended_analysis.py, README.md | Multi-Krum rejection rates in the ALIE/IPM tables are given separately for Float32 and INT8. Before, one column averaged both precisions. |
| engine/adversary.py | Docstrings now say that the ALIE z follows Algorithm 3 of arXiv:1902.06156v1 (the NeurIPS version uses (N - f - s) / (N - f), which gives a smaller z), and that ALIE and IPM use the updates of all N clients as the server receives them (after wire encoding in quantized runs). No change to behaviour. |
| experiments/config.yaml | The analysis-plan comment lists the runs made after it was written and says it was committed together with their results. |
| engine/aggregator.py | Trimmed mean trims exactly f values per side when given f. Before, it computed ceil((f / N) * N), which is f + 1 for some client counts (for example f = 7, N = 25). For N = 20, used in every stored run, k was already f, so no result changes. |
| experiments/stats.py | The permutation test's tolerance for float rounding now scales with the size of the differences, so differences below 1e-9 are no longer all treated as ties. No stored result changes. |
| experiments/make_report_assets.py | report/summary_metrics.json is rounded by the same function as the tables. Two new report numbers: runs whose test loss became non-finite (51, all FedAvg) and how many of them used a robust aggregator (0). |
| engine/quantization.py, engine/compression.py | A comment explains that non-finite updates are not rejected, so that the stored FedAvg runs that diverged still reproduce exactly. |
| experiments/run_grid.py | Gaussian attacks refuse 100 or more rounds, where the noise seed would repeat across seeds. No stored Gaussian run is longer than 50 rounds. |
| engine/adversary.py, README.md | The ALIE text names the arXiv version 1 formula. |
| tests/test_review_fixes.py | New tests for the changes above. |
| README.md, experiments/extended_analysis.py, experiments/make_report_assets.py, experiments/config.yaml | "Published strengths" for ALIE and IPM is now "base strengths". Baruch et al.'s own experiments use z = 1.5, not the z of their Algorithm 3, so the old name overstated the match. Labels only; no number changes. |
| ROADMAP.md, docs/ | Removed. The roadmap and the November audit described an older state of the study (10 seeds, 3 CIFAR-10 seeds), the report notes describe a report that is not in the repository, and docs/RELATED_WORK.md repeated the reference list with one author name wrong. |
| README.md | The reference list is replaced by the checked list used in the report: 24 works, with author names corrected (McMahan, Yin, Alistarh) and venue details added. |
| tests/test_audit_fixes.py | The docstring no longer points to the removed audit file. |
| experiments/make_report_assets.py, report/metrics.typ | The main-grid run count prints with a thousands separator (1,120), like the other run counts. |

The work below was done on branch `fix/audit-bugs`, based on commit e516f09. The first two rounds were committed as 0f4a9f4, the third as 556f60e and the fourth as c2914fb. The branch was merged into `main` through pull request #1 (merge commit 9cea81f). Later fixes went straight to `main`.

## After the merge

| File | Change |
| :--- | :--- |
| README.md, report/edgefed_bench_v2.typ | Fashion-MNIST and CIFAR-10 cited, with a note on where each dataset comes from and its terms. The uplink sentence now matches its source (Konečný et al., 2016). |
| experiments/extended_analysis.py | The label-skew query is ordered, so regenerated metrics are identical from run to run. Per-seed sign counts for the ALIE and IPM study are now computed. |
| report/edgefed_bench_v2.typ | Section 4.1 said coordinate median was lower with INT8 "on every seed" under ALIE and IPM. It is lower in 29 of 30 seed pairs and equal in 1; the sentence now uses the computed counts. |
| ROADMAP.md, AUDIT_REPORT.md | Report section references corrected; CI status updated. |
| .github/workflows/tests.yml | Actions moved to their Node 24 versions (checkout v7, setup-python v7, cache v6). |
| results/test_run.txt | Fresh test output: 57 tests, OK. |

CI passes on GitHub for every commit on `main`.

## Fourth round: remaining roadmap items

| File | Change |
| :--- | :--- |
| engine/storage.py | CIFAR-10 loading. Images are stored as uint8 in the Parquet shards and scaled to [0, 1] on read. Shards live under `data/cifar10/`. |
| engine/client.py | `EdgeCIFARCNN` (30,138 parameters) with fixed per-channel input normalization. |
| experiments/run_grid.py | `dataset` column and config key; `cifar10` and `tuned` experiments. The dataset enters the config hash only when it is not Fashion-MNIST, so stored hashes are unchanged. |
| experiments/config.yaml | CIFAR-10 (72 runs) and a rerun at the best validation setting (120 runs). 1,624 runs in total. |
| experiments/extended_analysis.py, make_report_assets.py, partition_stats.py | CIFAR-10 and rerun tables; gain over the last 50 rounds in the long-run table; generated key findings for both new studies; label skew per dataset. |
| report/edgefed_bench_v2.typ | New Sections 4.5 (CIFAR-10) and 4.8 (rerun), convergence sentence in 4.6; abstract, setup, limitations and conclusion updated. 13 pages. |
| README.md, ROADMAP.md, AUDIT_REPORT.md, results/ENVIRONMENT.md, docs/REPORT_NOTES.md | Updated to match. |
| tests/test_extensions.py | 3 new tests: CIFAR model shape, uint8 round trip, run counts and hashes. |

How we checked it:

- All 1,624 configurations have distinct hashes; the 1,432 stored runs keep theirs.
- The merged database holds 1,624 runs.
- Both CI steps (unit tests and the config dry run) pass locally and on GitHub Actions.

## Third round: roadmap items

| File | Change |
| :--- | :--- |
| engine/compression.py | New. Wire formats Float32, INT8, INT4 and 1-bit sign, with exact byte counts. |
| engine/client.py | Small CNN (`EdgeCNN`) and `build_model`; local training encodes updates in the chosen wire format. |
| engine/adversary.py | ALIE and IPM attacks; attacker updates are encoded in the run's wire format. |
| engine/storage.py | Shard directory names include alpha, client count and validation size when they differ from the defaults. Optional validation split. Seed 42 moved to `data/clients_seed_42`. |
| experiments/run_grid.py | Rewritten. Extended experiments, per-round distance logging (`round_mechanism` table), `torch_threads` and hyperparameter columns, `--shard` and `--skip_db` for parallel runs. Old config hashes are unchanged. |
| experiments/config.yaml | 10 seeds for the grid and wrong-f; six extended experiments. 1,432 runs in total. |
| experiments/merge_results.py, partition_stats.py, stats.py, extended_analysis.py | New. Merging shard databases, measured label skew, paired statistics, extended tables and figures. |
| experiments/make_report_assets.py | Seed counts from the data, Table 6 split by precision, extended sections and key findings generated from the database. |
| report/edgefed_bench_v2.typ | Rewritten as a standard paper (abstract, numbered sections, captioned tables and figures, author-year references), 12 pages. Adds statistics, mechanism, six extended studies and related work. Every number still comes from `metrics.typ` or `tables.typ`. |
| README.md, results/ENVIRONMENT.md, ROADMAP.md, AUDIT_REPORT.md, docs/ | Updated to match. `docs/RELATED_WORK.md` is new. |
| tests/test_extensions.py | New, 15 tests. Other test files updated for the new layout. |
| .github/workflows/tests.yml | New CI workflow. Not yet run on GitHub. |

How we checked it:

- Two stored runs (Multi-Krum 20% sign-flip INT8 seed 0, and trimmed mean Gaussian 30% Float32) reproduce their stored accuracy exactly through the new code.
- All 1,432 configurations have distinct hashes; the 320 stored runs keep theirs.
- The merged database holds 1,432 runs and the expected 76,160 per-round rows.
- The full test suite passes after the merge (54 tests).

## Earlier rounds

The working tree holds two sets of changes:

- **Bug fixes** that you asked for after the audit. These change code logic.
- **Prose rewrite**, which is wording only.

The bug-fix diff was also saved on its own as a patch in a temporary folder outside the repository; that copy is no longer kept.

## How we checked them

- **Results unchanged.** Hashes, metrics, tables and the README numbers all match the stored results.
  - All 320 config hashes still match `results/results.duckdb`.
  - `report/metrics.typ` and `report/summary_metrics.json` regenerate byte for byte.
  - Every number in the README results block is unchanged.
  - One grid run (Multi-Krum, 20% sign-flip, INT8, seed 0) reproduces its stored accuracy exactly. `simulate.py` at seed 42 gives the same accuracies as before.
- **Rewrite is wording only.**
  - The code's syntax tree with docstrings removed is identical before and after the rewrite in every Python file.
  - The one exception is `experiments/make_report_assets.py`, which differs only in string literals.
- **Tests.** The suite passed before the rewrite (36 tests, OK) and after it (36 tests, OK).
- **Report.** `report/edgefed_bench_v2.pdf` is still 4 pages.

## Second round: fixes, cleanup and partial grid rerun

| File | Change |
| :--- | :--- |
| engine/adversary.py | New `wire_int8` option. In INT8 runs, attacker updates are quantized and reconstructed so they are valid INT8 payloads. |
| experiments/run_grid.py, simulate.py | Pass `wire_int8` for INT8 runs. `run_grid.py` gains `--threads`. |
| engine/storage.py | Raises an error if a Dirichlet split leaves a client with no samples. |
| requirements.txt | Pinned to the exact versions used for the stored results. |
| tests/test_grid_runner.py, test_simulation.py, test_storage.py, test_quantization_client.py | Test setup now always calls the storage pipeline, which skips work when shards exist. Before, 5 tests failed on a fresh clone. |
| tests/test_audit_fixes.py | Two more tests: attackers send valid INT8, and an empty client raises. |
| results/results.duckdb | The 160 INT8 attacked runs (120 grid, 40 wrong-f) were replaced with reruns under the INT8 fix. The file is compacted. The other 160 runs are unchanged. |
| README.md, report/*, results/figures/* | Regenerated from the updated database. The report says attacker updates are INT8 in INT8 runs, and the commands use `--threads 10`. |
| results/ENVIRONMENT.md | Wall-clock times recomputed, with a note on the rerun and the thread count. |
| results/test_run.txt | Fresh test output: 38 tests, OK. |
| AUDIT_REPORT.md | New section 7 gives the status of each finding after the fixes. |
| verify_storage.py | Removed. Its checks are covered by tests/test_storage.py. |
| data/telemetry_time.duckdb | Removed. It is an untracked orphan; a copy is in the scratchpad `removed` folder. |

A copy of the database from before the rerun was kept in a temporary folder outside the repository; that copy is no longer kept.

## Bug fixes (code logic)

| File | Change |
| :--- | :--- |
| simulate.py | `--seed` now selects the matching shard directory. Mitigation rate is reported only for Multi-Krum and shows n/a for aggregators that do not select clients. |
| engine/storage.py | Shards record their alpha, seed and client count in `_partition_meta.json`. A mismatch triggers a rebuild, and stale shards are removed first. |
| engine/client.py | `EdgeClient` takes a `momentum` argument (default 0.9) instead of a hard-coded value. |
| experiments/run_grid.py | lr, batch size and momentum enter the config hash when they differ from the stored grid's values. Client count and alpha come from the config. Momentum is passed to clients. |
| experiments/make_report_assets.py | The "smaller than one standard deviation" sentence is computed from the data. The wrong-f notes describe the setting instead of an outcome. The Table 6 caption states that INT8 and Float32 are pooled. |
| results/ENVIRONMENT.md | Adds torchvision 0.29.1, the thread-count dependence of determinism and the measured grid and wrong-f wall-clock times. Removes the untested cross-platform claim. |
| tests/test_simulation.py | The median test now expects no mitigation rate, where it used to expect the old always-100% value. |
| tests/test_audit_fixes.py | New. Five regression tests for the hash, rebuild and momentum fixes. |
| AUDIT_REPORT.md | New. Audit findings for commit e516f09. |

## Prose rewrite (wording only)

| File | Change |
| :--- | :--- |
| README.md | Rewrote the intro, research question, architecture, methods, limitations and reproduction text in plain language. Limitations now state 5 seeds, no significance tests and that `simulate.py` defaults to 5 rounds. Removed an unsupported comparison with other simulators. The results block was regenerated from the script. |
| docs/REPORT_NOTES.md | Rewrote the three reasons for not importing the shared template in short sentences. |
| report/edgefed_bench_v2.typ | Rewrote sections 1 to 5 in first person plural. Each results section now opens with its number, and every number comes from `metrics.typ` or `tables.typ`. Adds that Gaussian attacks bypass INT8 and that FedAvg is unweighted. Removed "severe", "stochastic" and the stale test count. |
| report/edgefed_bench_v2.pdf | Recompiled from the edited `.typ`. Still 4 pages. |
| report/tables.typ | Regenerated. The header comment and wrong-f column title changed; values are the same. |
| experiments/make_report_assets.py | Plainer wording for the README key findings, section headings and captions, plus docstrings. Only string literals changed. |
| AUDIT_REPORT.md | Tightened the header and the summary verdict. Findings are unchanged. |
| engine/__init__.py | Plainer module docstring. |
| engine/adversary.py | Docstrings say what each attack does, without "realistic" or "variance explosion". |
| engine/aggregator.py | Module docstring now lists trimmed mean and says FedAvg is unweighted unless weights are given. Removed comments that restated code. |
| engine/client.py | Docstrings shortened. Comments now explain why the optimizer and loader are rebuilt each round. Removed comments that restated code. |
| engine/quantization.py | Removed "mathematically verified". Shortened the payload docstrings and the unused-`scale` comment. |
| engine/storage.py | Docstrings shortened, and "severe" removed from the alpha description. Removed comments that restated code. |
| experiments/run_grid.py | Plainer module and function docstrings. Removed comments that restated code. |
| simulate.py | Module docstring now lists the four regimes it actually runs and says the published results come from `run_grid.py`. Removed comments that restated code. |
| verify_storage.py | Plainer docstring. Removed one comment that restated code. |
| tests/test_grid_runner.py | Removed one comment that restated code. |
| tests/test_quantization_client.py | Plainer docstring. Removed two comments that restated code. |
| tests/test_simulation.py | Removed three comments that restated code. |
| tests/test_storage.py | Plainer docstring for the non-IID test. |

## Not changed

- Section 4 of the README keeps its heading, because `update_readme_results` falls back to it as a marker.
- The `+-` notation in generated tables is unchanged, because it is produced by the table code.
- The software design specification `01_EdgeFed_Bench_v2_Build_Spec.md` was not available: Not found in available documents.
