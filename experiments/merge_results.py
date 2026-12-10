"""Merges shard databases written by `run_grid.py --shard k/K` into the main results file.

By default, runs already in the target are left alone, so merging twice is safe.
With --replace, runs in the sources replace the target's rows for the same config hash
(used when runs are rerun, for example at another thread count). Each source is merged
in one transaction.

    python experiments/merge_results.py results/results.duckdb shard_0.duckdb shard_1.duckdb ...
    python experiments/merge_results.py --replace results/results.duckdb rerun_0.duckdb ...
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.run_grid import RUN_COLUMNS, incomplete_hashes, init_database

TABLES = ("round_mechanism", "round_metrics", "runs")


def merge(target: Path, sources: list, replace: bool = False) -> int:
    con = init_database(target)
    added = 0
    for i, src in enumerate(sources):
        # init_database also upgrades older shard files to the current columns.
        src_con = init_database(Path(src))
        broken = incomplete_hashes(src_con)
        src_con.close()
        if broken:
            raise ValueError(f"{src} has {len(broken)} incomplete runs, for example {broken[:3]}; not merged.")
        alias = f"s{i}"
        con.execute(f"ATTACH '{Path(src).as_posix()}' AS {alias} (READ_ONLY)")
        if replace:
            new = f"(SELECT config_hash FROM {alias}.runs)"
        else:
            new = f"(SELECT config_hash FROM {alias}.runs WHERE config_hash NOT IN (SELECT config_hash FROM runs))"
        cols = ", ".join(RUN_COLUMNS)
        n = con.execute(f"SELECT count(*) FROM {new}").fetchone()[0]
        con.execute("BEGIN")
        try:
            if replace:
                for table in TABLES:
                    con.execute(f"DELETE FROM {table} WHERE config_hash IN {new}")
            con.execute(f"INSERT INTO round_metrics SELECT * FROM {alias}.round_metrics WHERE config_hash IN {new}")
            con.execute(f"INSERT INTO round_mechanism SELECT * FROM {alias}.round_mechanism WHERE config_hash IN {new}")
            con.execute(f"INSERT INTO runs ({cols}) SELECT {cols} FROM {alias}.runs WHERE config_hash IN {new}")
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        con.execute(f"DETACH {alias}")
        print(f"{src}: {'replaced' if replace else 'added'} {n} runs")
        added += n
    con.execute("CHECKPOINT")
    con.close()
    return added


if __name__ == "__main__":
    args = sys.argv[1:]
    replace = "--replace" in args
    args = [a for a in args if a != "--replace"]
    if len(args) < 2:
        print(__doc__)
        sys.exit(1)
    print(f"Merged {merge(Path(args[0]), args[1:], replace=replace)} runs in total.")
