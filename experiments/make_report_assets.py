"""Builds the figures, tables and report numbers from results/results.duckdb.

Outputs: figures (PNG and PDF), Markdown tables in the README results block,
report/tables.typ, report/metrics.typ and report/summary_metrics.json. Every number
comes from a SQL query on the database; none is typed by hand. No pandas. The
extended study's tables come from experiments/extended_analysis.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from experiments import extended_analysis
from experiments.stats import fmt_fixed


# Serif text to match the report body. Titles go in the report captions, not the figures.
PAPER_RC = {"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix"}


def grid_seeds(con: duckdb.DuckDBPyConnection) -> Tuple[int, int, int]:
    """(number of seeds, lowest seed, highest seed) in the main grid."""
    n, lo, hi = con.execute(
        "SELECT count(DISTINCT seed), min(seed), max(seed) FROM runs WHERE experiment_type='grid'"
    ).fetchone()
    return int(n), int(lo), int(hi)


def ensure_dirs(*dirs: Path):
    """Creates output directories if not present."""
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def generate_figure_1_convergence(con: duckdb.DuckDBPyConnection, target_dirs: List[Path]):
    """Figure 1: Accuracy vs Round for 4 aggregators at 20% sign-flip, INT8 (mean +- 1 std band)."""
    query = """
        SELECT
            r.aggregator,
            m.round_num,
            AVG(m.test_accuracy) AS mean_acc,
            COALESCE(STDDEV(m.test_accuracy), 0.0) AS std_acc
        FROM round_metrics m
        JOIN runs r ON m.config_hash = r.config_hash
        WHERE r.attack = 'sign-flip'
          AND r.attacker_share = 0.20
          AND r.wire_precision = 'INT8'
          AND r.experiment_type = 'grid'
        GROUP BY r.aggregator, m.round_num
        ORDER BY r.aggregator, m.round_num;
    """
    rows = con.execute(query).fetchall()
    if not rows:
        print("[!] Warning: Figure 1 query returned no rows. Skipping figure generation.")
        return

    agg_data = defaultdict(lambda: {"rounds": [], "means": [], "stds": []})
    for agg, r_num, mean_acc, std_acc in rows:
        agg_data[agg]["rounds"].append(r_num)
        agg_data[agg]["means"].append(mean_acc)
        agg_data[agg]["stds"].append(std_acc if std_acc is not None else 0.0)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update(PAPER_RC)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)

    color_map = {
        "FedAvg": "#dc2626",            # Red
        "Multi-Krum": "#2563eb",        # Blue
        "Coordinate median": "#16a34a", # Green
        "Trimmed mean": "#9333ea",      # Purple
    }

    style_map = {
        "FedAvg": "--",
        "Multi-Krum": "-",
        "Coordinate median": "-.",
        "Trimmed mean": ":",
    }

    for agg in ["FedAvg", "Multi-Krum", "Coordinate median", "Trimmed mean"]:
        if agg not in agg_data:
            continue
        rounds = np.array(agg_data[agg]["rounds"])
        means = np.array(agg_data[agg]["means"])
        stds = np.array(agg_data[agg]["stds"])

        color = color_map.get(agg, "#333333")
        linestyle = style_map.get(agg, "-")

        ax.plot(rounds, means, label=agg, color=color, linestyle=linestyle, linewidth=2.0)
        ax.fill_between(rounds, means - stds, means + stds, color=color, alpha=0.15)

    ax.set_xlabel("Communication Round", fontsize=10, labelpad=8)
    ax.set_ylabel("Global Test Accuracy (%)", fontsize=10, labelpad=8)
    ax.set_xlim(1, 50)
    ax.set_ylim(0, 90)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right", fontsize=9)

    plt.tight_layout()
    for d in target_dirs:
        d.mkdir(parents=True, exist_ok=True)
        plt.savefig(d / "fig1_convergence_20pct_signflip.png")
        plt.savefig(d / "fig1_convergence_20pct_signflip.pdf")
    plt.close()
    print("[+] Saved Figure 1 (PNG and PDF).")


def generate_figure_2_attacker_share(con: duckdb.DuckDBPyConnection, target_dirs: List[Path]):
    """Figure 2: Final Accuracy vs Attacker Share (10%, 20%, 30%) with error bars (INT8, sign-flip)."""
    query = """
        SELECT
            aggregator,
            CAST(ROUND(attacker_share * 100) AS INTEGER) AS share_pct,
            AVG(final_accuracy) AS mean_acc,
            COALESCE(STDDEV(final_accuracy), 0.0) AS std_acc
        FROM runs
        WHERE attack = 'sign-flip'
          AND wire_precision = 'INT8'
          AND experiment_type = 'grid'
        GROUP BY aggregator, share_pct
        ORDER BY aggregator, share_pct;
    """
    rows = con.execute(query).fetchall()
    if not rows:
        print("[!] Warning: Figure 2 query returned no rows. Skipping figure generation.")
        return

    agg_data = defaultdict(lambda: {"shares": [], "means": [], "stds": []})
    for agg, share, mean_acc, std_acc in rows:
        agg_data[agg]["shares"].append(share)
        agg_data[agg]["means"].append(mean_acc)
        agg_data[agg]["stds"].append(std_acc if std_acc is not None else 0.0)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update(PAPER_RC)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)

    color_map = {
        "FedAvg": "#dc2626",
        "Multi-Krum": "#2563eb",
        "Coordinate median": "#16a34a",
        "Trimmed mean": "#9333ea",
    }
    marker_map = {
        "FedAvg": "x",
        "Multi-Krum": "o",
        "Coordinate median": "s",
        "Trimmed mean": "^",
    }

    shares = [10, 20, 30]

    for agg in ["FedAvg", "Multi-Krum", "Coordinate median", "Trimmed mean"]:
        if agg not in agg_data:
            continue
        x = np.array(agg_data[agg]["shares"])
        y = np.array(agg_data[agg]["means"])
        yerr = np.array(agg_data[agg]["stds"])

        color = color_map.get(agg, "#333333")
        marker = marker_map.get(agg, "o")

        ax.errorbar(
            x, y, yerr=yerr, label=agg, color=color, marker=marker,
            capsize=4, capthick=1.2, linewidth=1.8, markersize=6
        )

    ax.set_xlabel("Byzantine Attacker Share (%)", fontsize=10, labelpad=8)
    ax.set_ylabel("Final Test Accuracy (%)", fontsize=10, labelpad=8)
    ax.set_xticks(shares)
    ax.set_xticklabels(["10% (f=2)", "20% (f=4)", "30% (f=6)"])
    ax.set_ylim(0, 90)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="center left", fontsize=9)

    plt.tight_layout()
    for d in target_dirs:
        d.mkdir(parents=True, exist_ok=True)
        plt.savefig(d / "fig2_accuracy_vs_attacker_share.png")
        plt.savefig(d / "fig2_accuracy_vs_attacker_share.pdf")
    plt.close()
    print("[+] Saved Figure 2 (PNG and PDF).")


def build_table_1_robustness(con: duckdb.DuckDBPyConnection) -> Tuple[str, str]:
    """Table 1: Final Accuracy (mean +- std over seeds) per aggregator x attack x share (INT8 only)."""
    clean_rows = con.execute("""
        SELECT
            aggregator,
            AVG(final_accuracy) AS mean_acc,
            COALESCE(STDDEV(final_accuracy), 0.0) AS std_acc
        FROM runs
        WHERE attack = 'none' AND wire_precision = 'INT8' AND experiment_type = 'grid'
        GROUP BY aggregator
        ORDER BY aggregator;
    """).fetchall()

    clean_map = {r[0]: f"{fmt_fixed(r[1], 2)} +- {fmt_fixed(r[2], 2)}%" for r in clean_rows}

    att_rows = con.execute("""
        SELECT
            attack,
            CAST(ROUND(attacker_share * 100) AS INTEGER) AS share_pct,
            aggregator,
            AVG(final_accuracy) AS mean_acc,
            COALESCE(STDDEV(final_accuracy), 0.0) AS std_acc
        FROM runs
        WHERE attack != 'none' AND wire_precision = 'INT8' AND experiment_type = 'grid'
        GROUP BY attack, share_pct, aggregator
        ORDER BY attack, share_pct, aggregator;
    """).fetchall()

    md_lines = [
        "| Attack | Share | FedAvg | Multi-Krum | Coordinate Median | Trimmed Mean |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    typ_rows = [
        "  [*Attack Vector*], [*Share*], [*FedAvg*], [*Multi-Krum*], [*Coord Median*], [*Trimmed Mean*],",
    ]

    c_fed = clean_map.get("FedAvg", "N/A")
    c_mk = clean_map.get("Multi-Krum", "N/A")
    c_cm = clean_map.get("Coordinate median", "N/A")
    c_tm = clean_map.get("Trimmed mean", "N/A")
    md_lines.append(f"| None (Clean) | 0% | {c_fed} | {c_mk} | {c_cm} | {c_tm} |")
    typ_rows.append(f"  [None (Clean)], [0%], [{c_fed}], [{c_mk}], [{c_cm}], [{c_tm}],")

    att_dict = defaultdict(dict)
    for atk, sh, agg, m_acc, s_acc in att_rows:
        att_dict[(atk, sh)][agg] = f"{fmt_fixed(m_acc, 2)} +- {fmt_fixed(s_acc, 2)}%"

    keys = sorted(list(att_dict.keys()), key=lambda x: (x[0], x[1]))
    for atk, sh in keys:
        val_map = att_dict[(atk, sh)]
        fed = val_map.get("FedAvg", "N/A")
        mk = val_map.get("Multi-Krum", "N/A")
        cm = val_map.get("Coordinate median", "N/A")
        tm = val_map.get("Trimmed mean", "N/A")
        md_lines.append(f"| {atk} | {sh}% | {fed} | {mk} | {cm} | {tm} |")
        typ_rows.append(f"  [{atk}], [{sh}%], [{fed}], [{mk}], [{cm}], [{tm}],")

    typst_table = (
        "#let table_1_robustness = table(\n"
        "  columns: (1.4fr, 1fr, 2fr, 2fr, 2.2fr, 2fr),\n"
        "  fill: none,\n"
        "  stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },\n"
        "  inset: 4pt,\n"
        + "\n".join(typ_rows) + "\n)\n"
    )

    return "\n".join(md_lines), typst_table


def build_table_2_precision_comparison(con: duckdb.DuckDBPyConnection) -> Tuple[str, str]:
    """Table 2: Float32 vs INT8 final accuracy and uplink bytes at 20% sign-flip."""
    rows = con.execute("""
        SELECT
            aggregator,
            wire_precision,
            AVG(final_accuracy) AS mean_acc,
            COALESCE(STDDEV(final_accuracy), 0.0) AS std_acc,
            AVG(bytes_per_client_round) / 1024.0 AS kb_per_client
        FROM runs
        WHERE attack = 'sign-flip' AND attacker_share = 0.20 AND experiment_type = 'grid'
        GROUP BY aggregator, wire_precision
        ORDER BY aggregator, wire_precision;
    """).fetchall()

    res_dict = defaultdict(dict)
    for agg, prec, m_acc, s_acc, kb in rows:
        res_dict[agg][prec] = {"mean": m_acc, "std": s_acc, "kb": kb}

    aggregators = ["FedAvg", "Multi-Krum", "Coordinate median", "Trimmed mean"]
    md_lines = [
        "| Aggregator | Float32 Acc | INT8 Acc | Acc Delta | Float32 Uplink (KiB) | INT8 Uplink (KiB) | Bandwidth Cut |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    typ_rows = [
        "  [*Aggregator*], [*Float32 Acc*], [*INT8 Acc*], [*Delta*], [*F32 Uplink*], [*INT8 Uplink*], [*Cut*],",
    ]

    for agg in aggregators:
        f32 = res_dict[agg].get("Float32")
        i8 = res_dict[agg].get("INT8")
        if not f32 or not i8:
            continue

        f32_str = f"{fmt_fixed(f32['mean'], 2)} +- {fmt_fixed(f32['std'], 2)}%"
        int8_str = f"{fmt_fixed(i8['mean'], 2)} +- {fmt_fixed(i8['std'], 2)}%"
        delta = i8["mean"] - f32["mean"]
        delta_str = f"{fmt_fixed(delta, 2, True)}%"

        kb_f32 = f32["kb"]
        kb_int8 = i8["kb"]
        cut_pct = (1.0 - (kb_int8 / kb_f32)) * 100.0

        md_lines.append(
            f"| {agg} | {f32_str} | {int8_str} | {delta_str} | {fmt_fixed(kb_f32, 1)} KiB | {fmt_fixed(kb_int8, 1)} KiB | -{fmt_fixed(cut_pct, 1)}% |"
        )
        typ_rows.append(
            f"  [{agg}], [{f32_str}], [{int8_str}], [{delta_str}], [{fmt_fixed(kb_f32, 1)} KiB], [{fmt_fixed(kb_int8, 1)} KiB], [-{fmt_fixed(cut_pct, 1)}%],"
        )

    typst_table = (
        "#let table_2_precision = table(\n"
        "  columns: (1.6fr, 1.8fr, 1.8fr, 1.1fr, 1.5fr, 1.5fr, 1.1fr),\n"
        "  fill: none,\n"
        "  stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },\n"
        "  inset: 4pt,\n"
        + "\n".join(typ_rows) + "\n)\n"
    )

    return "\n".join(md_lines), typst_table


def build_table_5_wrong_f(con: duckdb.DuckDBPyConnection) -> Tuple[str, str]:
    """Table 5: Sensitivity to misconfigured f (Actual f=6 [30%], sign-flip, INT8)."""
    rows = con.execute("""
        SELECT
            assumed_f,
            aggregator,
            AVG(final_accuracy) AS mean_acc,
            COALESCE(STDDEV(final_accuracy), 0.0) AS std_acc
        FROM runs
        WHERE experiment_type = 'wrong_f'
        GROUP BY assumed_f, aggregator
        ORDER BY assumed_f, aggregator;
    """).fetchall()

    val_map = defaultdict(dict)
    for af, agg, m_acc, s_acc in rows:
        val_map[af][agg] = f"{fmt_fixed(m_acc, 2)} +- {fmt_fixed(s_acc, 2)}%"

    md_lines = [
        "| Assumed f | Assumed Ratio (f/N) | Multi-Krum Final Acc | Trimmed Mean Final Acc | Setting |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    typ_rows = [
        "  [*Assumed $f$*], [*Assumed Ratio*], [*Multi-Krum Acc*], [*Trimmed Mean Acc*], [*Setting*],",
    ]

    assumed_list = sorted(list(val_map.keys()))
    # Notes describe the setting, not the outcome, so new results cannot make them false.
    actual_f = con.execute(
        "SELECT MIN(actual_f) FROM runs WHERE experiment_type = 'wrong_f'"
    ).fetchone()[0]

    def wrong_f_note(af: int) -> str:
        if actual_f is None:
            return ""
        if af < actual_f:
            return f"Underestimates attackers (assumed f < actual f = {actual_f})"
        if af == actual_f:
            return f"Assumed f equals actual f = {actual_f}"
        return f"Overestimates attackers (assumed f > actual f = {actual_f})"

    for af in assumed_list:
        mk_str = val_map[af].get("Multi-Krum", "N/A")
        tm_str = val_map[af].get("Trimmed mean", "N/A")
        ratio_str = f"{af}/20 ({fmt_fixed(af/20.0*100, 0)}%)"
        note = wrong_f_note(af)
        md_lines.append(f"| {af} | {ratio_str} | {mk_str} | {tm_str} | {note} |")
        typ_rows.append(f"  [{af}], [{ratio_str}], [{mk_str}], [{tm_str}], [{note}],")

    typst_table = (
        "#let table_3_wrong_f = table(\n"
        "  columns: (1.1fr, 1.4fr, 1.8fr, 1.8fr, 3.2fr),\n"
        "  fill: none,\n"
        "  stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },\n"
        "  inset: 4pt,\n"
        + "\n".join(typ_rows) + "\n)\n"
    )

    return "\n".join(md_lines), typst_table


def precision_delta_sentence(con: duckdb.DuckDBPyConnection) -> str:
    """States, from the data, whether the INT8 minus Float32 accuracy difference at
    20% sign-flip is smaller than the smaller of the two seed standard deviations."""
    rows = con.execute("""
        SELECT
            aggregator,
            AVG(final_accuracy) FILTER (WHERE wire_precision = 'INT8')
              - AVG(final_accuracy) FILTER (WHERE wire_precision = 'Float32') AS delta,
            LEAST(STDDEV(final_accuracy) FILTER (WHERE wire_precision = 'INT8'),
                  STDDEV(final_accuracy) FILTER (WHERE wire_precision = 'Float32')) AS min_std
        FROM runs
        WHERE attack = 'sign-flip' AND attacker_share = 0.20 AND experiment_type = 'grid'
        GROUP BY aggregator
        ORDER BY aggregator;
    """).fetchall()
    larger = [agg for agg, delta, min_std in rows if abs(delta) >= min_std]
    if not larger:
        return ("The Float32 to INT8 accuracy difference is smaller than one standard deviation "
                "for every aggregator in this table:")
    return ("The Float32 to INT8 accuracy difference is at least one standard deviation for: "
            + ", ".join(larger) + ":")


def build_table_6_multikrum_dynamics(con: duckdb.DuckDBPyConnection) -> Tuple[str, str]:
    """Table 6: Multi-Krum attacker rejection and honest false-rejection rates."""
    rows = con.execute("""
        SELECT
            attack,
            CAST(ROUND(attacker_share * 100) AS INTEGER) AS share_pct,
            wire_precision,
            AVG(attacker_rejection_rate) * 100.0 AS mean_att_rej,
            COALESCE(STDDEV(attacker_rejection_rate), 0.0) * 100.0 AS std_att_rej,
            AVG(honest_false_rejection_rate) * 100.0 AS mean_hon_rej,
            COALESCE(STDDEV(honest_false_rejection_rate), 0.0) * 100.0 AS std_hon_rej
        FROM runs
        WHERE aggregator = 'Multi-Krum' AND attack != 'none' AND experiment_type = 'grid'
        GROUP BY attack, share_pct, wire_precision
        ORDER BY attack, share_pct, wire_precision;
    """).fetchall()

    md_lines = [
        "| Attack Vector | Attacker Share | Wire | Attacker Rejection Rate (%) | Honest False-Rejection Rate (%) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    typ_rows = [
        "  [*Attack Vector*], [*Attacker Share*], [*Wire*], [*Attacker Rejection Rate*], [*Honest False-Rejection Rate*],",
    ]

    for atk, sh, prec, m_att, s_att, m_hon, s_hon in rows:
        att_str = f"{fmt_fixed(m_att, 2)} +- {fmt_fixed(s_att, 2)}%"
        hon_str = f"{fmt_fixed(m_hon, 2)} +- {fmt_fixed(s_hon, 2)}%"
        md_lines.append(f"| {atk} | {sh}% | {prec} | {att_str} | {hon_str} |")
        typ_rows.append(f"  [{atk}], [{sh}%], [{prec}], [{att_str}], [{hon_str}],")

    typst_table = (
        "#let table_4_multikrum = table(\n"
        "  columns: (1.6fr, 1.3fr, 1fr, 2.5fr, 2.5fr),\n"
        "  fill: none,\n"
        "  stroke: (x, y) => if y == 0 { (top: 0.8pt, bottom: 0.4pt) },\n"
        "  inset: 4.5pt,\n"
        + "\n".join(typ_rows) + "\n)\n"
    )

    return "\n".join(md_lines), typst_table


def _num(x: float, digits: int) -> float:
    """A JSON number rounded the same way as every report number (see stats.fmt_fixed)."""
    return float(fmt_fixed(x, digits))


def extract_summary_metrics(con: duckdb.DuckDBPyConnection) -> Dict[str, Any]:
    """Key numbers for summary_metrics.json.

    Every query is restricted to the main grid. The wrong-f runs share the same table and the
    same aggregator, attack and share values, so an unfiltered mean silently mixes them in.
    """
    metrics = {}

    metrics["total_runs_completed"] = con.execute("SELECT count(*) FROM runs WHERE experiment_type='grid'").fetchone()[0]

    clean_f32 = con.execute("SELECT AVG(final_accuracy) FROM runs WHERE experiment_type='grid' AND aggregator='FedAvg' AND attack='none' AND wire_precision='Float32'").fetchone()[0]
    clean_int8 = con.execute("SELECT AVG(final_accuracy) FROM runs WHERE experiment_type='grid' AND aggregator='FedAvg' AND attack='none' AND wire_precision='INT8'").fetchone()[0]
    metrics["fedavg_clean_f32_acc"] = _num(clean_f32, 2) if clean_f32 is not None else None
    metrics["fedavg_clean_int8_acc"] = _num(clean_int8, 2) if clean_int8 is not None else None

    fed_col = con.execute("SELECT AVG(final_accuracy) FROM runs WHERE experiment_type='grid' AND aggregator='FedAvg' AND attack='sign-flip' AND attacker_share=0.30 AND wire_precision='INT8'").fetchone()[0]
    metrics["fedavg_collapsed_30_signflip_acc"] = _num(fed_col, 2) if fed_col is not None else None

    mk_30 = con.execute("SELECT AVG(final_accuracy), COALESCE(STDDEV(final_accuracy), 0.0) FROM runs WHERE experiment_type='grid' AND aggregator='Multi-Krum' AND attack='sign-flip' AND attacker_share=0.30 AND wire_precision='INT8'").fetchone()
    metrics["multikrum_30_signflip_acc_mean"] = _num(mk_30[0], 2) if mk_30 and mk_30[0] is not None else None
    metrics["multikrum_30_signflip_acc_std"] = _num(mk_30[1], 2) if mk_30 and mk_30[1] is not None else None

    tm_30 = con.execute("SELECT AVG(final_accuracy), COALESCE(STDDEV(final_accuracy), 0.0) FROM runs WHERE experiment_type='grid' AND aggregator='Trimmed mean' AND attack='sign-flip' AND attacker_share=0.30 AND wire_precision='INT8'").fetchone()
    metrics["trimmed_mean_30_signflip_acc_mean"] = _num(tm_30[0], 2) if tm_30 and tm_30[0] is not None else None
    metrics["trimmed_mean_30_signflip_acc_std"] = _num(tm_30[1], 2) if tm_30 and tm_30[1] is not None else None

    f32_bytes = con.execute("SELECT AVG(bytes_per_client_round) FROM runs WHERE experiment_type='grid' AND wire_precision='Float32'").fetchone()[0]
    int8_bytes = con.execute("SELECT AVG(bytes_per_client_round) FROM runs WHERE experiment_type='grid' AND wire_precision='INT8'").fetchone()[0]
    if f32_bytes and int8_bytes:
        metrics["f32_kb_per_client_round"] = _num(f32_bytes / 1024.0, 1)
        metrics["int8_kb_per_client_round"] = _num(int8_bytes / 1024.0, 1)
        metrics["bandwidth_savings_pct"] = _num((1.0 - (int8_bytes / f32_bytes)) * 100.0, 1)

    wf_2 = con.execute("SELECT AVG(final_accuracy) FROM runs WHERE experiment_type='wrong_f' AND aggregator='Multi-Krum' AND assumed_f=2").fetchone()[0]
    wf_6 = con.execute("SELECT AVG(final_accuracy) FROM runs WHERE experiment_type='wrong_f' AND aggregator='Multi-Krum' AND assumed_f=6").fetchone()[0]
    metrics["wrong_f_mk_assumed_2"] = _num(wf_2, 2) if wf_2 is not None else None
    metrics["wrong_f_mk_assumed_6"] = _num(wf_6, 2) if wf_6 is not None else None

    return metrics


def extract_prose_metrics(con: duckdb.DuckDBPyConnection) -> Dict[str, str]:
    """Every number quoted in report prose and the README key findings, formatted from the database."""
    def one(sql):
        return con.execute(sql).fetchone()

    def ms(agg, attack, share, prec="INT8", exp="grid"):
        r = one(f"SELECT AVG(final_accuracy), COALESCE(STDDEV_SAMP(final_accuracy), 0) FROM runs "
                f"WHERE experiment_type='{exp}' AND aggregator='{agg}' AND attack='{attack}' "
                f"AND attacker_share={share} AND wire_precision='{prec}'")
        return r[0], r[1]

    def wf(agg, f):
        return one(f"SELECT AVG(final_accuracy), COALESCE(STDDEV_SAMP(final_accuracy), 0) FROM runs "
                   f"WHERE experiment_type='wrong_f' AND aggregator='{agg}' AND assumed_f={f}")

    out: Dict[str, str] = {}
    grid_n = one("SELECT COUNT(*) FROM runs WHERE experiment_type='grid'")[0]
    out["grid_runs"] = f"{grid_n:,}"
    out["wrong_f_runs"] = str(one("SELECT COUNT(*) FROM runs WHERE experiment_type='wrong_f'")[0])
    out["total_runs"] = str(grid_n + int(out["wrong_f_runs"]))
    n_all = one("SELECT COUNT(*) FROM runs")[0]
    out["all_runs"] = f"{n_all:,}"
    out["ext_runs"] = f"{n_all - int(out['total_runs']):,}"
    out["attacked_runs"] = str(one("SELECT COUNT(*) FROM runs WHERE experiment_type='grid' AND attack<>'none'")[0])
    b32 = one("SELECT AVG(bytes_per_client_round) FROM runs WHERE experiment_type='grid' AND wire_precision='Float32'")[0]
    b8 = one("SELECT AVG(bytes_per_client_round) FROM runs WHERE experiment_type='grid' AND wire_precision='INT8'")[0]
    out["f32_bytes"] = f"{b32:,.0f}"
    out["int8_bytes"] = f"{b8:,.0f}"
    out["f32_kb"] = f"{fmt_fixed(b32 / 1024, 1)}"
    out["int8_kb"] = f"{fmt_fixed(b8 / 1024, 1)}"
    out["savings"] = f"{fmt_fixed((1 - b8 / b32) * 100, 1)}"
    t32 = one("SELECT AVG(total_uplink_bytes) FROM runs WHERE experiment_type='grid' AND wire_precision='Float32'")[0]
    t8 = one("SELECT AVG(total_uplink_bytes) FROM runs WHERE experiment_type='grid' AND wire_precision='INT8'")[0]
    out["total_mb_f32"] = f"{fmt_fixed(t32 / 2**20, 1)}"
    out["total_mb_int8"] = f"{fmt_fixed(t8 / 2**20, 1)}"
    for key, (agg, atk, sh) in {
        "mk20": ("Multi-Krum", "sign-flip", 0.2), "mk30": ("Multi-Krum", "sign-flip", 0.3),
        "tm20": ("Trimmed mean", "sign-flip", 0.2), "tm30": ("Trimmed mean", "sign-flip", 0.3),
        "cm30": ("Coordinate median", "sign-flip", 0.3), "fa30": ("FedAvg", "sign-flip", 0.3),
        "fa20": ("FedAvg", "sign-flip", 0.2),
    }.items():
        m, sd = ms(agg, atk, sh)
        out[key] = f"{fmt_fixed(m, 2)}"
        out[key + "_sd"] = f"{fmt_fixed(sd, 2)}"
    m32, sd32 = ms("Multi-Krum", "sign-flip", 0.2, prec="Float32")
    out["mk20_f32"] = f"{fmt_fixed(m32, 2)}"
    out["mk20_f32_sd"] = f"{fmt_fixed(sd32, 2)}"
    for agg, tag in (("Multi-Krum", "mk"), ("Trimmed mean", "tm")):
        for f in (2, 4, 6, 8):
            m, sd = wf(agg, f)
            out[f"{tag}_wf{f}"] = f"{fmt_fixed(m, 2)}"
            out[f"{tag}_wf{f}_sd"] = f"{fmt_fixed(sd, 2)}"
    g = one("SELECT MIN(attacker_rejection_rate), MAX(attacker_rejection_rate) FROM runs WHERE experiment_type='grid' AND aggregator='Multi-Krum' AND attack='Gaussian'")
    s = one("SELECT MIN(attacker_rejection_rate), MAX(attacker_rejection_rate) FROM runs WHERE experiment_type='grid' AND aggregator='Multi-Krum' AND attack='sign-flip'")
    out["rej_gauss_min"] = f"{fmt_fixed(g[0] * 100, 1)}"
    out["rej_sf_min_run"] = f"{fmt_fixed(s[0] * 100, 1)}"
    sf = con.execute("SELECT attacker_share, AVG(attacker_rejection_rate) FROM runs WHERE experiment_type='grid' AND aggregator='Multi-Krum' AND attack='sign-flip' GROUP BY 1").fetchall()
    out["rej_sf_min"] = f"{fmt_fixed(min(v for _, v in sf) * 100, 1)}"
    out["rej_sf_max"] = f"{fmt_fixed(max(v for _, v in sf) * 100, 1)}"
    # Runs whose model diverged to a non-finite test loss; they end near chance accuracy.
    out["nonfinite_runs"] = str(one("SELECT count(*) FROM runs WHERE isnan(final_loss) OR isinf(final_loss)")[0])
    out["nonfinite_robust_runs"] = str(one("SELECT count(*) FROM runs WHERE (isnan(final_loss) OR isinf(final_loss)) "
                                          "AND aggregator <> 'FedAvg'")[0])
    return out


def write_prose_typ(path: Path, m: Dict[str, str]) -> None:
    lines = ["// Auto-generated from results/results.duckdb. Do not edit.", "#let m = ("]
    for k, v in m.items():
        lines.append(f'  {k.replace("-", "_")}: "{v}",')
    lines.append(")")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def key_findings_md(m: Dict[str, str]) -> str:
    return f"""## 2. Key Findings (generated from the database)

- **Uplink:** INT8 cuts each client update from {m["f32_kb"]} KiB to {m["int8_kb"]} KiB per round, a {m["savings"]}% reduction. A 50-round run with 20 clients sends {m["total_mb_int8"]} MiB instead of {m["total_mb_f32"]} MiB.
- **Accuracy with INT8:** at 20% sign-flip, Multi-Krum ends at {m["mk20"]} +- {m["mk20_sd"]}% with INT8 and {m["mk20_f32"]} +- {m["mk20_f32_sd"]}% with Float32. Plain FedAvg ends at {m["fa30"]}% at 30% sign-flip, which is chance level for 10 classes.
- **Defences at 30% sign-flip (INT8):** Multi-Krum {m["mk30"]} +- {m["mk30_sd"]}%, trimmed mean {m["tm30"]} +- {m["tm30_sd"]}%, coordinate median {m["cm30"]} +- {m["cm30_sd"]}%.
- **Multi-Krum attacker rejection (INT8 and Float32 pooled):** {m["rej_gauss_min"]}% in the worst Gaussian run. Under sign-flip the mean over seeds is between {m["rej_sf_min"]}% and {m["rej_sf_max"]}%, depending on attacker share, so some sign-flip updates are accepted.
- **Wrong assumed f (actual f = 6):** at assumed f = 2, Multi-Krum ends at {m["mk_wf2"]}% and trimmed mean at {m["tm_wf2"]}%. At assumed f = 8 they end at {m["mk_wf8"]}% and {m["tm_wf8"]}%.
""" + extended_findings_md(m) + "\n"


def extended_findings_md(m: Dict[str, str]) -> str:
    """Key findings from the extended study; each bullet appears only if its data exists."""
    out = []
    if "stat_n_equiv_robust" in m:
        out.append(
            f'- **Planned test ({m["stat_n_seeds"]} seeds, Holm over {m["stat_n_robust"]} robust-aggregator settings):** '
            f'INT8 lowers coordinate median in {m["stat_coordinate_n_sig"]} of {m["stat_coordinate_n"]} settings and '
            f'trimmed mean in {m["stat_trimmed_n_sig"]} of {m["stat_trimmed_n"]} (significant after correction); '
            f'Multi-Krum has {m["stat_multikrum_n_sig"]}. The 95% CI lies inside +-{m["stat_margin"]} points in '
            f'{m["stat_n_equiv_robust"]} of {m["stat_n_robust"]} settings; the exception is {m["stat_not_equiv_list"]}. '
            f'The largest loss is {m["stat_max_abs_robust"]} points.')
    if "late_n" in m:
        out.append(
            f'- **Seeds 10 to 19 alone (run after the analysis plan was fixed):** INT8 is lower for coordinate median '
            f'in {m["late_coordinate_n_neg"]} of {m["late_coordinate_n"]} settings and for trimmed mean in '
            f'{m["late_trimmed_n_neg"]} of {m["late_trimmed_n"]}. With {m["late_n_seeds"]} seeds and Holm over '
            f'{m["late_n"]} tests, {m["late_n_sig_holm"]} are significant on their own.')
    if "caf_trimmed_f6_diff" in m:
        out.append(
            f'- **Robust rules with no attackers:** told f = 6 instead of 0, Multi-Krum changes by {m["caf_multikrum_cost6"]} '
            f'points and trimmed mean by {m["caf_trimmed_cost6"]} (Float32, paired by seed). INT8 minus Float32 for trimmed mean is '
            f'{m["caf_trimmed_f2_diff"]}, {m["caf_trimmed_f4_diff"]} and {m["caf_trimmed_f6_diff"]} points at f = 2, 4 '
            f'and 6; for Multi-Krum it is {m["caf_multikrum_f2_diff"]}, {m["caf_multikrum_f4_diff"]} and '
            f'{m["caf_multikrum_f6_diff"]}.')
    if "mech_signflip_int8_err" in m:
        out.append(
            f'- **Mechanism (Multi-Krum, 20% sign-flip):** the INT8 error of an honest update has L2 norm '
            f'{m["mech_signflip_int8_err"]}, against {m["mech_signflip_int8_pair"]} between two honest updates and '
            f'{m["mech_signflip_int8_att"]} between an honest and an attacker update.')
    if "sa_ipm30_multikrum_rej_f32" in m:
        out.append(
            f'- **ALIE and IPM at their base strengths (5 seeds):** Multi-Krum rejected {m["sa_alie30_multikrum_rej_f32"]}% (Float32) and {m["sa_alie30_multikrum_rej_int8"]}% (INT8) of ALIE and '
            f'{m["sa_ipm30_multikrum_rej_f32"]}% and {m["sa_ipm30_multikrum_rej_int8"]}% of IPM updates at 30%. Under 30% IPM it ends at '
            f'{m["sa_ipm30_multikrum_int8"]}% (INT8), below FedAvg at {m["sa_ipm30_fedavg_int8"]}%.')
    if "ca_alie30_multikrum_f32" in m:
        out.append(
            f'- **ALIE and IPM at calibrated strengths ({m["ca_seeds"]} seeds, Float32):** at 30% ALIE (z x '
            f'{m["cal_alie30_strength"]}) FedAvg ends at {m["ca_alie30_fedavg_f32"]}% and Multi-Krum at '
            f'{m["ca_alie30_multikrum_f32"]}% (rejection {m["ca_alie30_multikrum_rej_f32"]}%). At 20% IPM (epsilon '
            f'{m["cal_ipm20_strength"]}) FedAvg ends at {m["ca_ipm20_fedavg_f32"]}%, Multi-Krum at '
            f'{m["ca_ipm20_multikrum_f32"]}%, coordinate median at {m["ca_ipm20_coordinate_f32"]}% and trimmed mean at '
            f'{m["ca_ipm20_trimmed_f32"]}%. INT8 is lower for coordinate median in {m["ca_cm_n_neg"]} of '
            f'{m["ca_cm_n"]} attacks.')
    if "wf_none_diff" in m:
        out.append(
            f'- **Sample-weighted FedAvg (Float32):** without attackers it ends {m["wf_none_diff"]} points above '
            f'unweighted FedAvg (p = {m["wf_none_p"]}). Under attack it is no defence: at 30% sign-flip it ends at '
            f'{m["wf_signflip30_w"]}%.')
    if "al_coordinate_none_a0p1_diff" in m:
        n_al = int(m["al_coordinate_none_a0p1_n"])
        floor = ", the smallest p possible with that many seeds" \
            if m["al_coordinate_none_a0p1_p"] == f"{fmt_fixed(2 / 2 ** n_al, 3)}" else ""
        out.append(
            f'- **Strong label skew (alpha 0.1):** in clean runs, coordinate median with INT8 ends at '
            f'{m["al_coordinate_none_a0p1"]}%; INT8 minus Float32 is {m["al_coordinate_none_a0p1_diff"]} points '
            f'({m["al_coordinate_none_a0p1_n"]} seeds, p = {m["al_coordinate_none_a0p1_p"]}{floor}).')
    if "bw_coordinate_signflip_int4" in m:
        out.append(
            f'- **INT4 and 1-bit sign:** at 20% sign-flip, Multi-Krum keeps {m["bw_multikrum_signflip_int4"]}% with INT4 '
            f'and {m["bw_multikrum_signflip_sign"]}% with Sign; coordinate median falls to '
            f'{m["bw_coordinate_signflip_int4"]}% with INT4 but keeps {m["bw_coordinate_signflip_sign"]}% with Sign.')
    if "tune_default_rank" in m:
        out.append(
            f'- **Hyperparameters:** on a held-out validation split, our fixed setting ranks {m["tune_default_rank"]} of '
            f'{m["tune_n_configs"]} for clean FedAvg, {m["tune_gap"]} points below the best ({m["tune_best"]}).')
    if "tuned_max_abs_robust" in m:
        out.append(
            f'- **Rerun at the best setting ({m["tuned_setting"]}):** Float32 accuracy rises by {m["tuned_gain_min"]} to '
            f'{m["tuned_gain_max"]} points over batch 128 in every setting except FedAvg under sign-flip. The largest INT8 minus Float32 '
            f'difference for a robust aggregator is {m["tuned_max_abs_robust"]} points ({m["tuned_max_abs_case"]}); '
            f'coordinate median is again lower with INT8 in {m["tuned_coord_n_neg"]} of {m["tuned_coord_n"]} settings.')
    if "cifar_max_abs_robust" in m:
        out.append(
            f'- **CIFAR-10 ({m["cifar_seeds"]} seeds, {m["cifar_rounds"]} rounds):** clean FedAvg reaches '
            f'{m["cifar_fedavg_none_f32"]}% with Float32. For the robust aggregators, INT8 minus Float32 is negative in '
            f'{m["cifar_n_neg"]} of {m["cifar_n_robust"]} settings and exceeds {m["stat_margin"]} points in '
            f'{m["cifar_n_over_margin"]} (largest {m["cifar_max_abs_robust"]}, {m["cifar_max_abs_case"]}); '
            f'{m["cifar_n_sig_raw"]} have p < 0.05 before correction and {m["cifar_n_sig_holm"]} after Holm.')
    return "\n".join(out) + ("\n" if out else "")


def update_readme_results(readme_path: Path, new_results_md: str):
    """Replaces the README text between <!-- RESULTS:START --> and <!-- RESULTS:END -->."""
    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()

    start_marker = "<!-- RESULTS:START -->"
    end_marker = "<!-- RESULTS:END -->"

    if start_marker not in content or end_marker not in content:
        sec3_marker = "## 3. Empirical Benchmark Matrix"
        sec4_marker = "## 4. Systems & Data Engineering Architecture"
        if sec3_marker in content and sec4_marker in content:
            parts = content.split(sec3_marker)
            before = parts[0]
            after = sec3_marker + parts[1]
            sub_parts = after.split(sec4_marker)
            new_content = before + start_marker + "\n" + new_results_md + "\n" + end_marker + "\n\n" + sec4_marker + sub_parts[1]
            with open(readme_path, "w", encoding="utf-8") as out_f:
                out_f.write(new_content)
            print("[+] Injected RESULTS markers and updated README.md.")
            return
        else:
            print("[!] Could not locate target section in README.md to replace.")
            return

    before = content.split(start_marker)[0]
    after = content.split(end_marker)[1]
    updated = before + start_marker + "\n" + new_results_md + "\n" + end_marker + after

    with open(readme_path, "w", encoding="utf-8") as out_f:
        out_f.write(updated)
    print("[+] Successfully updated README.md results block.")


def main():
    parser = argparse.ArgumentParser(description="Generate Report Assets from DuckDB Results")
    parser.add_argument("--db_path", type=str, default="results/results.duckdb", help="DuckDB results file")
    parser.add_argument("--figures_dir", type=str, default="results/figures", help="Directory to save figures")
    parser.add_argument("--report_dir", type=str, default="report", help="Directory for report artifacts")
    parser.add_argument("--readme_path", type=str, default="README.md", help="Path to README.md")
    args = parser.parse_args()

    db_path = Path(args.db_path)
    figures_dir = Path(args.figures_dir)
    report_dir = Path(args.report_dir)
    readme_path = Path(args.readme_path)

    if not db_path.exists():
        print(f"[!] Database {db_path} does not exist yet. Run experiments/run_grid.py first.")
        return

    ensure_dirs(figures_dir, report_dir, report_dir / "figures")
    con = duckdb.connect(str(db_path), read_only=True)

    print("==================================================================")
    print("EdgeFed-Bench: generating report assets")
    print("==================================================================")

    generate_figure_1_convergence(con, [figures_dir, report_dir / "figures"])
    generate_figure_2_attacker_share(con, [figures_dir, report_dir / "figures"])

    table_1_md, table_1_typ = build_table_1_robustness(con)
    table_2_md, table_2_typ = build_table_2_precision_comparison(con)
    table_5_md, table_3_typ = build_table_5_wrong_f(con)
    table_6_md, table_4_typ = build_table_6_multikrum_dynamics(con)
    ext_md, ext_typ, ext_metrics = extended_analysis.build(con, [figures_dir, report_dir / "figures"])

    typst_path = report_dir / "tables.typ"
    with open(typst_path, "w", encoding="utf-8") as f:
        f.write("// Auto-generated Typst tables from results/results.duckdb\n")
        f.write("// Written by experiments/make_report_assets.py. Do not edit by hand.\n\n")
        f.write(table_1_typ + "\n")
        f.write(table_2_typ + "\n")
        f.write(table_3_typ + "\n")
        f.write(table_4_typ + "\n")
        f.write(ext_typ + "\n")
    print(f"[+] Saved Typst tables to: {typst_path}")

    metrics = extract_summary_metrics(con)
    metrics_path = report_dir / "summary_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[+] Saved summary metrics to: {metrics_path}")

    prose = extract_prose_metrics(con)
    n_seeds, seed_lo, seed_hi = grid_seeds(con)
    prose["grid_seeds"] = str(n_seeds)
    prose["grid_seed_range"] = f"{seed_lo} to {seed_hi}"
    prose.update(ext_metrics)
    write_prose_typ(report_dir / "metrics.typ", prose)
    print(f"[+] Saved report prose metrics to: {report_dir / 'metrics.typ'}")

    results_md = key_findings_md(prose) + f"""## 3. Results by Configuration (50 Rounds, 20 Clients, $\\alpha = 0.5$, {n_seeds} Seeds)

### 3.1. Final Accuracy by Attack and Aggregator (INT8)
Final test accuracy, mean $\\pm$ standard deviation over seeds {seed_lo} to {seed_hi}:

{table_1_md}

### 3.2. Float32 versus INT8 at 20% Sign-Flip
INT8 cuts uplink by {prose["savings"]}%. {precision_delta_sentence(con)}

{table_2_md}

### 3.3. Convergence and Attacker Share

<p align="center">
  <img src="results/figures/fig1_convergence_20pct_signflip.png" alt="Convergence Trajectory" width="48%" />
  <img src="results/figures/fig2_accuracy_vs_attacker_share.png" alt="Accuracy vs Attacker Share" width="48%" />
</p>

### 3.4. Wrong Assumed $f$ (Actual $f=6$, 30% Attackers, Sign-Flip, INT8)
The server is told a number of attackers $f$ that differs from the actual 6:

{table_5_md}

### 3.5. Multi-Krum Rejection Rates
Attacker rejection and honest false-rejection rates, averaged over all 50 rounds and over seeds, for each wire precision:

{table_6_md}

{ext_md}"""

    update_readme_results(readme_path, results_md)
    con.close()
    print("==================================================================")
    print("Asset generation complete.")
    print("==================================================================")


if __name__ == "__main__":
    main()
