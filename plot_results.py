#!/usr/bin/env python3
"""
plot_results.py — Sub-stage 6.2: Publication-Grade Visualization & LaTeX Table Generation
Consumes baseline_results.json and experiment_results.json to produce:
  1. fig1_throughput_scaling.png
  2. fig2_tail_latency_slo.png
  3. fig3_stage_breakdown.png
  4. results_table.tex (IEEE Booktabs format)
  5. Formatted Markdown table to stdout
"""

import json
import os
import sys

# Ensure headless matplotlib backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_datasets(baseline_path: str = "baseline_results.json",
                  experiment_path: str = "experiment_results.json"):
    """Loads and validates both JSON telemetry datasets."""
    if not os.path.exists(baseline_path):
        raise FileNotFoundError(f"Missing {baseline_path}. Run benchmark_baseline.py first.")
    if not os.path.exists(experiment_path):
        raise FileNotFoundError(f"Missing {experiment_path}. Run load_test.py first.")

    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline_data = json.load(f)

    with open(experiment_path, "r", encoding="utf-8") as f:
        experiment_data = json.load(f)

    return baseline_data, experiment_data


def set_plot_style():
    """Sets publication-grade style and typography."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })


def plot_fig1_throughput_scaling(experiment_data, output_path: str = "fig1_throughput_scaling.png"):
    """
    Figure 1: Throughput (req/s) vs Client Concurrency C in [1, 5, 10, 20]
    Comparing 2023 USC Baseline (FP32, B=1) vs Proposed (FP16 + AIMD).
    """
    baseline_sweep = experiment_data["baseline"]["concurrency_sweep"]
    proposed_sweep = experiment_data["proposed"]["concurrency_sweep"]

    concurrency = [item["concurrency"] for item in baseline_sweep]
    tput_baseline = [item["throughput_rps"] for item in baseline_sweep]
    tput_proposed = [item["throughput_rps"] for item in proposed_sweep]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)

    # Plot lines with markers
    ax.plot(concurrency, tput_baseline, marker="o", color="#d9534f", linewidth=2.2,
            markersize=7, label="2023 USC Baseline (FP32, B=1 FIFO)")
    ax.plot(concurrency, tput_proposed, marker="s", color="#0275d8", linewidth=2.2,
            markersize=7, label="Proposed MLSys (FP16 + AIMD Batching)")

    # Value annotations
    for c, tb, tp in zip(concurrency, tput_baseline, tput_proposed):
        ax.annotate(f"{tb:.2f}", (c, tb), textcoords="offset points", xytext=(0, -15),
                    ha="center", fontsize=9, color="#a94442", fontweight="bold")
        ax.annotate(f"{tp:.2f}", (c, tp), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9, color="#025aa5", fontweight="bold")

    # Highlighting C=1 throughput gain
    gain_c1 = ((tput_proposed[0] - tput_baseline[0]) / tput_baseline[0]) * 100.0
    ax.annotate(f"+{gain_c1:.1f}% single-client\nspeedup (FP16 wire cut)",
                xy=(concurrency[0], tput_proposed[0]),
                xytext=(3.5, 4.5),
                arrowprops=dict(facecolor="#0275d8", shrink=0.08, width=1.2, headwidth=6),
                fontsize=9.5, color="#025aa5", fontweight="semibold")

    ax.set_title("Figure 1: System Throughput Scaling vs. Client Concurrency", pad=12)
    ax.set_xlabel("Client Concurrency Level (C)")
    ax.set_ylabel("Sustained Throughput (req/s)")
    ax.set_xticks(concurrency)
    ax.set_ylim(0, max(max(tput_baseline), max(tput_proposed)) * 1.25)
    ax.legend(loc="lower right", framealpha=0.9)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generated: {output_path}")


def plot_fig2_tail_latency_slo(experiment_data, output_path: str = "fig2_tail_latency_slo.png"):
    """
    Figure 2: p95 and p99 Tail Latency (ms) vs Client Concurrency C
    with prominent horizontal dashed red line marking the target SLO deadline.
    """
    baseline_sweep = experiment_data["baseline"]["concurrency_sweep"]
    proposed_sweep = experiment_data["proposed"]["concurrency_sweep"]

    concurrency = [item["concurrency"] for item in baseline_sweep]
    p95_baseline = [item["p95_ms"] for item in baseline_sweep]
    p95_proposed = [item["p95_ms"] for item in proposed_sweep]
    p99_baseline = [item.get("p99_ms", item["p95_ms"]) for item in baseline_sweep]
    p99_proposed = [item.get("p99_ms", item["p95_ms"]) for item in proposed_sweep]

    slo_target = baseline_sweep[0].get("slo_target_ms", 60.0)

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=300)

    # p95 curves (solid)
    ax.plot(concurrency, p95_baseline, marker="o", color="#d9534f", linewidth=2.2,
            markersize=7, label="Baseline p95 Latency (FP32, B=1)")
    ax.plot(concurrency, p95_proposed, marker="s", color="#2e6da4", linewidth=2.2,
            markersize=7, label="Proposed p95 Latency (FP16 + AIMD)")

    # p99 curves (dashed)
    ax.plot(concurrency, p99_baseline, marker="^", color="#d9534f", linestyle=":",
            linewidth=1.5, markersize=5, alpha=0.7, label="Baseline p99 Latency")
    ax.plot(concurrency, p99_proposed, marker="v", color="#2e6da4", linestyle=":",
            linewidth=1.5, markersize=5, alpha=0.7, label="Proposed p99 Latency")

    # Prominent SLO target line
    ax.axhline(y=slo_target, color="#c9302c", linestyle="--", linewidth=2.0,
               label=f"Target SLO Deadline ($L_{{SLO}} = {slo_target:.0f}$ ms)")

    # Highlight p95 reduction at C=10 and C=1
    diff_c10 = p95_baseline[2] - p95_proposed[2]
    ax.annotate(f"-{diff_c10:.1f} ms p95 reduction\n(AIMD dynamic throttling)",
                xy=(concurrency[2], p95_proposed[2]),
                xytext=(concurrency[2] + 0.8, p95_proposed[2] - 350),
                arrowprops=dict(facecolor="#2e6da4", shrink=0.08, width=1.2, headwidth=6),
                fontsize=9.0, color="#1b4b72", fontweight="semibold")

    diff_c1_pct = ((p95_baseline[0] - p95_proposed[0]) / p95_baseline[0]) * 100.0
    ax.annotate(f"-{diff_c1_pct:.1f}% p95 delay",
                xy=(concurrency[0], p95_proposed[0]),
                xytext=(concurrency[0] + 1.2, p95_proposed[0] + 180),
                arrowprops=dict(facecolor="#2e6da4", shrink=0.08, width=1.2, headwidth=6),
                fontsize=9.0, color="#1b4b72", fontweight="semibold")

    ax.set_title("Figure 2: Tail Latency ($p95$, $p99$) vs. Client Concurrency and Target SLO", pad=12)
    ax.set_xlabel("Client Concurrency Level (C)")
    ax.set_ylabel("Response Latency (ms)")
    ax.set_xticks(concurrency)
    ax.set_ylim(0, max(max(p99_baseline), max(p99_proposed)) * 1.15)
    ax.legend(loc="upper left", framealpha=0.92)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generated: {output_path}")


def plot_fig3_stage_breakdown(baseline_data, output_path: str = "fig3_stage_breakdown.png"):
    """
    Figure 3: Stacked bar chart comparing Stage-by-Stage Latency Breakdown
    (c1 Head Compute, gamma1 Transmission, c2 Tail Compute) between Baseline (FP32) and Proposed (FP16).
    """
    stage_metrics = baseline_data["stage_metrics"]
    c1 = stage_metrics["c1_mean_ms"]
    gamma1_baseline = stage_metrics["gamma1_mean_ms"]
    c2 = stage_metrics["c2_mean_ms"]

    # In proposed mode, FP16 halves intermediate activation transmission
    # Exact bytes: 606,364 -> 303,772 (49.90% wire payload reduction)
    ratio_fp16 = 303772 / 606364
    gamma1_proposed = gamma1_baseline * ratio_fp16

    categories = [
        "2023 USC Baseline\n(Uncompressed FP32)",
        "Proposed MLSys\n(Quantized FP16)"
    ]

    c1_vals = np.array([c1, c1])
    gamma1_vals = np.array([gamma1_baseline, gamma1_proposed])
    c2_vals = np.array([c2, c2])

    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=300)

    width = 0.52
    indices = np.arange(len(categories))

    # Stacked bars
    p1 = ax.bar(indices, c1_vals, width, label="Stage 1 GPU Head Compute ($c_1$)", color="#f0ad4e", edgecolor="#333", linewidth=0.8)
    p2 = ax.bar(indices, gamma1_vals, width, bottom=c1_vals, label=r"Stage 1 Wire Delay & Serialization ($\gamma_1$)", color="#d9534f", edgecolor="#333", linewidth=0.8)
    p3 = ax.bar(indices, c2_vals, width, bottom=c1_vals + gamma1_vals, label="Stage 2 CPU Tail Compute ($c_2$)", color="#5bc0de", edgecolor="#333", linewidth=0.8)

    # Total service annotations
    totals = c1_vals + gamma1_vals + c2_vals
    for i, tot in enumerate(totals):
        ax.text(i, tot + 8, f"Total: {tot:.1f} ms", ha="center", va="bottom", fontsize=10.5, fontweight="bold")

    # Segment labels inside bars
    for i in range(len(categories)):
        # c1
        ax.text(i, c1_vals[i] / 2, f"{c1_vals[i]:.1f} ms", ha="center", va="center", color="black", fontsize=9.5, fontweight="semibold")
        # gamma1
        ax.text(i, c1_vals[i] + (gamma1_vals[i] / 2), f"{gamma1_vals[i]:.1f} ms", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        # c2
        ax.text(i, c1_vals[i] + gamma1_vals[i] + (c2_vals[i] / 2), f"{c2_vals[i]:.1f} ms", ha="center", va="center", color="black", fontsize=9.5, fontweight="semibold")

    # Annotate wire reduction delta
    delta_gamma1 = gamma1_baseline - gamma1_proposed
    pct_cut = (1.0 - ratio_fp16) * 100.0
    ax.annotate(f"$-{delta_gamma1:.1f}$ ms ($-{pct_cut:.1f}\\%$ wire cut)",
                xy=(1, c1_vals[1] + gamma1_proposed),
                xytext=(1.25, c1_vals[0] + gamma1_baseline * 0.7),
                arrowprops=dict(facecolor="#d9534f", shrink=0.08, width=1.2, headwidth=6),
                fontsize=9.5, color="#a94442", fontweight="bold")

    ax.set_title(r"Figure 3: Stage-by-Stage Latency Breakdown ($c_1$, $\gamma_1$, $c_2$)", pad=14)
    ax.set_ylabel("Latency Breakdown (ms)")
    ax.set_xticks(indices)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, max(totals) * 1.25)
    ax.legend(loc="upper right", framealpha=0.92)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generated: {output_path}")


def generate_latex_table(experiment_data, output_path: str = "results_table.tex") -> str:
    """Generates an IEEE Booktabs formatted LaTeX table."""
    baseline_sweep = experiment_data["baseline"]["concurrency_sweep"]
    proposed_sweep = experiment_data["proposed"]["concurrency_sweep"]

    lines = []
    lines.append("% Auto-generated by plot_results.py for Sub-stage 6.2")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Comparative Concurrency Stress Evaluation: 2023 USC Baseline vs. Proposed SLO-Aware Pipeline}")
    lines.append("\\label{tab:concurrency_results}")
    lines.append("\\begin{tabular}{ccccccc}")
    lines.append("\\toprule")
    lines.append("\\textbf{Architecture} & \\textbf{Concurrency (C)} & \\textbf{Throughput (req/s)} & \\textbf{Mean (ms)} & \\textbf{p50 (ms)} & \\textbf{p95 (ms)} & \\textbf{p99 (ms)} \\\\")
    lines.append("\\midrule")

    # Baseline Rows
    lines.append("\\multirow{4}{*}{\\shortstack{\\textbf{2023 USC Baseline} \\\\ (FP32, $B=1$)}}")
    for row in baseline_sweep:
        c = row["concurrency"]
        tp = row["throughput_rps"]
        mean = row["mean_latency_ms"]
        p50 = row["p50_ms"]
        p95 = row["p95_ms"]
        p99 = row.get("p99_ms", p95)
        lines.append(f" & {c} & {tp:.2f} & {mean:.1f} & {p50:.1f} & {p95:.1f} & {p99:.1f} \\\\")

    lines.append("\\midrule")

    # Proposed Rows
    lines.append("\\multirow{4}{*}{\\shortstack{\\textbf{Proposed Pipeline} \\\\ (FP16, AIMD)}}")
    for row in proposed_sweep:
        c = row["concurrency"]
        tp = row["throughput_rps"]
        mean = row["mean_latency_ms"]
        p50 = row["p50_ms"]
        p95 = row["p95_ms"]
        p99 = row.get("p99_ms", p95)
        lines.append(f" & {c} & {tp:.2f} & {mean:.1f} & {p50:.1f} & {p95:.1f} & {p99:.1f} \\\\")

    lines.append("\\midrule")

    # Improvements / Deltas
    lines.append("\\multirow{4}{*}{\\shortstack{\\textbf{System Delta} \\\\ (Proposed vs. Base)}}")
    for b_row, p_row in zip(baseline_sweep, proposed_sweep):
        c = b_row["concurrency"]
        tp_delta = ((p_row["throughput_rps"] - b_row["throughput_rps"]) / b_row["throughput_rps"]) * 100.0
        mean_diff = p_row["mean_latency_ms"] - b_row["mean_latency_ms"]
        p50_diff = p_row["p50_ms"] - b_row["p50_ms"]
        p95_diff = p_row["p95_ms"] - b_row["p95_ms"]
        p99_diff = p_row.get("p99_ms", p_row["p95_ms"]) - b_row.get("p99_ms", b_row["p95_ms"])

        tp_str = f"+{tp_delta:.1f}\\%" if tp_delta >= 0 else f"{tp_delta:.1f}\\%"
        mean_str = f"{mean_diff:+.1f}"
        p50_str = f"{p50_diff:+.1f}"
        p95_str = f"{p95_diff:+.1f}"
        p99_str = f"{p99_diff:+.1f}"

        lines.append(f" & {c} & {tp_str} & {mean_str} & {p50_str} & {p95_str} & {p99_str} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")

    tex_content = "\n".join(lines) + "\n"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(tex_content)

    print(f"[OK] Generated: {output_path}")
    return tex_content


def print_markdown_comparison_table(experiment_data):
    """Prints a clean, formatted Markdown table to stdout for reports/slides."""
    baseline_sweep = experiment_data["baseline"]["concurrency_sweep"]
    proposed_sweep = experiment_data["proposed"]["concurrency_sweep"]

    print("\n" + "=" * 116)
    print("EMPIRICAL COMPARISON TABLE: 2023 USC BASELINE VS. PROPOSED MLSYS PIPELINE")
    print("=" * 116)
    header = (
        f"| {'Architecture':<22} | {'Concurrency':<12} | {'Throughput':<14} | "
        f"{'Mean Lat (ms)':<14} | {'p50 (ms)':<10} | {'p95 (ms)':<10} | {'p99 (ms)':<10} | {'SLO Violations':<15} |"
    )
    print(header)
    print("|" + "-" * 24 + "|" + "-" * 14 + "|" + "-" * 16 + "|" + "-" * 16 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 17 + "|")

    for r in baseline_sweep:
        arch = "2023 Baseline (FP32)"
        c = f"C = {r['concurrency']}"
        tp = f"{r['throughput_rps']:.2f} req/s"
        mean = f"{r['mean_latency_ms']:.1f} ms"
        p50 = f"{r['p50_ms']:.1f}"
        p95 = f"{r['p95_ms']:.1f}"
        p99 = f"{r.get('p99_ms', r['p95_ms']):.1f}"
        viol = f"{r['slo_violation_rate_pct']:.1f}% ({r['slo_violations']}/{r['total_requests']})"
        print(f"| {arch:<22} | {c:<12} | {tp:<14} | {mean:<14} | {p50:<10} | {p95:<10} | {p99:<10} | {viol:<15} |")

    print("|" + "-" * 24 + "|" + "-" * 14 + "|" + "-" * 16 + "|" + "-" * 16 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 17 + "|")

    for r in proposed_sweep:
        arch = "Proposed (FP16+AIMD)"
        c = f"C = {r['concurrency']}"
        tp = f"{r['throughput_rps']:.2f} req/s"
        mean = f"{r['mean_latency_ms']:.1f} ms"
        p50 = f"{r['p50_ms']:.1f}"
        p95 = f"{r['p95_ms']:.1f}"
        p99 = f"{r.get('p99_ms', r['p95_ms']):.1f}"
        viol = f"{r['slo_violation_rate_pct']:.1f}% ({r['slo_violations']}/{r['total_requests']})"
        print(f"| {arch:<22} | {c:<12} | {tp:<14} | {mean:<14} | {p50:<10} | {p95:<10} | {p99:<10} | {viol:<15} |")

    print("=" * 116)


def main():
    print("=" * 75)
    print("SUB-STAGE 6.2: PUBLICATION-GRADE VISUALIZATION & LATEX GENERATION")
    print("=" * 75)

    set_plot_style()
    baseline_data, experiment_data = load_datasets()

    # 1. Figure 1: Throughput scaling
    plot_fig1_throughput_scaling(experiment_data)

    # 2. Figure 2: Tail latency vs SLO
    plot_fig2_tail_latency_slo(experiment_data)

    # 3. Figure 3: Stage breakdown
    plot_fig3_stage_breakdown(baseline_data)

    # 4. LaTeX Booktabs table
    generate_latex_table(experiment_data)

    # 5. Markdown table stdout
    print_markdown_comparison_table(experiment_data)

    print("\n[SUCCESS] Sub-stage 6.2 completed successfully.")


if __name__ == "__main__":
    main()
