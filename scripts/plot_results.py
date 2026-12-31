from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EVAL_REPORT_PATH = Path("artifacts/router_eval_report.json")
REPLAY_SUMMARY_PATH = Path("artifacts/local_replay_summary.json")
ASSETS_DIR = Path("docs/assets")


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)


def plot_accuracy_vs_escalation(eval_data: dict, replay_data: dict) -> Path:
    always_local = eval_data["baselines_test"]["always_local_acc"] * 100.0
    always_cloud = eval_data["baselines_test"]["always_cloud_acc"] * 100.0

    s1_curve = eval_data["stage1_test"]["curve"]
    s2_curve = eval_data["stage2_test"]["curve"]
    heur_curve = eval_data["heuristic_test"]["curve"]

    rates = [0.0] + [r["escalation_rate"] * 100.0 for r in s1_curve] + [100.0]
    rand_acc = [always_local] + [r["random_acc"] * 100.0 for r in s1_curve] + [always_cloud]
    heur_acc = [always_local] + [r["router_acc"] * 100.0 for r in heur_curve] + [always_cloud]
    s1_acc = [always_local] + [r["router_acc"] * 100.0 for r in s1_curve] + [always_cloud]
    s2_acc = [always_local] + [r["router_acc"] * 100.0 for r in s2_curve] + [always_cloud]

    live_cloud_pct = 100.0 - float(replay_data["cloud_calls_saved_pct"])
    live_acc = float(replay_data["live_accuracy"]) * 100.0

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
    _style_axes(ax)

    ax.plot(rates, rand_acc, linestyle=":", marker="x", color="#94A3B8", linewidth=1.6, label="Random Escalation (200-seed avg)")
    ax.plot(rates, heur_acc, linestyle="--", marker="s", markersize=5, color="#64748B", linewidth=1.6, label="Length/Keyword Heuristic")
    ax.plot(rates, s1_acc, linestyle="-", marker="o", markersize=5.5, color="#0EA5E9", linewidth=2.0, label="Stage 1 Pre-Router (Prompt Only)")
    ax.plot(rates, s2_acc, linestyle="-", marker="o", markersize=6.0, color="#1D4ED8", linewidth=2.4, label="Stage 2 Post-Verifier (Calibrated)")

    ax.scatter(
        [live_cloud_pct],
        [live_acc],
        s=110,
        marker="*",
        color="#EA580C",
        zorder=6,
        label=f"Live Replay ({live_cloud_pct:.0f}% cloud, {live_acc:.1f}% acc)",
    )

    ax.axhline(always_cloud, color="#0F172A", linestyle="-.", linewidth=1.0, alpha=0.55)
    ax.text(2.0, always_cloud + 0.8, f"Always Cloud ({always_cloud:.1f}%)", fontsize=8.5, color="#334155")

    ax.axhline(always_local, color="#0F172A", linestyle="-.", linewidth=1.0, alpha=0.55)
    ax.text(2.0, always_local - 2.3, f"Always Local ({always_local:.1f}%)", fontsize=8.5, color="#334155")

    ax.set_title("RouteWise: Accuracy vs. Cloud Escalation Rate (Held-Out Test, n=80)", fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xlabel("Cloud Escalation Rate (%)", fontsize=10, color="#1E293B")
    ax.set_ylabel("Accuracy (%)", fontsize=10, color="#1E293B")
    ax.set_xlim(-2, 102)
    ax.set_ylim(58, 99)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        framealpha=0.95,
        fontsize=8.5,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.17),
    )

    out_path = ASSETS_DIR / "accuracy_vs_escalation.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_local_latency(replay_data: dict) -> Path:
    by_route = replay_data["latency_by_route"]
    overall = replay_data["overall_latency"]

    labels = [
        f"Direct Cloud\n(n={by_route['direct_cloud']['count']})",
        f"Local Hit\n(n={by_route['local_hit']['count']})",
        f"Local -> Cloud\n(n={by_route['local_then_cloud']['count']})",
        f"Overall\n(n={overall['count']})",
    ]
    p50_s = [
        by_route["direct_cloud"]["p50_ms"] / 1000.0,
        by_route["local_hit"]["p50_ms"] / 1000.0,
        by_route["local_then_cloud"]["p50_ms"] / 1000.0,
        overall["p50_ms"] / 1000.0,
    ]
    p95_s = [
        by_route["direct_cloud"]["p95_ms"] / 1000.0,
        by_route["local_hit"]["p95_ms"] / 1000.0,
        by_route["local_then_cloud"]["p95_ms"] / 1000.0,
        overall["p95_ms"] / 1000.0,
    ]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=200)
    _style_axes(ax)

    bars_p50 = ax.bar(x - width / 2, p50_s, width, label="p50 Latency (s)", color="#1D4ED8")
    bars_p95 = ax.bar(x + width / 2, p95_s, width, label="p95 Latency (s)", color="#93C5FD")

    for bars in (bars_p50, bars_p95):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.6,
                f"{h:.1f}s",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#1E293B",
            )

    ax.set_title("Local Hardware Latency by Route Path (Ryzen 5 7430U, 8GB RAM, CPU-Only)", fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    ax.set_ylabel("End-to-End Latency (seconds)", fontsize=10, color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, color="#1E293B")
    ax.set_ylim(0, max(p95_s) + 5.0)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    out_path = ASSETS_DIR / "local_latency_by_route.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    eval_data = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    replay_data = json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))

    p1 = plot_accuracy_vs_escalation(eval_data, replay_data)
    p2 = plot_local_latency(replay_data)
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")


if __name__ == "__main__":
    main()
