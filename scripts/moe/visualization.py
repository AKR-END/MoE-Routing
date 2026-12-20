"""
Expert Usage Visualization
===========================
Tools for visualizing Mixture-of-Experts routing behavior during training.

Generates plots showing:
    1. Routing dynamics over time (drop rates, load balance metrics)
    2. Aggregate token distribution across experts
"""

from __future__ import annotations
import json
from typing import List, Dict
import matplotlib.pyplot as plt


def plot_expert_usage_from_jsonl(jsonl_path: str, output_path: str):
    """
    Create visualization plots from MoE training statistics.

    Reads a JSONL file containing per-step statistics and generates two plots:
        1. Routing Dynamics: Shows drop_rate, importance_cv2, and load_cv2 over time
        2. Expert Usage: Bar chart of total tokens routed to each expert

    Expected JSONL format (one JSON object per line):
        {
            "step": int,
            "tokens_per_expert": [E ints],     # Optional
            "overflow_per_expert": [E ints],   # Optional
            "importance_cv2": float,           # Optional
            "load_cv2": float,                 # Optional
            "drop_rate": float                 # Optional
        }

    Args:
        jsonl_path: Path to input JSONL file with training statistics
        output_path: Base path for output PNG files
                    Will create:
                        - {output_path}_dynamics.png
                        - {output_path}_experts.png

    Example:
        plot_expert_usage_from_jsonl(
            "runs/moe_topk/moe_stats.jsonl",
            "figures/moe_analysis.png"
        )
    """
    # Initialize containers for time-series data
    training_steps = []
    drop_rates = []
    importance_cv2_values = []
    load_cv2_values = []

    # Accumulator for total tokens per expert across all steps
    aggregated_tokens_per_expert = None

    # --- Parse JSONL file ---
    with open(jsonl_path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            # Extract time-series metrics
            training_steps.append(record.get("step"))
            drop_rates.append(record.get("drop_rate", 0.0))
            importance_cv2_values.append(record.get("importance_cv2", 0.0))
            load_cv2_values.append(record.get("load_cv2", 0.0))

            # Aggregate tokens per expert
            tokens_per_expert = record.get("tokens_per_expert", None)
            if tokens_per_expert is not None:
                if aggregated_tokens_per_expert is None:
                    # Initialize with first entry
                    aggregated_tokens_per_expert = tokens_per_expert[:]
                else:
                    # Accumulate tokens
                    aggregated_tokens_per_expert = [
                        current + new
                        for current, new in zip(aggregated_tokens_per_expert, tokens_per_expert)
                    ]

    # --- Plot 1: Routing Dynamics Over Time ---
    plt.figure(figsize=(10, 6))

    # Plot drop rate (token overflow percentage)
    plt.plot(
        training_steps, drop_rates,
        label="Token Drop Rate",
        marker='o', markersize=3, linewidth=1.5
    )

    # Plot importance CV^2 (routing probability balance)
    plt.plot(
        training_steps, importance_cv2_values,
        label="Importance CV²",
        marker='s', markersize=3, linewidth=1.5
    )

    # Plot load CV^2 (actual load balance)
    plt.plot(
        training_steps, load_cv2_values,
        label="Load CV²",
        marker='^', markersize=3, linewidth=1.5
    )

    # Formatting
    plt.xlabel("Training Step", fontsize=12)
    plt.ylabel("Metric Value", fontsize=12)
    plt.title("MoE Routing Dynamics During Training", fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()

    # Save dynamics plot
    dynamics_output = output_path.replace(".png", "_dynamics.png")
    plt.savefig(dynamics_output, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[viz] Saved routing dynamics plot: {dynamics_output}")

    # --- Plot 2: Aggregate Expert Usage ---
    if aggregated_tokens_per_expert is not None:
        plt.figure(figsize=(10, 6))

        num_experts = len(aggregated_tokens_per_expert)
        expert_indices = list(range(num_experts))

        # Create bar chart
        bars = plt.bar(
            expert_indices,
            aggregated_tokens_per_expert,
            color='steelblue',
            edgecolor='black',
            linewidth=1.2
        )

        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f'{int(height):,}',
                ha='center', va='bottom',
                fontsize=9
            )

        # Formatting
        plt.xlabel("Expert ID", fontsize=12)
        plt.ylabel("Total Tokens Routed", fontsize=12)
        plt.title("Total Token Distribution Across Experts", fontsize=14, fontweight='bold')
        plt.xticks(expert_indices)
        plt.grid(True, axis='y', alpha=0.3, linestyle='--')
        plt.tight_layout()

        # Save expert usage plot
        experts_output = output_path.replace(".png", "_experts.png")
        plt.savefig(experts_output, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"[viz] Saved expert usage plot: {experts_output}")
    else:
        print("[viz] No token distribution data found, skipping expert usage plot")
