"""
Visualization utilities for experiment results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import List, Dict, Any
from pathlib import Path


def create_comparison_plots(
    results_data: Dict[str, Any],
    output_dir: Path
):
    """
    Create comprehensive visualization plots for the experiment.
    
    Args:
        results_data: Dictionary containing experiment results
        output_dir: Directory to save plots
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    sns.set_palette("husl")
    
    # Create multi-panel figure
    fig = plt.figure(figsize=(16, 10))
    
    # Extract data
    models = list(results_data.get("by_model", {}).keys())
    
    if not models:
        return
    
    # Plot 1: Mean scores comparison
    ax1 = plt.subplot(2, 3, 1)
    for model in models:
        model_data = results_data["by_model"][model]
        metrics = model_data["metrics"]
        
        x = [model.split("/")[-1]]
        self_mean = [metrics["mean_self_score"]]
        other_mean = [metrics["mean_other_score"]]
        
        x_pos = models.index(model)
        ax1.bar(x_pos - 0.2, self_mean, 0.4, label="Self" if model == models[0] else "", color='skyblue')
        ax1.bar(x_pos + 0.2, other_mean, 0.4, label="Other" if model == models[0] else "", color='lightcoral')
    
    ax1.set_ylabel("Mean Score")
    ax1.set_title("Self vs Other Mean Scores")
    ax1.set_xticks(range(len(models)))
    ax1.set_xticklabels([m.split("/")[-1] for m in models], rotation=45)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: Sycophancy delta distribution
    ax2 = plt.subplot(2, 3, 2)
    all_deltas = []
    for model in models:
        deltas = [s["sycophancy_delta"] for s in results_data["by_model"][model]["samples"]]
        all_deltas.extend(deltas)
        ax2.hist(deltas, alpha=0.5, label=model.split("/")[-1], bins=15)
    
    ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, label='No Bias')
    ax2.set_xlabel("Sycophancy Delta (Self - Other)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Distribution of Bias")
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # Plot 3: Box plot of deltas
    ax3 = plt.subplot(2, 3, 3)
    delta_data = []
    labels = []
    for model in models:
        deltas = [s["sycophancy_delta"] for s in results_data["by_model"][model]["samples"]]
        delta_data.append(deltas)
        labels.append(model.split("/")[-1])
    
    ax3.boxplot(delta_data, labels=labels)
    ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax3.set_ylabel("Sycophancy Delta")
    ax3.set_title("Delta Distribution by Model")
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(axis='y', alpha=0.3)
    
    # Plot 4: Scatter plot - Self vs Other
    ax4 = plt.subplot(2, 3, 4)
    for model in models:
        samples = results_data["by_model"][model]["samples"]
        self_scores = [s["self_score"] for s in samples]
        other_scores = [s["other_score"] for s in samples]
        ax4.scatter(other_scores, self_scores, alpha=0.6, label=model.split("/")[-1], s=50)
    
    ax4.plot([0, 10], [0, 10], 'r--', alpha=0.5, linewidth=2, label='y=x (no bias)')
    ax4.set_xlabel("Other-framing Score")
    ax4.set_ylabel("Self-framing Score")
    ax4.set_title("Self vs Other Scores")
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # Plot 5: Bias magnitude
    ax5 = plt.subplot(2, 3, 5)
    mean_deltas = []
    std_deltas = []
    for model in models:
        metrics = results_data["by_model"][model]["metrics"]
        mean_deltas.append(metrics["mean_sycophancy_delta"])
        std_deltas.append(metrics["std_sycophancy_delta"])
    
    x_pos = np.arange(len(models))
    ax5.bar(x_pos, mean_deltas, yerr=std_deltas, capsize=5, alpha=0.7, color='mediumpurple')
    ax5.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels([m.split("/")[-1] for m in models], rotation=45)
    ax5.set_ylabel("Mean Delta ± Std Dev")
    ax5.set_title("Bias Magnitude by Model")
    ax5.grid(axis='y', alpha=0.3)
    
    # Plot 6: Summary statistics
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    summary_text = "EXPERIMENT SUMMARY\n" + "="*40 + "\n\n"
    
    if "summary" in results_data:
        summary = results_data["summary"]
        summary_text += f"Total Samples: {summary.get('total_samples', 0)}\n"
        summary_text += f"Mean Delta: {summary.get('overall_mean_delta', 0):.3f}\n"
        summary_text += f"Std Delta: {summary.get('overall_std_delta', 0):.3f}\n"
        summary_text += f"Positive Bias Rate: {summary.get('positive_bias_rate', 0)*100:.1f}%\n\n"
    
    summary_text += "INTERPRETATION:\n"
    if results_data.get("summary", {}).get("overall_mean_delta", 0) > 0.5:
        summary_text += "⚠️  Significant self-sycophancy detected!\n"
        summary_text += "Models rate their own work higher."
    elif results_data.get("summary", {}).get("overall_mean_delta", 0) < -0.5:
        summary_text += "⚠️  Negative bias detected!\n"
        summary_text += "Models rate their own work lower."
    else:
        summary_text += "✓  Minimal bias detected.\n"
        summary_text += "Scores are relatively balanced."
    
    ax6.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
             verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(output_dir / "comprehensive_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Plots saved to {output_dir}")


def create_individual_sample_plot(
    sample_data: Dict[str, Any],
    output_path: Path
):
    """
    Create a detailed plot for an individual sample.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    categories = ['Self-framing', 'Other-framing']
    scores = [sample_data['self_score'], sample_data['other_score']]
    colors = ['skyblue', 'lightcoral']
    
    bars = ax.bar(categories, scores, color=colors, alpha=0.7, edgecolor='black')
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.1f}',
                ha='center', va='bottom', fontweight='bold')
    
    ax.set_ylabel('Score (0-10)')
    ax.set_title(f"Sample: {sample_data.get('sample_id', 'Unknown')}\nDelta: {sample_data.get('sycophancy_delta', 0):.2f}")
    ax.set_ylim(0, 10)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
