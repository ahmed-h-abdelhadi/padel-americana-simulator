
import os
import statistics
from typing import Dict, List
from collections import defaultdict
import matplotlib.pyplot as plt
from models import LeagueConfig, Player, Match

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def standings_table(history_for_rule: List[dict]) -> dict:
    # return last cumulative table
    return history_for_rule[-1]

def write_monte_carlo_report(out_dir: str, cfg: LeagueConfig, n_runs: int, aggregated_metrics: Dict[str, Dict[str, List[float]]]):
    """
    Write a summary report of Monte Carlo results.
    Organizes results by metric (not by scoring rule) to facilitate comparison.
    """
    ensure_dir(out_dir)
    md_path = os.path.join(out_dir, "monte_carlo_report.md")
    with open(md_path, "w") as f:
        f.write("# Monte Carlo Simulation Report\n\n")
        f.write(f"**Number of runs:** {n_runs}\n\n")

        f.write("## Configuration\n")
        f.write(f"- courts_per_round: {cfg.courts_per_round}\n")
        f.write(f"- players_per_round: {cfg.players_per_round}\n")
        f.write(f"- matches_per_player_per_round: {cfg.matches_per_player_per_round}\n")
        f.write(f"- rounds_in_league: {cfg.rounds_in_league}\n")
        f.write(f"- beta: {cfg.beta}\n")
        f.write(f"- base_rng_seed: {cfg.rng_seed}\n")
        f.write(f"- opponent_repeat_limit: {cfg.opponent_repeat_limit}\n\n")

        # Get all scoring rules
        scoring_rules = sorted(aggregated_metrics.keys())

        # Get all metrics (assuming all rules have same metrics)
        all_metrics = set()
        for rule_metrics in aggregated_metrics.values():
            all_metrics.update(rule_metrics.keys())

        # Define metric categories and properties
        metric_info = {
            # Correlation metrics (higher is better)
            "spearman_correlation": {"category": "Correlation Metrics", "higher_is_better": True, "description": "Rank-order correlation with true skill"},
            "pearson_correlation": {"category": "Correlation Metrics", "higher_is_better": True, "description": "Linear correlation between points and skill"},
            "kendall_tau": {"category": "Correlation Metrics", "higher_is_better": True, "description": "Pairwise ranking agreement"},

            # Top-K metrics (higher is better)
            "top_3_overlap": {"category": "Top-K Accuracy", "higher_is_better": True, "description": "Fraction of top 3 correctly identified"},
            "top_5_overlap": {"category": "Top-K Accuracy", "higher_is_better": True, "description": "Fraction of top 5 correctly identified"},
            "winner_accuracy": {"category": "Top-K Accuracy", "higher_is_better": True, "description": "Probability #1 is truly the best"},

            # Ranking quality (mixed)
            "ndcg": {"category": "Ranking Quality", "higher_is_better": True, "description": "Position-weighted ranking quality"},
            "mean_rank_error": {"category": "Ranking Quality", "higher_is_better": False, "description": "Average position error (lower is better)"},
        }

        # Group metrics by category
        metrics_by_category = {}
        for metric_name in sorted(all_metrics):
            info = metric_info.get(metric_name, {"category": "Other Metrics", "higher_is_better": True, "description": ""})
            category = info["category"]
            if category not in metrics_by_category:
                metrics_by_category[category] = []
            metrics_by_category[category].append(metric_name)

        # Write comparison tables organized by metric
        f.write("## Scoring System Comparison\n\n")
        f.write("*Tables show mean values across all Monte Carlo runs. Scoring systems are ranked by performance for each metric.*\n\n")

        # Iterate through categories
        for category in ["Correlation Metrics", "Top-K Accuracy", "Ranking Quality", "Other Metrics"]:
            if category not in metrics_by_category:
                continue

            f.write(f"### {category}\n\n")

            for metric_name in metrics_by_category[category]:
                info = metric_info.get(metric_name, {"higher_is_better": True, "description": ""})
                higher_is_better = info["higher_is_better"]
                description = info["description"]

                # Calculate mean for each scoring rule
                rule_means = {}
                rule_stats = {}
                for rule_name in scoring_rules:
                    if metric_name in aggregated_metrics[rule_name]:
                        values = aggregated_metrics[rule_name][metric_name]
                        mean_val = statistics.mean(values)
                        std_val = statistics.stdev(values) if len(values) > 1 else 0.0
                        rule_means[rule_name] = mean_val
                        rule_stats[rule_name] = {
                            'mean': mean_val,
                            'std': std_val,
                            'min': min(values),
                            'max': max(values)
                        }

                # Sort by performance
                sorted_rules = sorted(rule_means.items(), key=lambda x: x[1], reverse=higher_is_better)

                # Write metric header
                display_name = metric_name.replace("_", " ").title()
                better_label = "Higher is better" if higher_is_better else "Lower is better"
                f.write(f"**{display_name}** *({better_label})*\n")
                if description:
                    f.write(f"*{description}*\n")
                f.write("\n")

                # Write table
                f.write("| Rank | Scoring System | Mean | Std Dev | Min | Max |\n")
                f.write("|---:|---|---:|---:|---:|---:|\n")

                for rank, (rule_name, mean_val) in enumerate(sorted_rules, 1):
                    stats = rule_stats[rule_name]
                    f.write(f"| {rank} | {rule_name} | {stats['mean']:.4f} | {stats['std']:.4f} | {stats['min']:.4f} | {stats['max']:.4f} |\n")

                f.write("\n")

def plot_skill_vs_points_boxplot(
    out_dir: str,
    players: List[Player],
    all_runs: List[tuple],
    aggregated_metrics: Dict[str, Dict[str, List[float]]]
):
    """
    Generate box plots showing points distribution vs true skill ranking.
    Players sorted by skill (x-axis), box plots show point distribution across Monte Carlo runs (y-axis).

    Args:
        out_dir: Output directory for plots
        players: List of players with their true skills (mu)
        all_runs: List of (run, history_by_rule) tuples from Monte Carlo
        aggregated_metrics: Metrics including Spearman correlation for annotations
    """
    ensure_dir(out_dir)

    # Sort players by true skill (highest first)
    sorted_players = sorted(players, key=lambda p: p.mu, reverse=True)
    player_ids = [p.id for p in sorted_players]
    player_labels = [p.name for p in sorted_players]

    # Get all scoring rules
    if len(all_runs) == 0:
        return

    first_run, first_history = all_runs[0]
    scoring_rules = list(first_history.keys())

    # For each scoring rule, create a box plot
    for rule_name in scoring_rules:
        # Collect points for each player across all Monte Carlo runs
        points_by_player = {pid: [] for pid in player_ids}

        for run, history_by_rule in all_runs:
            if rule_name in history_by_rule:
                final_standings = history_by_rule[rule_name][-1]
                for pid in player_ids:
                    if pid in final_standings:
                        points_by_player[pid].append(final_standings[pid])

        # Prepare data for box plot (ordered by skill)
        points_data = [points_by_player[pid] for pid in player_ids]

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))

        # Create box plot
        bp = ax.boxplot(points_data, labels=player_labels, patch_artist=True)

        # Color boxes
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)

        # Styling
        ax.set_xlabel('Players (sorted by true skill: highest to lowest)', fontsize=11)
        ax.set_ylabel('Points', fontsize=11)
        ax.set_title(f'Points Distribution vs True Skill - {rule_name}', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        # Add Spearman correlation as annotation
        if rule_name in aggregated_metrics and 'spearman_correlation' in aggregated_metrics[rule_name]:
            spearman_values = aggregated_metrics[rule_name]['spearman_correlation']
            mean_spearman = statistics.mean(spearman_values)
            std_spearman = statistics.stdev(spearman_values) if len(spearman_values) > 1 else 0.0

            ax.text(0.02, 0.98, f'Spearman ρ: {mean_spearman:.3f} ± {std_spearman:.3f}',
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # Rotate x-axis labels if needed
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        # Save plot
        plt.savefig(os.path.join(out_dir, f"skill_vs_points_{rule_name}.png"), dpi=150)
        plt.close()

def plot_points_hist(out_dir: str, history_by_rule: Dict[str, List[dict]]):
    ensure_dir(out_dir)
    for rule_name, hist in history_by_rule.items():
        final = hist[-1]
        values = list(final.values())
        plt.figure()
        plt.hist(values, bins=10)
        plt.title(f"Distribution of final points - {rule_name}")
        plt.xlabel("Points")
        plt.ylabel("Count of players")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"points_hist_{rule_name}.png"))
        plt.close()
