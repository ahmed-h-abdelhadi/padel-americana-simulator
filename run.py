
import random, os, csv, argparse
from typing import List, Tuple, Dict, Optional
from models import Player, LeagueConfig, LeagueRun, Match
from scheduler import build_round_schedule
from gameplay import simulate_match
from scoring import ScoringEngine, GamesWon, GamesDiff, MatchesWon, HybridMatchPlusGames, MarginBased, GamesWinRatio
from reports import write_monte_carlo_report, plot_points_hist, plot_skill_vs_points_boxplot

def default_players(
    n: int,
    mu_mean: float = 0.0,
    mu_std: float = 0.2,
    sigma_mean: float = 0.0, #0.1,
    sigma_std: float = 0.0, #0.05,
    rng_seed: int = 65
) -> List[Player]:
    rng = random.Random(rng_seed)
    players = []
    for i in range(n):
        mu = rng.gauss(mu_mean, mu_std)          # random skill
        sigma = max(0.0, rng.gauss(sigma_mean, sigma_std))  # random volatility, clipped at 0
        players.append(Player(id=i+1, name=f"P{i+1}", mu=mu, sigma=sigma))
    return players

def run_once(cfg: LeagueConfig, rules=None, out_dir=None) -> Tuple[LeagueRun, Dict[str, List[dict]]]:
    # Validate config and derive matches_per_round and slots per round
    cfg.validate()
    rng = random.Random(cfg.rng_seed)

    # Create player lookup for all players in the pool
    players_by_id = {pl.id: pl for pl in cfg.players}

    # Build schedules for each round with randomly selected players
    round_schedules = []
    for r in range(cfg.rounds_in_league):
        # Randomly select players_per_round players from the pool for this round
        selected_players = rng.sample(cfg.players, cfg.players_per_round)
        player_ids = [pl.id for pl in selected_players]

        sched = build_round_schedule(r, player_ids, cfg, rng)
        round_schedules.append(sched)

    # Simulate all matches
    match_log: List[Match] = []
    for sched in round_schedules:
        for m in sched.matches:
            match_log.append(simulate_match(m, players_by_id, cfg, rng))

    # Score using all rules on the same match log
    if rules is None:
        rules = [GamesWon(), GamesDiff(), MatchesWon(), HybridMatchPlusGames(), MarginBased(), GamesWinRatio()]
    engine = ScoringEngine(rules)
    history_by_rule = engine.score_all(match_log, cfg.rounds_in_league)

    # Optional outputs
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        # Write match log CSV
        with open(os.path.join(out_dir, "match_log.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["round","slot","court","team_a","team_b","games_a","games_b"])
            for m in match_log:
                w.writerow([m.round_idx, m.slot_idx, m.court_idx,
                            f"{m.team_a[0]}-{m.team_a[1]}",
                            f"{m.team_b[0]}-{m.team_b[1]}",
                            m.games_a, m.games_b])
        # Plots only (no individual simulation report for single runs)
        plot_points_hist(out_dir, history_by_rule)

    run = LeagueRun(config=cfg, round_schedules=round_schedules, match_log=match_log)
    return run, history_by_rule

def run_monte_carlo(
    base_cfg: LeagueConfig,
    n_runs: int,
    rules=None,
    out_dir=None,
    verbose: bool = True
) -> Tuple[List[Tuple[LeagueRun, Dict[str, List[dict]]]], Dict[str, Dict[str, List[float]]]]:
    """
    Run Monte Carlo simulations with different random seeds.

    Args:
        base_cfg: Base configuration (rng_seed will be varied)
        n_runs: Number of Monte Carlo runs
        rules: Scoring rules to use
        out_dir: Output directory for aggregated results
        verbose: Print progress messages

    Returns:
        - List of (run, history_by_rule) tuples for each simulation
        - Aggregated metrics by rule: {rule_name: {metric_name: [values]}}
    """
    from metrics import compute_basic_metrics

    all_runs = []
    aggregated_metrics = {}

    for i in range(n_runs):
        if verbose:
            print(f"Running simulation {i+1}/{n_runs}...")

        # Create config with different seed for each run
        cfg = LeagueConfig(
            players=base_cfg.players,
            courts_per_round=base_cfg.courts_per_round,
            players_per_round=base_cfg.players_per_round,
            matches_per_player_per_round=base_cfg.matches_per_player_per_round,
            rounds_in_league=base_cfg.rounds_in_league,
            beta=base_cfg.beta,
            rng_seed=base_cfg.rng_seed + i if base_cfg.rng_seed is not None else None,
            opponent_repeat_limit=base_cfg.opponent_repeat_limit
        )

        # Run simulation without writing individual reports
        run, history_by_rule = run_once(cfg, rules=rules, out_dir=None)
        all_runs.append((run, history_by_rule))

        # Collect metrics from all players who participated in matches
        # Extract unique player IDs from match log
        participated_player_ids = set()
        for match in run.match_log:
            participated_player_ids.add(match.team_a[0])
            participated_player_ids.add(match.team_a[1])
            participated_player_ids.add(match.team_b[0])
            participated_player_ids.add(match.team_b[1])

        # Get player objects for those who participated
        players = [pl for pl in cfg.players if pl.id in participated_player_ids]

        for rule_name, hist in history_by_rule.items():
            if rule_name not in aggregated_metrics:
                aggregated_metrics[rule_name] = {}

            final = hist[-1]
            metrics = compute_basic_metrics(final, players)

            for metric_name, value in metrics.items():
                if metric_name not in aggregated_metrics[rule_name]:
                    aggregated_metrics[rule_name][metric_name] = []
                aggregated_metrics[rule_name][metric_name].append(value)

    # Write aggregated report and plots if output directory specified
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        write_monte_carlo_report(out_dir, base_cfg, n_runs, aggregated_metrics)

        # Generate box plots showing skill vs points distribution
        # Use all players from the pool for visualization
        plot_skill_vs_points_boxplot(out_dir, base_cfg.players, all_runs, aggregated_metrics)

    if verbose:
        print(f"Completed {n_runs} Monte Carlo runs!")

    return all_runs, aggregated_metrics

def run_simulation(
    n_players_pool: int = 12,
    n_players_per_round: int = 12,
    courts_per_round: int = 3,
    matches_per_player_per_round: int = 4,
    rounds_in_league: int = 12,
    beta: float = 1.2,
    rng_seed: int = 42,
    opponent_repeat_limit: int = 2,
    mu_mean: float = 0.0,
    mu_std: float = 0.2,
    sigma_mean: float = 0.0,
    sigma_std: float = 0.0,
    n_monte_carlo_runs: int = 1,
    out_dir: Optional[str] = None,
    verbose: bool = True
) -> Tuple[List[Tuple[LeagueRun, Dict[str, List[dict]]]], Optional[Dict[str, Dict[str, List[float]]]]]:
    """
    Unified simulation runner that handles both single runs and Monte Carlo simulations.

    Args:
        n_players_pool: Total number of players in the league pool
        n_players_per_round: Number of players selected to play each round
        courts_per_round: Number of courts available per round
        matches_per_player_per_round: Matches each player plays per round
        rounds_in_league: Total number of rounds
        beta: Skill sensitivity parameter (higher = more skill-dependent)
        rng_seed: Random seed for reproducibility
        opponent_repeat_limit: Max times players can face same opponent
        mu_mean: Mean player skill
        mu_std: Standard deviation of player skills
        sigma_mean: Mean player volatility
        sigma_std: Standard deviation of player volatility
        n_monte_carlo_runs: Number of Monte Carlo runs (1 = single simulation)
        out_dir: Output directory for reports (None = no output)
        verbose: Print progress messages

    Returns:
        - List of (run, history_by_rule) tuples
        - Aggregated metrics (only if n_monte_carlo_runs > 1, otherwise None)
    """
    # Generate players from the pool
    players = default_players(
        n=n_players_pool,
        mu_mean=mu_mean,
        mu_std=mu_std,
        sigma_mean=sigma_mean,
        sigma_std=sigma_std,
        rng_seed=rng_seed
    )

    # Create base configuration
    base_cfg = LeagueConfig(
        players=players,
        courts_per_round=courts_per_round,
        players_per_round=n_players_per_round,
        matches_per_player_per_round=matches_per_player_per_round,
        rounds_in_league=rounds_in_league,
        beta=beta,
        rng_seed=rng_seed,
        opponent_repeat_limit=opponent_repeat_limit
    )

    # Determine output directory
    if out_dir is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if n_monte_carlo_runs > 1:
            out_dir = os.path.join(current_dir, "padel_sim_output_mc")
        else:
            out_dir = os.path.join(current_dir, "padel_sim_output")

    # Run single simulation or Monte Carlo
    if n_monte_carlo_runs == 1:
        if verbose:
            print("Running single simulation...")
        run, history = run_once(base_cfg, out_dir=out_dir)
        if verbose:
            print(f"Simulation complete! Results saved to {out_dir}/")
        return [(run, history)], None
    else:
        if verbose:
            print(f"Running Monte Carlo simulation with {n_monte_carlo_runs} runs...")
        all_runs, aggregated_metrics = run_monte_carlo(
            base_cfg,
            n_runs=n_monte_carlo_runs,
            out_dir=out_dir,
            verbose=verbose
        )
        if verbose:
            print(f"Monte Carlo simulation complete! Results saved to {out_dir}/")
        return all_runs, aggregated_metrics


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Padel Americana Tournament Simulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Tournament structure
    parser.add_argument(
        "--n-players-pool", type=int, default=20,
        help="Total number of players in the league pool"
    )
    parser.add_argument(
        "--n-players-per-round", type=int, default=12,
        help="Number of players selected to play each round"
    )
    parser.add_argument(
        "--courts", type=int, default=3,
        help="Number of courts per round"
    )
    parser.add_argument(
        "--matches-per-player", type=int, default=4,
        help="Matches each player plays per round"
    )
    parser.add_argument(
        "--rounds", type=int, default=12,
        help="Total number of rounds in the league"
    )
    parser.add_argument(
        "--opponent-limit", type=int, default=2,
        help="Maximum times players can face same opponent"
    )

    # Simulation parameters
    parser.add_argument(
        "--beta", type=float, default=1.6,
        help="Skill sensitivity parameter (higher = more skill-dependent outcomes)"
    )
    parser.add_argument(
        "--seed", type=int, default=54,
        help="Random seed for reproducibility"
    )

    # Player skill distribution
    parser.add_argument(
        "--mu-mean", type=float, default=0.0,
        help="Mean player skill level"
    )
    parser.add_argument(
        "--mu-std", type=float, default=0.2,
        help="Standard deviation of player skill levels"
    )
    parser.add_argument(
        "--sigma-mean", type=float, default=0.0,
        help="Mean player volatility (performance variance)"
    )
    parser.add_argument(
        "--sigma-std", type=float, default=0.0,
        help="Standard deviation of player volatility"
    )

    # Monte Carlo
    parser.add_argument(
        "--monte-carlo", type=int, default=500, metavar="N",
        help="Number of Monte Carlo runs (1 = single simulation, >1 = Monte Carlo mode)"
    )

    # Output
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for results (default: auto-generated)"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress progress messages"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Run simulation with parsed arguments
    results, metrics = run_simulation(
        n_players_pool=args.n_players_pool,
        n_players_per_round=args.n_players_per_round,
        courts_per_round=args.courts,
        matches_per_player_per_round=args.matches_per_player,
        rounds_in_league=args.rounds,
        beta=args.beta,
        rng_seed=args.seed,
        opponent_repeat_limit=args.opponent_limit,
        mu_mean=args.mu_mean,
        mu_std=args.mu_std,
        sigma_mean=args.sigma_mean,
        sigma_std=args.sigma_std,
        n_monte_carlo_runs=args.monte_carlo,
        out_dir=args.output_dir,
        verbose=not args.quiet
    )