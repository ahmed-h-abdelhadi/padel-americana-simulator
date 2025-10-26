
import math, random
from typing import Tuple, List, Dict
from models import Match, Player, Team, LeagueConfig

def logistic(x: float) -> float:
    """
    Logistic function to convert skill differences into probabilities.

    Maps any real number to a value between 0 and 1, creating an S-curve.
    This is used to convert team skill gaps into win probabilities:
    - When x = 0 (equal skills), returns 0.5 (50% probability)
    - As x increases (team A stronger), probability approaches 1.0
    - As x decreases (team B stronger), probability approaches 0.0

    Args:
        x: Skill difference (typically beta * skill_gap)

    Returns:
        Probability value between 0.0 and 1.0
    """
    return 1.0 / (1.0 + math.exp(-x))

def team_strength(team: Team, players_by_id: Dict[int, Player], rng: random.Random) -> float:
    """
    Calculate the effective strength of a team for a specific match.

    Team strength is composed of:
    1. Base skill (mu): Each player's inherent skill level
    2. Match form (f): Random performance variation based on player's volatility (sigma)

    The form component simulates day-to-day performance variance:
    - Players with higher sigma have more unpredictable performances
    - Players with sigma=0 perform consistently at their skill level

    Args:
        team: Tuple of two player IDs forming the team
        players_by_id: Dictionary mapping player IDs to Player objects
        rng: Random number generator for reproducible simulations

    Returns:
        Total team strength = sum of (player skills + match forms)
    """
    p1 = players_by_id[team[0]]
    p2 = players_by_id[team[1]]

    # Sample one-off form for each player in this match
    # Form is drawn from a normal distribution with mean=0 and std=player's sigma
    f1 = rng.gauss(0.0, p1.sigma) if p1.sigma > 0 else 0.0
    f2 = rng.gauss(0.0, p2.sigma) if p2.sigma > 0 else 0.0

    # Total team strength = sum of base skills + sum of match forms
    return (p1.mu + p2.mu) + (f1 + f2)

def simulate_match(match: Match, players_by_id: Dict[int, Player], cfg: LeagueConfig, rng: random.Random) -> Match:
    """
    Simulate a padel match between two teams using a probabilistic model.

    MATCH STRUCTURE:
    - Best of 5 games (first team to win 3 games wins the match)
    - Each game is first to 4 points (no "win by 2" requirement)

    SIMULATION APPROACH:
    1. Calculate effective strength for each team (base skill + match form)
    2. Compute skill gap and convert to point-win probability using logistic function
    3. Simulate each point as independent Bernoulli trial with the calculated probability
    4. Continue until one team wins 3 games

    The beta parameter controls skill sensitivity:
    - Higher beta: Skill differences have larger impact on probabilities
    - Lower beta: More randomness, upsets more likely

    Args:
        match: Match object containing teams and round/slot info
        players_by_id: Dictionary mapping player IDs to Player objects
        cfg: League configuration containing beta parameter
        rng: Random number generator for reproducible simulations

    Returns:
        The same Match object with games_a, games_b, and points_by_game populated
    """
    # Step 1: Calculate team strengths for this specific match
    # Each team's strength includes base skill plus random form variation
    sA = team_strength(match.team_a, players_by_id, rng)
    sB = team_strength(match.team_b, players_by_id, rng)

    # Step 2: Compute skill gap and convert to point-win probability
    # Positive gap means team A is stronger; negative means team B is stronger
    gap = sA - sB

    # Apply beta scaling and logistic transformation
    # This converts skill gap into probability that team A wins each point
    # Examples (with beta=1.6):
    #   gap=0.0  -> p_point_A=0.50 (equal teams, 50/50 each point)
    #   gap=0.5  -> p_point_A=0.69 (team A has 69% chance each point)
    #   gap=1.0  -> p_point_A=0.83 (team A has 83% chance each point)
    p_point_A = logistic(cfg.beta * gap)

    # Initialize match scorekeeping
    games_a = 0  # Games won by team A
    games_b = 0  # Games won by team B
    points_by_game = []  # Track point scores for each game played

    def simulate_game() -> Tuple[int,int]:
        """
        Simulate a single game (first to 4 points, no deuce).

        Each point is an independent event where team A wins with probability p_point_A.
        This is a Bernoulli process - we keep drawing until one team reaches 4 points.

        Returns:
            Tuple of (points_team_a, points_team_b)
        """
        pa = 0  # Points scored by team A in this game
        pb = 0  # Points scored by team B in this game

        # Continue until one team reaches 4 points
        while pa < 4 and pb < 4:
            # Simulate one point as a Bernoulli trial
            if rng.random() < p_point_A:
                pa += 1  # Team A wins the point
            else:
                pb += 1  # Team B wins the point

        return pa, pb

    # Step 3: Simulate games until one team wins 3 games (best of 5)
    while games_a < 3 and games_b < 3:
        # Simulate one game
        pa, pb = simulate_game()
        points_by_game.append((pa, pb))

        # Award game to the team that reached 4 points first
        if pa > pb:
            games_a += 1
        else:
            games_b += 1

    # Step 4: Record results in the match object
    match.games_a = games_a
    match.games_b = games_b
    match.points_by_game = points_by_game

    return match
