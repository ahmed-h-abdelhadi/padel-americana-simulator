# Padel Americana Tournament Simulator

A comprehensive simulation framework for evaluating scoring systems in Padel Americana tournaments through Monte Carlo analysis and probabilistic match simulation.

## Project Goal

**Evaluate and compare different scoring systems** for Padel Americana league tournaments to determine which systems best reflect true player skill in final standings.

Padel Americana is a social tournament format where players rotate partners throughout the league. The challenge: **how should we score matches to ensure the best players finish at the top of the standings?** This simulator helps answer that question through rigorous statistical analysis.

## Key Features

- **6 Scoring Systems**: GamesWon, GamesDiff, MatchesWon, HybridMatchPlusGames, MarginBased, GamesWinRatio
- **Probabilistic Match Simulation**: Skill-based gameplay with logistic probability model
- **Constraint-Based Scheduling**: Backtracking algorithm ensures valid Americana schedules
- **Monte Carlo Analysis**: Run hundreds of simulations with different random seeds
- **8 Evaluation Metrics**: Correlation, top-k accuracy, ranking quality measures
- **Player Pool Selection**: Simulate leagues where not all players attend every round
- **Flexible Configuration**: Full control over tournament structure and player attributes
- **Detailed Reports**: Comprehensive markdown reports with visualizations

## Installation

```bash
pip install matplotlib  # Only external dependency
```

## Quick Start

### Single Simulation

Run a basic tournament simulation:

```bash
python run.py
```

### Monte Carlo Analysis

Run 100 simulations to evaluate scoring rule consistency:

```bash
python run.py --monte-carlo 100
```

### Custom Configuration

```bash
python run.py --n-players 16 --courts 4 --beta 1.5 --rounds 20
```

## Simulation Approach

The simulator uses a three-component approach to evaluate scoring systems:

### 1. **Player Generation**
- Players are assigned skill levels drawn from a normal distribution
- Each player has a **mu** (base skill) and **sigma** (volatility/consistency)
- Skills remain constant throughout the league for fair comparison

### 2. **Match Simulation** (Probabilistic Model)
- Uses a logistic function to convert skill differences into win probabilities
- Each match is best-of-5 games, each game is first-to-4 points
- Point outcomes are Bernoulli trials based on team strength
- Team strength = sum of partner skills + random match form variation

### 3. **Schedule Generation** (Constraint-Based Backtracking)
- Ensures each player plays with different partners each match (Americana format)
- Respects opponent repeat limits for fairness
- Uses backtracking algorithm to find valid schedules

### 4. **Monte Carlo Analysis**
- Runs multiple simulations with different random seeds
- Aggregates metrics across runs to assess scoring system robustness
- Identifies which systems consistently rank players correctly

## Command-Line Options

### Tournament Structure

- `--n-players-pool N`: Total players in the league pool (default: 20)
- `--n-players-per-round N`: Players selected to play each round (default: 12)
- `--courts N`: Number of courts per round (default: 3)
- `--matches-per-player N`: Matches each player plays per round (default: 4)
- `--rounds N`: Total number of rounds (default: 12)
- `--opponent-limit N`: Max times players face same opponent (default: 2)

### Simulation Parameters

- `--beta FLOAT`: Skill sensitivity parameter (default: 1.2)
  - Higher values (1.5-2.0): Skills matter more, fewer upsets
  - Lower values (0.5-1.0): More randomness, more upsets
- `--seed N`: Random seed for reproducibility (default: 42)

### Player Skill Distribution

- `--mu-mean FLOAT`: Mean player skill level (default: 0.0)
- `--mu-std FLOAT`: Standard deviation of skills (default: 0.2)
- `--sigma-mean FLOAT`: Mean player volatility (default: 0.0)
- `--sigma-std FLOAT`: Standard deviation of volatility (default: 0.0)

### Monte Carlo

- `--monte-carlo N`: Number of runs (1 = single, >1 = Monte Carlo mode)

### Output

- `--output-dir PATH`: Custom output directory
- `--quiet`: Suppress progress messages

## Examples

### Compare Beta Values

Test how skill sensitivity affects outcomes:

```bash
# Low beta - more random
python run.py --monte-carlo 200 --beta 0.8 --output-dir results_beta_0.8

# High beta - more skill-based
python run.py --monte-carlo 200 --beta 2.0 --output-dir results_beta_2.0
```

### Player Pool Simulation

Simulate a league where not all players attend every round:

```bash
# 20 players in pool, 12 randomly selected each round
python run.py --n-players-pool 20 --n-players-per-round 12 --rounds 12 --monte-carlo 500
```

### Large Tournament

Simulate a bigger tournament:

```bash
python run.py --n-players-pool 24 --n-players-per-round 24 --courts 6 --rounds 15 --monte-carlo 100
```

### Add Player Volatility

Introduce performance variance:

```bash
python run.py --sigma-mean 0.1 --sigma-std 0.05 --monte-carlo 100
```

## Understanding the Metrics

The simulator computes 8 metrics to evaluate scoring rule quality:

### Correlation Metrics

- **Spearman Correlation** (0.85-0.90 typical): Rank-order correlation with true skill
- **Pearson Correlation** (0.93-0.96 typical): Linear correlation between points and skill
- **Kendall Tau** (0.70-0.75 typical): Pairwise ranking agreement (most conservative)

### Top-K Accuracy

- **Top-3 Overlap** (~0.70): How often top 3 players are correctly identified
- **Top-5 Overlap** (~0.99): How often top 5 players are correctly identified
- **Winner Accuracy** (~0.55): Probability that #1 ranked player is truly the best

### Ranking Quality

- **NDCG**: Position-weighted ranking quality (emphasizes top positions)
- **Mean Rank Error** (~1.2): Average positions players are off by

## Output Files

After running, check the output directory for:

- `report.md`: Detailed markdown report with player rankings and metrics
- `monte_carlo_report.md`: Aggregated metrics across all runs (Monte Carlo mode)
- `match_log.csv`: Complete match history
- `points_hist_*.png`: Point distribution histograms for each scoring rule

## Project Structure

```
padel_sim/
├── run.py              # Main entry point with CLI
├── models.py           # Data structures (Player, Match, Config)
├── scheduler.py        # Round robin scheduling logic
├── gameplay.py         # Match simulation engine
├── scoring.py          # Scoring rule implementations
├── metrics.py          # Evaluation metrics
├── reports.py          # Report generation
└── README.md           # This file
```

## Gameplay Simulation Details

The match simulator uses a **probabilistic model** to generate realistic outcomes based on player skills:

### Match Structure
- **Best of 5 games**: First team to win 3 games wins the match
- **First to 4 points per game**: No "win by 2" rule (simplified padel rules)
- **No deuce**: Games end immediately when a team reaches 4 points

### Probability Model

#### Step 1: Calculate Team Strengths
For each match, team strength is calculated as:
```
TeamStrength = (Player1.mu + Player2.mu) + (Form1 + Form2)
```
Where:
- **mu**: Base skill level (constant for the tournament)
- **Form**: Random match-day performance ~ Normal(0, player.sigma)

#### Step 2: Convert to Point-Win Probability
```
skill_gap = TeamA_strength - TeamB_strength
p_point_A = 1 / (1 + e^(-beta × skill_gap))
```

This logistic function ensures:
- Equal teams (gap=0) → 50% probability
- Positive gap → Team A favored
- Beta controls how much skill matters

#### Step 3: Simulate Points as Bernoulli Trials
Each point is an independent event:
- Team A wins point with probability `p_point_A`
- First to 4 points wins the game
- First to 3 games wins the match

### Example Calculation

**Setup**: Players with skills [0.3, 0.2] vs [0.1, -0.1], beta=1.6, no volatility

1. Team strengths: 0.5 vs 0.0
2. Skill gap: 0.5
3. Point probability: 1/(1 + e^(-1.6×0.5)) ≈ **0.69**
4. Team A wins each point 69% of the time
5. Game and match outcomes emerge from these point-level probabilities

This creates realistic variance where:
- Better teams usually win, but not always
- Upsets are possible but rare
- Close matches happen when skills are similar

## Scheduler Details

The scheduler solves a **constraint satisfaction problem** to create valid Americana-format schedules:

### Constraints

1. **Partnership Uniqueness**: No player plays with the same partner twice in a round
2. **Opponent Limits**: Players face each opponent at most K times (default: 2)
3. **Match Requirement**: Each player plays exactly M matches per round (default: 4)
4. **Time Slot Structure**: Matches organized into time slots with C courts playing simultaneously

### Algorithm: Backtracking with Restarts

#### Phase 1: Form Teams (Pairs)
For each time slot:
1. Select next available player (prioritize those with more matches remaining)
2. Try pairing with each potential partner
3. Skip if partnership already used in this round
4. Recursively form remaining teams
5. Backtrack if no valid solution found

#### Phase 2: Match Teams
Given 2C teams (C = courts):
1. Pick first unused team as Team A
2. Try pairing with each other unused team as Team B
3. Check opponent constraints (have these 4 players faced each other too often?)
4. Recursively match remaining teams
5. Backtrack if constraints violated

#### Phase 3: Commit Matches
- Update partnership tracking (prevent reuse)
- Update opponent counts (enforce limits)
- Decrement remaining matches for each player
- Create Match objects with round/slot/court assignments

#### Restart Mechanism
If backtracking fails (early choices led to dead end):
- Clear all bookkeeping
- Shuffle player order
- Retry from scratch (up to 200 attempts)

Different player orderings explore different paths through the solution space.

### Why This Is Hard

The scheduling problem is **NP-complete**. As players and matches increase:
- Constraint interactions become complex
- Solution space grows exponentially
- Backtracking may need many attempts

The simulator uses heuristics (player ordering, randomized partner selection) to find solutions efficiently in practice.

## Scoring Systems

The simulator evaluates 6 different scoring systems:

### 1. **GamesWon**
- **Formula**: Sum of games won
- **Example**: Win 3-1 → earn 3 points
- **Characteristics**: Rewards winning games regardless of opponent

### 2. **GamesDiff** (Games Won - Games Lost)
- **Formula**: Games won - Games lost
- **Example**: Win 3-1 → earn +2 points; Lose 1-3 → earn -2 points
- **Characteristics**: Accounts for margin of victory/defeat

### 3. **MatchesWon**
- **Formula**: Binary match wins (1 for win, 0 for loss)
- **Example**: Win 3-0 or 3-2 → both earn 1 point
- **Characteristics**: Simplest system, ignores game-level information

### 4. **HybridMatchPlusGames**
- **Formula**: 10 × match_wins + games_won
- **Example**: Win 3-1 → earn 10 + 3 = 13 points
- **Characteristics**: Emphasizes match wins but uses games as tiebreaker

### 5. **MarginBased**
- **Formula**: Points based on margin (3-0/3-1/3-2 = different points)
- **3-0**: 5 points
- **3-1**: 4 points
- **3-2**: 3 points
- **Losses**: 0 points
- **Characteristics**: Rewards dominant wins

### 6. **GamesWinRatio**
- **Formula**: games_won / (games_won + games_lost)
- **Example**: Win 3-1 → earn 3/4 = 0.75; Win 3-0 → earn 3/3 = 1.0
- **Characteristics**: Percentage-based, normalizes across different match counts

### Which System Is Best?

The **Monte Carlo analysis** reveals which system most consistently:
- Ranks players by true skill (correlation metrics)
- Identifies top players correctly (top-k accuracy)
- Produces fair standings (ranking quality)

Typical findings suggest **GamesDiff** and **HybridMatchPlusGames** perform well, balancing granularity with robustness.

## Programming API

You can also use the simulator programmatically:

```python
from run import run_simulation

# Single simulation
results, _ = run_simulation(
    n_players_pool=20,
    n_players_per_round=12,
    beta=1.6,
    n_monte_carlo_runs=1
)

# Monte Carlo
results, metrics = run_simulation(
    n_players_pool=20,
    n_players_per_round=12,
    beta=1.6,
    n_monte_carlo_runs=500
)

# Access aggregated metrics
print(metrics['GamesWon']['spearman_correlation'])
print(metrics['GamesDiff']['winner_accuracy'])
```

## Understanding Beta Parameter

The `beta` parameter controls how much player skill affects match outcomes:

- **beta = 0.5**: Very random, weak players can beat strong players often
- **beta = 1.0**: Moderate skill influence
- **beta = 1.6**: Strong skill influence (recommended, current default)
- **beta = 2.0**: Very skill-dependent, top players almost always win

Example: With skill difference of 0.6 and beta=1.6:
```
P(point win) = 1 / (1 + e^(-1.6 * 0.6)) ≈ 0.72
```

## Contributing

To add a new scoring rule:

1. Create a class in `scoring.py` inheriting from `ScoringRule`
2. Implement `name()` and `score_round()` methods
3. Add to default rules list in `run_once()`

## License

MIT License - feel free to use and modify for your tournaments!

## Citation

If you use this simulator in research, please cite:

```
Padel Americana Tournament Simulator
https://github.com/ahmed-h-abdelhadi/padel-americana-simulator
```