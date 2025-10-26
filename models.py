
from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Optional

PlayerId = int
Team = Tuple[PlayerId, PlayerId]

@dataclass(frozen=True)
class Player:
    id: PlayerId
    name: str
    mu: float = 0.0
    sigma: float = 0.0

@dataclass
class Match:
    round_idx: int
    slot_idx: int
    court_idx: int
    team_a: Team
    team_b: Team
    games_a: int = 0
    games_b: int = 0
    # optional detailed points by game for future extensions
    points_by_game: Optional[List[Tuple[int,int]]] = None

@dataclass
class RoundSchedule:
    round_idx: int
    matches: List[Match]

@dataclass
class LeagueConfig:
    players: List[Player]
    courts_per_round: int = 3
    players_per_round: int = 12
    matches_per_player_per_round: int = 4
    rounds_in_league: int = 12
    beta: float = 1.2
    rng_seed: Optional[int] = 42
    opponent_repeat_limit: int = 2

    def validate(self):
        assert self.players_per_round == self.courts_per_round * 4, "players_per_round must equal courts * 4"
        assert self.players_per_round <= len(self.players), "players_per_round cannot exceed total players"
        mpr = self.players_per_round * self.matches_per_player_per_round
        assert mpr % 4 == 0, "players*matches_per_player must be divisible by 4"
        matches_per_round = mpr // 4
        assert matches_per_round % self.courts_per_round == 0, "matches_per_round must divide by courts"
        return matches_per_round, matches_per_round // self.courts_per_round  # matches_per_round, slots

@dataclass
class LeagueRun:
    config: LeagueConfig
    round_schedules: List[RoundSchedule] = field(default_factory=list)
    match_log: List[Match] = field(default_factory=list)
