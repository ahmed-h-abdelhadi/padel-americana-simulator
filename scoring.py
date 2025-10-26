
from collections import defaultdict
from typing import Dict, List
from models import Match

class ScoringRule:
    def name(self) -> str:
        raise NotImplementedError
    def score_round(self, matches: List[Match]) -> Dict[int, float]:
        raise NotImplementedError

# 1) Games Won (raw total)
class GamesWon(ScoringRule):
    def name(self) -> str:
        return "GamesWon"
    def score_round(self, matches: List[Match]) -> Dict[int, float]:
        pts = defaultdict(float)
        for m in matches:
            for p in m.team_a: pts[p] += m.games_a
            for p in m.team_b: pts[p] += m.games_b
        return pts

# 2) Games Won - Games Lost (differential)
class GamesDiff(ScoringRule):
    def name(self) -> str:
        return "GamesWonMinusLost"
    def score_round(self, matches: List[Match]) -> Dict[int, float]:
        pts = defaultdict(float)
        for m in matches:
            for p in m.team_a: pts[p] += (m.games_a - m.games_b)
            for p in m.team_b: pts[p] += (m.games_b - m.games_a)
        return pts

# 3) Matches Won (binary)
class MatchesWon(ScoringRule):
    def name(self) -> str:
        return "MatchesWon"
    def score_round(self, matches: List[Match]) -> Dict[int, float]:
        pts = defaultdict(float)
        for m in matches:
            a_win = 1.0 if m.games_a > m.games_b else 0.0
            b_win = 1.0 - a_win
            for p in m.team_a: pts[p] += a_win
            for p in m.team_b: pts[p] += b_win
        return pts

# 4) Hybrid: 3 * match wins + 1 * games won
class HybridMatchPlusGames(ScoringRule):
    def __init__(self, match_win_points: float = 3.0, game_win_points: float = 1.0):
        self.match_win_points = match_win_points
        self.game_win_points = game_win_points
    def name(self) -> str:
        return f"Hybrid_{self.match_win_points}xMatchWin_{self.game_win_points}xGameWin"
    def score_round(self, matches: List[Match]) -> Dict[int, float]:
        pts = defaultdict(float)
        for m in matches:
            a_win = 1.0 if m.games_a > m.games_b else 0.0
            b_win = 1.0 - a_win
            # match win points
            for p in m.team_a: pts[p] += self.match_win_points * a_win
            for p in m.team_b: pts[p] += self.match_win_points * b_win
            # game win points
            for p in m.team_a: pts[p] += self.game_win_points * m.games_a
            for p in m.team_b: pts[p] += self.game_win_points * m.games_b
        return pts

# 5) Margin-Based small integer scheme
# Example policy:
#   win by 1 game  -> +2
#   win by 2+      -> +3
#   lose by 1      -> +1
#   lose by 2+     -> +0
class MarginBased(ScoringRule):
    def __init__(self, close_win=2.0, big_win=3.0, close_loss=1.0, big_loss=0.0):
        self.close_win = close_win
        self.big_win = big_win
        self.close_loss = close_loss
        self.big_loss = big_loss
    def name(self) -> str:
        return "MarginBased"
    def score_round(self, matches: List[Match]) -> Dict[int, float]:
        pts = defaultdict(float)
        for m in matches:
            margin = abs(m.games_a - m.games_b)
            if m.games_a > m.games_b:
                a_pts = self.big_win if margin >= 2 else self.close_win
                b_pts = self.big_loss if margin >= 2 else self.close_loss
            else:
                b_pts = self.big_win if margin >= 2 else self.close_win
                a_pts = self.big_loss if margin >= 2 else self.close_loss
            for p in m.team_a: pts[p] += a_pts
            for p in m.team_b: pts[p] += b_pts
        return pts

# 6) Percentage of Games Won (normalized per player)
# score = total_games_won / total_games_played
# If a player did not play in a round slot, they simply have no denominator impact that round.
class GamesWinRatio(ScoringRule):
    def name(self) -> str:
        return "GamesWinRatio"
    def score_round(self, matches: List[Match]) -> Dict[int, float]:
        won = defaultdict(float)
        total = defaultdict(float)
        for m in matches:
            a_total = m.games_a + m.games_b
            for p in m.team_a:
                won[p] += m.games_a
                total[p] += a_total
            for p in m.team_b:
                won[p] += m.games_b
                total[p] += a_total
        pts = {}
        for p in set(list(won.keys()) + list(total.keys())):
            pts[p] = (won[p] / total[p]) if total[p] > 0 else 0.0
        return pts


class ScoringEngine:
    def __init__(self, rules):
        self.rules = rules

    def score_all(self, match_log: List[Match], rounds_count: int):
        by_round = [[] for _ in range(rounds_count)]
        for m in match_log:
            by_round[m.round_idx].append(m)

        standings = {r.name(): defaultdict(float) for r in self.rules}
        history = {r.name(): [] for r in self.rules}

        for r_idx in range(rounds_count):
            round_matches = by_round[r_idx]
            for rule in self.rules:
                delta = rule.score_round(round_matches)
                # zero deltas for non-playing players are implicit
                for pid, pts in delta.items():
                    standings[rule.name()][pid] += pts
                history[rule.name()].append(dict(standings[rule.name()]))
        return history
