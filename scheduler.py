"""
Round Scheduler for Padel Americana Format

This module implements a constraint-based scheduler for padel tournaments using
the Americana format, where:
- Players rotate partners throughout the tournament
- Constraints on partner repeats (same partner each round) and opponent limits exist
- Matches are organized into time slots with multiple courts per slot

The scheduler uses backtracking algorithms to find valid schedules that satisfy
all constraints while ensuring fairness and variety in matchups.
"""

import random
from typing import List, Tuple, Dict, Set
from collections import defaultdict, Counter
from itertools import combinations
from models import Player, Match, RoundSchedule, LeagueConfig, Team

def _sorted_team(a: int, b: int) -> Team:
    """
    Create a canonical team representation with players in sorted order.

    Teams are represented as tuples (player1_id, player2_id) where player1_id < player2_id.
    This canonical form ensures we can detect duplicate partnerships regardless of order.

    Example:
        _sorted_team(5, 3) -> (3, 5)
        _sorted_team(3, 5) -> (3, 5)

    Args:
        a: First player ID
        b: Second player ID

    Returns:
        Team tuple with IDs in ascending order
    """
    return (a, b) if a < b else (b, a)

def build_round_schedule(round_idx: int, player_ids: List[int], cfg: LeagueConfig, rng: random.Random) -> RoundSchedule:
    """
    Build a complete match schedule for one round of the tournament.

    SCHEDULING PROBLEM:
    Given N players who each need to play M matches in the round, create a schedule where:
    1. Matches are organized into time slots (all courts play simultaneously)
    2. Each player plays with different partners within the round (Americana rotation)
    3. Players face opponents at most K times (opponent_repeat_limit)
    4. Each player plays exactly M matches total

    ALGORITHM APPROACH:
    - Uses backtracking to find valid assignments
    - Processes one time slot at a time
    - For each slot:
        1. Form teams (pairs of players) ensuring no repeated partnerships
        2. Match teams against each other respecting opponent limits
    - If scheduling fails, restart with shuffled player order (up to max_restarts attempts)

    CONSTRAINTS:
    - No player plays same partner twice in a round
    - Opponent facing frequency respects opponent_repeat_limit
    - All players must play exactly matches_per_player_per_round matches

    Args:
        round_idx: Index of this round in the league
        player_ids: List of player IDs participating in this round
        cfg: League configuration with courts, matches per player, opponent limits
        rng: Random number generator for reproducible scheduling

    Returns:
        RoundSchedule containing all matches organized by slot and court

    Raises:
        RuntimeError: If no valid schedule found after max_restarts attempts
    """
    # Extract configuration parameters
    courts = cfg.courts_per_round  # Number of courts available per time slot
    players = player_ids  # Active players for this round
    P = len(players)  # Total number of players
    mpp = cfg.matches_per_player_per_round  # Matches each player must play
    opp_limit = cfg.opponent_repeat_limit  # Max times two players can oppose each other

    # Calculate schedule structure
    # Total matches needed: (Players × Matches per player) / 4 players per match
    matches_per_round = (P * mpp) // 4
    # Time slots needed: Total matches / Courts per slot
    slots = matches_per_round // courts

    # Bookkeeping data structures to track constraints across the round
    partner_used: Set[Tuple[int,int]] = set()  # Partnerships already used (no repeats)
    opp_counts: Dict[int, Counter] = defaultdict(Counter)  # Count of times each pair has faced
    remaining = {p: mpp for p in players}  # Matches remaining for each player

    matches: List[Match] = []  # Accumulated match list

    def schedule_slot(slot_idx: int) -> bool:
        """
        Schedule all matches for one time slot using backtracking.

        SLOT STRUCTURE:
        A slot contains 'courts' simultaneous matches, requiring 4*courts players total.
        Example with 3 courts:
            Court 0: Team(P1,P2) vs Team(P3,P4)
            Court 1: Team(P5,P6) vs Team(P7,P8)
            Court 2: Team(P9,P10) vs Team(P11,P12)

        TWO-PHASE APPROACH:
        Phase 1: Form teams (2*courts pairs) ensuring no repeated partnerships
        Phase 2: Match pairs against each other respecting opponent limits

        Args:
            slot_idx: Index of this time slot in the round

        Returns:
            True if slot successfully scheduled, False if constraints cannot be satisfied
        """
        # Get players who still need more matches
        available = [p for p in players if remaining[p] > 0]

        # Need exactly 4*courts players for this slot (2 teams per court)
        if len(available) < courts * 4:
            return False

        # Phase 1: Form teams (pairs of players)
        slot_pairs: List[Team] = []  # Will contain 2*courts teams
        used_in_slot: Set[int] = set()  # Players already assigned to teams in this slot

        # Sort players: prioritize those with more matches remaining
        # This heuristic helps ensure all players complete their required matches
        avail_sorted = sorted(available, key=lambda p: (remaining[p], p))

        def backtrack_pairs() -> bool:
            """
            Recursively build teams for this slot using backtracking.

            GOAL: Create 2*courts teams (pairs) where no partnership has been used before.

            ALGORITHM:
            1. Base case: If we have enough teams (2 per court), success!
            2. Pick next available player (not yet in a team this slot)
            3. Try pairing with each available partner:
                - Skip if this partnership was already used in the round
                - Recursively try to form remaining teams
                - Backtrack if no solution found
            4. Undo assignments if all options exhausted

            Returns:
                True if all teams formed successfully, False if no valid assignment exists
            """
            # Base case: Have we formed all needed teams?
            if len(slot_pairs) == courts * 2:
                return True  # Success! Ready for Phase 2 (match pairing)

            # Pick next player who hasn't been assigned to a team yet
            p = next((x for x in avail_sorted if x not in used_in_slot), None)
            if p is None:
                return False  # No players left but not enough teams

            used_in_slot.add(p)  # Tentatively assign player p

            # Try all possible partners for player p
            partners = [q for q in avail_sorted if q != p and q not in used_in_slot]
            rng.shuffle(partners)  # Randomize to create diverse matchups

            for q in partners:
                team = _sorted_team(p, q)

                # Check partnership constraint: no repeated partnerships in this round
                if team in partner_used:
                    continue  # This pair already played together, skip

                # Try this partnership
                used_in_slot.add(q)
                slot_pairs.append(team)

                # Recursively try to form remaining teams
                if backtrack_pairs():
                    return True  # Found valid assignment!

                # Backtrack: undo this partnership and try next option
                slot_pairs.pop()
                used_in_slot.remove(q)

            # No valid partner found for player p, backtrack further
            used_in_slot.remove(p)
            return False

        # Execute Phase 1: Form teams
        ok = backtrack_pairs()
        if not ok:
            return False  # Cannot form valid teams for this slot

        # Phase 2: Pair teams into matches respecting opponent limits
        # We now have 2*courts teams and need to create 'courts' matches
        pair_indices = list(range(len(slot_pairs)))

        assigned_matches: List[Tuple[Team, Team]] = []  # Will contain 'courts' matches
        used_pair_idx: Set[int] = set()  # Track which teams have been assigned to matches

        def ok_to_face(team1: Team, team2: Team) -> bool:
            """
            Check if two teams can face each other without violating opponent limits.

            Each player on team1 must not have faced each player on team2 more than
            opp_limit times so far in this round.

            Args:
                team1: First team (pair of player IDs)
                team2: Second team (pair of player IDs)

            Returns:
                True if all players can face each other within limits, False otherwise
            """
            # Check all 4 pairwise opponent relationships
            for x in team1:
                for y in team2:
                    # Has this pair already opposed each other too many times?
                    if opp_counts[x][y] >= opp_limit:
                        return False  # Opponent limit violated
            return True  # All opponent constraints satisfied

        def backtrack_match_pairing() -> bool:
            """
            Recursively pair teams into matches using backtracking.

            GOAL: Create 'courts' matches by pairing the 2*courts teams together,
            respecting opponent frequency limits.

            ALGORITHM:
            1. Base case: If we have 'courts' matches, success!
            2. Pick first unused team
            3. Try pairing with each other unused team:
                - Skip if opponent limits would be violated
                - Recursively try to form remaining matches
                - Backtrack if no solution found
            4. Undo assignments if all options exhausted

            Returns:
                True if all matches formed successfully, False if no valid pairing exists
            """
            # Base case: Have we formed all needed matches?
            if len(assigned_matches) == courts:
                return True  # Success! Slot is fully scheduled

            # Pick first unused team as teamA
            i = next((k for k in pair_indices if k not in used_pair_idx), None)
            if i is None:
                return False  # No teams left (shouldn't happen)

            used_pair_idx.add(i)
            teamA = slot_pairs[i]

            # Try pairing teamA with each other unused team
            for j in pair_indices:
                if j == i or j in used_pair_idx:
                    continue  # Skip if same team or already used

                teamB = slot_pairs[j]

                # Check opponent constraint: can these teams face each other?
                if ok_to_face(teamA, teamB):
                    # Try this match
                    used_pair_idx.add(j)
                    assigned_matches.append((teamA, teamB))

                    # Recursively try to form remaining matches
                    if backtrack_match_pairing():
                        return True  # Found valid pairing!

                    # Backtrack: undo this match and try next option
                    assigned_matches.pop()
                    used_pair_idx.remove(j)

            # No valid opponent found for teamA, backtrack further
            used_pair_idx.remove(i)
            return False

        # Execute Phase 2: Pair teams into matches
        ok2 = backtrack_match_pairing()
        if not ok2:
            return False  # Cannot create valid matches respecting opponent limits

        # Phase 3: Commit the slot by updating bookkeeping and creating Match objects
        for court_idx, (tA, tB) in enumerate(assigned_matches):
            # Update partnership tracking (these partnerships cannot be reused)
            partner_used.add(tA)
            partner_used.add(tB)

            # Update match counts and opponent tracking for all 4 players
            for x in tA:
                remaining[x] -= 1  # Player x has one fewer match to play
                for y in tB:
                    # Player x and player y just faced each other
                    opp_counts[x][y] += 1
                    opp_counts[y][x] += 1

            for x in tB:
                remaining[x] -= 1  # Player x has one fewer match to play

            # Create the Match object for this court
            match = Match(round_idx=round_idx, slot_idx=slot_idx, court_idx=court_idx,
                          team_a=tA, team_b=tB)
            matches.append(match)

        return True  # Slot successfully scheduled!

    # MAIN SCHEDULING LOOP WITH RESTART MECHANISM
    # Backtracking can fail if early choices lead to dead ends. When this happens,
    # we restart from scratch with a different player ordering to explore different paths.
    max_restarts = 200
    for attempt in range(max_restarts):
        # Reset all bookkeeping for fresh start
        matches.clear()
        partner_used.clear()
        opp_counts.clear()
        remaining = {p: mpp for p in players}

        # Try to schedule all time slots sequentially
        success = True
        for s in range(slots):
            if not schedule_slot(s):
                # Slot scheduling failed - need to restart with different randomization
                success = False
                break

        # Validate the complete schedule
        if success and all(v == 0 for v in remaining.values()):
            # Success! All slots scheduled and all players played exact number of matches
            return RoundSchedule(round_idx=round_idx, matches=matches)

        # Failed attempt - shuffle players to try different ordering
        # Different orderings can lead to different backtracking paths
        rng.shuffle(players)

    # Exhausted all restart attempts without finding valid schedule
    raise RuntimeError(f"Could not schedule round {round_idx} with given constraints after {max_restarts} attempts")
