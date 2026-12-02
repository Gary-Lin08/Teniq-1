"""Two-player tennis scoring and replay of model outcomes with user overrides."""

from .schema import Analysis, Evidence, MatchScore, Rally, ScoreEntry, ScoreOptions, ScoreSnapshot


class TennisScore:
    def __init__(self, players: tuple[int, int], options: ScoreOptions | None = None):
        if len(set(players)) != 2 or min(players) <= 0:
            raise ValueError("Scoring requires two distinct positive player IDs")
        options = options or ScoreOptions()
        self.players = players
        self.no_ad = options.no_ad
        self.sets_to_win = options.sets_to_win
        if options.initial_server_player_id is not None and options.initial_server_player_id not in players:
            raise ValueError("The initial server must be a match player")
        self.game_server = options.initial_server_player_id
        self.points = [0, 0]
        self.games = [0, 0]
        self.sets = [0, 0]
        self.completed_sets: list[tuple[int, int]] = []
        self.ends_swapped = False
        self.match_winner: int | None = None

    def other(self, player_id: int) -> int:
        return self.players[1 - self.players.index(player_id)]

    @property
    def tiebreak(self) -> bool:
        return self.games == [6, 6]

    @property
    def server(self) -> int | None:
        if self.game_server is None or self.match_winner is not None:
            return None
        # First point by the game server, then alternating pairs.
        flip = self.tiebreak and ((sum(self.points) + 1) // 2) % 2
        return self.other(self.game_server) if flip else self.game_server

    def set_current_server(self, player_id: int) -> None:
        if player_id not in self.players:
            raise ValueError("The server must be a match player")
        flip = self.tiebreak and ((sum(self.points) + 1) // 2) % 2
        self.game_server = self.other(player_id) if flip else player_id

    def snapshot(self) -> ScoreSnapshot:
        if self.tiebreak:
            labels = tuple(str(item) for item in self.points)
        else:
            labels = tuple(("0", "15", "30", "40")[min(item, 3)] for item in self.points)
            if min(self.points) >= 3 and self.points[0] != self.points[1]:
                labels = ("AD", "40") if self.points[0] > self.points[1] else ("40", "AD")
        return ScoreSnapshot(sets=tuple(self.sets), games=tuple(self.games), points=tuple(self.points),
                             point_labels=labels, completed_sets=self.completed_sets.copy(), tiebreak=self.tiebreak,
                             server_player_id=self.server, ends_swapped=self.ends_swapped,
                             server_reason=("match_complete" if self.match_winner is not None else "server_unresolved")
                             if self.server is None else None,
                             match_winner_player_id=self.match_winner)

    def point(self, winner: int) -> ScoreSnapshot:
        if self.match_winner is not None:
            raise ValueError("The match is complete")
        index = self.players.index(winner)
        opponent = 1 - index
        self.points[index] += 1
        margin = self.points[index] - self.points[opponent]
        was_tiebreak = self.tiebreak
        won_game = ((self.points[index] >= 7 and margin >= 2) if was_tiebreak
                    else (self.points[index] >= 4 and (self.no_ad or margin >= 2)))
        if not won_game:
            if was_tiebreak and sum(self.points) % 6 == 0:
                self.ends_swapped = not self.ends_swapped
            return self.snapshot()

        self.points = [0, 0]
        self.games[index] += 1
        if sum(self.games) % 2:
            self.ends_swapped = not self.ends_swapped
        if self.game_server is not None:
            self.game_server = self.other(self.game_server)
        if was_tiebreak or (self.games[index] >= 6 and self.games[index] - self.games[opponent] >= 2):
            self.completed_sets.append(tuple(self.games))
            self.sets[index] += 1
            self.games = [0, 0]
            if self.sets[index] >= self.sets_to_win:
                self.match_winner = winner
        return self.snapshot()


def apply_overrides(analysis: Analysis) -> list[Rally] | None:
    if analysis.rallies is None:
        return None
    result = []
    for rally in analysis.rallies:
        override = analysis.rally_overrides.get(rally.rally_id)
        winner = override.winner_player_id if override is not None else None
        server = override.server_player_id if override is not None else None
        result.append(rally.model_copy(update={
            "winner_player_id": winner if winner is not None else rally.model_winner_player_id,
            "server_player_id": server if server is not None else rally.model_server_player_id,
            "winner_evidence": override.evidence if winner is not None else rally.model_winner_evidence,
            "server_evidence": override.evidence if server is not None else rally.model_server_evidence,
        }))
    return result


def replay_score(analysis: Analysis, rallies: list[Rally] | None) -> MatchScore:
    method = "tennis_scoring_rules"
    if not rallies:
        return MatchScore(player_ids=None, timeline=[], evidence=Evidence(method=method, reason="rallies_unavailable"))
    candidates = {player for rally in rallies for player in rally.participant_ids}
    for rally in rallies:
        candidates.update(p for p in (rally.winner_player_id, rally.server_player_id) if p is not None)
    if analysis.score_options.initial_server_player_id is not None:
        candidates.add(analysis.score_options.initial_server_player_id)
    if len(candidates) < 2:
        observations = [p for frame in analysis.players or () for p in frame.players]
        sides = {p.player_id for p in observations if p.player_id is not None}
        candidates.update(sides or {p.track_id for p in observations})
    roster = tuple(sorted(candidates)) if len(candidates) == 2 else None
    score = TennisScore(roster, analysis.score_options) if roster is not None else None
    timeline = []
    reason = None if score is not None else "two_player_roster_unavailable"
    running_confidence = None
    for rally in rallies:
        after = None
        if reason is None and score is not None:
            if score.match_winner is not None:
                reason = "match_already_complete"
            else:
                winner = rally.winner_player_id
                server = rally.server_player_id
                override = analysis.rally_overrides.get(rally.rally_id)
                if server is not None and (score.server is None or (override and override.server_player_id is not None)):
                    score.set_current_server(server)
                if winner is not None:
                    after = score.point(winner)
                    confidence = rally.winner_evidence.confidence if rally.winner_evidence is not None else None
                    if confidence is not None:
                        running_confidence = min(running_confidence, confidence) if running_confidence is not None else confidence
                elif rally.end_reason == "serve_let":
                    after = score.snapshot()
                else:
                    reason = "rally_winner_unresolved"
        timeline.append(ScoreEntry(
            rally_id=rally.rally_id, end_frame=rally.end_frame, after=after,
            evidence=Evidence(method=method, confidence=running_confidence if after is not None else None, reason=reason),
        ))
    return MatchScore(player_ids=roster, timeline=timeline,
                      evidence=Evidence(method=method, reason=reason if all(entry.after is None for entry in timeline) else None))
