"""Aggregate only recorded detections and attributed events."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from statistics import mean

from scipy.stats import beta

from .court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, SERVICE_DISTANCE_M
from .measurement_uncertainty import LEVEL, interval, unavailable
from .schema import (
    Analysis, Bounce, Distribution, Evidence, MatchPlayerStats, PlacementGrid, PlayerFrame,
    PlayerStats, Point, Rally, RallyStats, Sample, Shot,
)
from .scoring import apply_overrides, replay_score


def summarize_rallies(
    rallies: Sequence[Rally], bounces: Sequence[Bounce], *, calibrated: bool,
) -> list[RallyStats]:
    calls = {bounce.frame: bounce.line_call for bounce in bounces}
    result = []
    for rally in rallies:
        counts = Counter(calls[frame] for frame in rally.bounce_frames)
        line_calls_available = calibrated and None not in counts
        result.append(RallyStats(
            rally_id=rally.rally_id,
            shots=len(rally.shot_frames) if rally.shot_frames is not None else None,
            bounces=len(rally.bounce_frames),
            in_bounces=counts["in"] if line_calls_available else None,
            out_bounces=counts["out"] if line_calls_available else None,
            uncertain_bounces=counts["uncertain"] if line_calls_available else None,
        ))
    return result


def summarize_players(
    frames: Sequence[PlayerFrame], shots: Sequence[Shot] | None, rallies: Sequence[Rally] | None,
) -> list[PlayerStats]:
    observations = [player for frame in frames for player in frame.players]
    has_sides = any(player.player_id is not None for player in observations)
    coverage = Counter(player.rally_player_id for player in observations
                       if not has_sides or player.player_id is not None)
    detected_shots = Counter(shot.player_id for shot in shots or ())
    hit_by_frame = {shot.frame: shot.player_id for shot in shots or ()}
    rallies_with_shot: Counter[int] = Counter()
    for rally in rallies or ():
        rallies_with_shot.update({hit_by_frame[frame] for frame in rally.shot_frames or () if frame in hit_by_frame})
    return [PlayerStats(
        track_id=key, observed_frames=coverage[key],
        detected_shots=detected_shots[key] if shots is not None else None,
        detected_rallies_with_shot=rallies_with_shot[key] if shots is not None and rallies is not None else None,
    ) for key in sorted(coverage)]


def _evidence(reason: str | None = None) -> Evidence:
    return Evidence(method="observed_event_aggregation", model="e2_measurements", reason=reason)


def _distribution(counts: Counter, reason: str = "no_eligible_samples") -> Distribution:
    return Distribution(n=sum(counts.values()), counts={str(k): v for k, v in sorted(counts.items())} if counts else None,
                        evidence=_evidence(None if counts else reason))


def _sample(n: int, value: float | None = None, bounds: tuple[float, float] | None = None,
            reason: str = "no_eligible_samples") -> Sample:
    return Sample(n=n, value=value, range=bounds, evidence=_evidence(reason if value is None else None))


def _speed_summary(shots: Sequence[Shot], combine) -> Sample:
    measured = [shot for shot in shots if shot.speed_kmh is not None and shot.speed is not None
                and shot.speed.range_kmh is not None]
    if not measured:
        return _sample(0)
    bounds = tuple(combine(shot.speed.range_kmh[index] for shot in measured) for index in (0, 1))
    sample = _sample(len(measured), combine(shot.speed_kmh for shot in measured), bounds)
    if len(measured) == 1 and measured[0].speed.speed_uncertainty is not None:
        sample.value_uncertainty = measured[0].speed.speed_uncertainty
    else:
        sample.value_uncertainty = unavailable("componentwise_speed_range_envelope",
                                              "joint_shot_speed_coverage_unmeasured")
    return sample


def _placement(points: Sequence[Point], bins: tuple[int, int]) -> PlacementGrid:
    cols, rows = bins
    counts = [[0] * cols for _ in range(rows)] if points else None
    for x, y in points:
        counts[min(rows - 1, int(y * rows / LENGTH_M))][min(cols - 1, int(x * cols / DOUBLES_WIDTH_M))] += 1
    return PlacementGrid(n=len(points), bounds_m=(0, DOUBLES_WIDTH_M, 0, LENGTH_M), bins=bins, counts=counts,
                         evidence=_evidence(None if points else "no_eligible_bounces"))


def serve_binomial_bounds(successes: int, n: int) -> Point:
    """Exact equal-tailed binomial interval, expressed in percentage points."""
    alpha = (1 - LEVEL) / 2
    low = beta.ppf(alpha, successes, n - successes + 1) if successes else 0.
    high = beta.ppf(1 - alpha, successes + 1, n - successes) if successes < n else 1.
    return float(100 * low), float(100 * high)


def _serve_pct(attempts: Sequence[str]) -> Sample:
    known = [kind for kind in attempts if kind in ("in", "fault")]
    if not known:
        return _sample(0)
    made, unknown = known.count("in"), attempts.count("unknown")
    # Widen over every completion of unresolved outcomes. Lets are not attempts
    # for the percentage. This interval assumes binomial sampling of attempts.
    n = len(known) + unknown
    lower, upper = serve_binomial_bounds(made, n)
    if unknown:
        upper = serve_binomial_bounds(made + unknown, n)[1]
    sample = _sample(len(known), 100 * made / len(known))
    sample.value_uncertainty = interval((lower, upper), "clopper_pearson_with_unknown_outcomes",
                                        "binomial_attempts_given_correct_serve_attribution")
    return sample


def _player_match_stats(
    player_id: int, shots: Sequence[Shot], rallies: Sequence[Rally], bounces: dict[int, Bounce],
    bins: tuple[int, int],
) -> MatchPlayerStats:
    types: Counter[str] = Counter()
    serve, ground = [], []
    depth: Counter[str] = Counter()
    for shot in shots:
        kind = shot.classification.type if shot.classification is not None else "unknown"
        types[kind] += 1
        bounce = bounces.get(shot.speed.bounce_frame) if shot.speed is not None else None
        if bounce is None or bounce.court_position_m is None:
            continue
        x, y = bounce.court_position_m
        if not (0 <= x <= DOUBLES_WIDTH_M and 0 <= y <= LENGTH_M):
            continue
        if kind == "serve":
            serve.append((x, y))
        elif kind in ("forehand", "backhand"):
            ground.append((x, y))
            from_net = abs(y - NET_Y_M)
            deep_start = (SERVICE_DISTANCE_M + NET_Y_M) / 2
            depth["service_box" if from_net <= SERVICE_DISTANCE_M else "mid" if from_net < deep_start else "deep"] += 1

    first, second = [], []
    scored_winners, scored_errors = [], []
    lengths: Counter[int] = Counter()
    for rally in rallies:
        if rally.server_player_id == player_id and rally.serve_results:
            first.append(rally.serve_results[0])
            if len(rally.serve_results) > 1:
                second.append(rally.serve_results[1])
        if player_id in rally.participant_ids and rally.shot_frames:
            lengths[len(rally.shot_frames)] += 1
        # Count only outcomes where the rule supports the kind of finish and agrees with the effective result.
        if (rally.winner_player_id is None or rally.winner_player_id != rally.model_winner_player_id
                or rally.model_loser_player_id is None):
            continue
        if player_id not in (rally.model_winner_player_id, rally.model_loser_player_id):
            continue
        scored_winners.append(rally.end_reason == "second_bounce" and rally.winner_player_id == player_id)
        scored_errors.append(rally.end_reason in ("out_bounce", "net", "double_fault")
                             and rally.model_loser_player_id == player_id)
    return MatchPlayerStats(
        shots_by_type=_distribution(types),
        average_speed_kmh=_speed_summary(shots, mean), max_speed_kmh=_speed_summary(shots, max),
        first_serve_in_pct=_serve_pct(first), second_serve_in_pct=_serve_pct(second),
        winners=_sample(len(scored_winners), sum(scored_winners) if scored_winners else None),
        errors=_sample(len(scored_errors), sum(scored_errors) if scored_errors else None),
        forced_errors=_sample(0, reason="forced_error_not_classified"),
        unforced_errors=_sample(0, reason="unforced_error_not_classified"),
        serve_placement=_placement(serve, bins), groundstroke_placement=_placement(ground, bins),
        depth=_distribution(depth), rally_length=_distribution(lengths),
    )


def recompute_match(analysis: Analysis) -> Analysis:
    if analysis.court_visibility is not None and analysis.court_visibility.verdict != "visible":
        return analysis
    rallies = apply_overrides(analysis)
    players = None
    if analysis.players is not None:
        players = summarize_players(analysis.players, analysis.shots, rallies)
        by_player: dict[int, list[Shot]] = defaultdict(list)
        for shot in analysis.shots or ():
            if shot.player_id is not None:
                by_player[shot.player_id].append(shot)
        bounces = {bounce.frame: bounce for bounce in analysis.bounces or ()}
        players = [player.model_copy(update={"match": _player_match_stats(
            player.track_id, by_player[player.track_id], rallies or (), bounces, analysis.placement_bins,
        )}) for player in players]
    return analysis.model_copy(update={
        "rallies": rallies, "player_stats": players, "score": replay_score(analysis, rallies),
        "rally_length": _distribution(Counter(len(rally.shot_frames) for rally in rallies or () if rally.shot_frames)),
    })
