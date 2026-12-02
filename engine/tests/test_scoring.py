import pytest

from tennis_engine.schema import ScoreOptions
from tennis_engine.scoring import TennisScore


def points(game, sequence):
    for winner in sequence:
        game.point(winner)
    return game.snapshot()


def game_won_by(game, winner):
    return points(game, [winner] * 4)


def test_advantage_deuce_and_server_rotation():
    game = TennisScore((11, 22), ScoreOptions(initial_server_player_id=11))
    assert points(game, [11, 22] * 3).point_labels == ("40", "40")
    assert game.point(22).point_labels == ("40", "AD")
    assert game.point(11).point_labels == ("40", "40")
    assert game.point(11).point_labels == ("AD", "40")
    state = game.point(11)
    assert state.games == (1, 0) and state.point_labels == ("0", "0")
    assert state.ends_swapped and state.server_player_id == 22
    state = game_won_by(game, 22)
    assert state.games == (1, 1) and state.ends_swapped and state.server_player_id == 11
    assert not game_won_by(game, 11).ends_swapped


def test_no_ad_deciding_point():
    score = TennisScore((1, 2), ScoreOptions(no_ad=True, initial_server_player_id=2))
    assert points(score, [1, 2] * 3).point_labels == ("40", "40")
    state = score.point(2)
    assert state.games == (0, 1) and state.server_player_id == 1


def test_straight_set_and_match_transitions():
    game = TennisScore((1, 2), ScoreOptions(sets_to_win=2, initial_server_player_id=1))
    for winner in [1] * 6:
        result = game_won_by(game, winner)
    assert result.sets == (1, 0) and result.games == (0, 0) and result.completed_sets == [(6, 0)]
    assert result.server_player_id == 1
    for winner in [2] * 5 + [1] * 5 + [2] * 2:
        result = game_won_by(game, winner)
    assert result.sets == (1, 1) and result.completed_sets == [(6, 0), (5, 7)]
    for winner in [1] * 6:
        result = game_won_by(game, winner)
    assert result.sets == (2, 1) and result.match_winner_player_id == 1
    assert result.server_player_id is None and result.server_reason == "match_complete"
    with pytest.raises(ValueError, match="complete"):
        game.point(2)


def enter_tiebreak(score):
    for _ in range(6):
        game_won_by(score, 1)
        game_won_by(score, 2)
    assert score.snapshot().games == (6, 6) and score.tiebreak


def test_7_point_tiebreak_completes_7_6_set_and_next_server():
    game = TennisScore((1, 2), ScoreOptions(initial_server_player_id=1))
    enter_tiebreak(game)
    assert [game.server, game.point(1).server_player_id, game.point(2).server_player_id,
            game.point(1).server_player_id] == [1, 2, 2, 1]
    state = points(game, [2, 1, 2, 1, 1, 1, 1])
    assert state.completed_sets == [(7, 6)]
    assert state.sets == (1, 0) and state.server_player_id == 2


def test_tiebreak_at_6_6_requires_a_two_point_lead_and_changes_ends():
    game = TennisScore((1, 2), ScoreOptions(no_ad=True, initial_server_player_id=1))
    enter_tiebreak(game)
    initial_ends = game.snapshot().ends_swapped
    state = points(game, [1, 2] * 3)
    assert state.ends_swapped != initial_ends and state.point_labels == ("3", "3")
    state = points(game, [1, 2] * 3)
    assert state.ends_swapped == initial_ends and state.point_labels == ("6", "6")
    state = game.point(1)
    assert state.tiebreak and state.point_labels == ("7", "6")
    state = game.point(1)
    assert not state.tiebreak and state.completed_sets == [(7, 6)] and state.ends_swapped != initial_ends


def test_unknown_server_can_be_set_mid_tiebreak():
    game = TennisScore((1, 2))
    enter_tiebreak(game)
    assert game.server is None
    game.point(1)
    game.set_current_server(2)
    assert game.server == 2 and game.point(2).server_player_id == 2
    assert game.point(1).server_player_id == 1
