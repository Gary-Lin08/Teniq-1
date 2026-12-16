import pytest

from scripts.replay_hit_csv import replay


def test_replay_probabilities_and_logits(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("frame,x,y,confidence,hit,bounce\n0,,,0,0,.9\n1,10,20,.8,.1,.8\n")
    expected = {"baseline": [], "recovered": [], "bounces": [1]}
    assert replay(path, (640, 360)) == expected
    assert replay(path, (640, 360), review=True) == {**expected, "review": []}
    path.write_text("frame,x,y,confidence,none,hit,bounce\n0,,,0,0,0,4\n1,10,20,.8,0,0,3\n")
    assert replay(path, (640, 360)) == expected
    assert replay(path, (640, 360), review=True) == {**expected, "review": []}


@pytest.mark.parametrize("row", ["1,10,20,.8,.2,.7", "0,10,20,.8,.7,.8", "0,10,20,.8,nan,.8"])
def test_invalid_csv(tmp_path, row):
    path = tmp_path / "input.csv"
    path.write_text(f"frame,x,y,confidence,hit,bounce\n{row}\n")
    with pytest.raises(ValueError):
        replay(path, (640, 360))
