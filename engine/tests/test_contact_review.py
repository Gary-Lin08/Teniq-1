import pytest

from tennis_engine.contact_review import review_contacts


def sample():
    centres = [(140+abs(i-16)*8, 150+abs(i-16)*2) if abs(i-16)>=2 else None for i in range(33)]
    return centres, [0.3 if i==15 else 0 for i in range(33)], [0]*33, (640, 360)


def test_local_continuation():
    centres, hit, bounce, size = sample()
    centres[10] = (10, 50)
    results = review_contacts(centres, hit, bounce, size)
    assert [r.frame for r in results] == [16]
    assert results[0].point == pytest.approx((140.,150.))
    assert centres[16] is None
    centres = [(x*2,y*2) if p else None for p in centres for x,y in [p or (0,0)]]
    assert review_contacts(centres, hit, bounce, (1280,720))[0].point == pytest.approx((280.,300.))


def test_anchor_cut_and_missing_evidence():
    assert not review_contacts(*sample(), occupied=[10])
    assert not review_contacts(*sample(), cuts=[16])
    centres, hit, bounce, size = sample()
    assert not review_contacts(centres, bounce, hit, size)
    assert not review_contacts(centres[:16]+[None]*17, hit, bounce, size)
    assert not review_contacts([(2*i, abs(i-16)*3) for i in range(33)], hit, bounce, size)
    assert not review_contacts([(5*i, 7*i) for i in range(33)], hit, bounce, size)
    with pytest.raises(ValueError):
        review_contacts([], hit, bounce, size)
