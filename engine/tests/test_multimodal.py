from pathlib import Path
import json

import numpy as np
import pytest

from tennis_engine.multimodal import FEATURES, candidates, feature_grid


def model():
    return json.loads((Path(__file__).parents[1]/'tennis_engine'/'contact_fusion.json').read_text())


def test_isolated_pop_and_noise_are_not_attributed():
    data=np.zeros((40,len(FEATURES)))
    data[10,:4]=1
    assert not candidates(data,model())
    data[10,8]=1
    assert [p.frame for p in candidates(data,model())]==[10]
    assert not candidates(data,model(),omit=['sound'])
    assert not candidates(data,model(),cuts=[11])


def test_cut_boundary_and_bad_inputs():
    b=[dict(hit=.1,bounce=.3)]*20
    v=[{} for _ in b]
    a=np.zeros((20,4))
    a[9,:]=1
    x=feature_grid(b,v,a,640,360,cuts=[10])
    assert not x[10:].any()
    with pytest.raises(ValueError):
        feature_grid(b,v[:-1],a,640,360)
    with pytest.raises(ValueError):
        feature_grid(b,v,a,640,360,cuts=[-1])
    a[-1,3]=np.nan
    with pytest.raises(ValueError):
        feature_grid(b,v,a,640,360)


def test_racket_corrects_peak_time_but_cannot_duplicate_or_label():
    x=np.zeros((60,len(FEATURES)))
    x[[10,12,35],:]=.9
    x[:,5]=0
    x[10,1]=1
    x[12,5]=.8
    result=candidates(x,model())
    assert [(r.anchor,r.frame)for r in result]==[(10,12),(35,35)]
    assert [r.frame for r in candidates(x,model(),omit=['racket'])]==[10,35]


def test_context_stays_on_one_side_of_cut():
    from tennis_engine.multimodal import context_scores
    head=json.loads((Path(__file__).parents[1]/'tennis_engine/contact_context.json').read_text())
    x=np.random.default_rng(42).random((81,len(FEATURES)))
    y=context_scores(x,head,[43])
    np.testing.assert_allclose(y[:43],context_scores(x[:43],head,[]))
    np.testing.assert_allclose(y[43:],context_scores(x[43:],head,[]))
    with pytest.raises(ValueError):
        context_scores(x,head,[81])
    assert not candidates(x,head,omit=['sound'])
    kept=candidates(x,head,cuts=[43])
    x[:,1]=0
    assert kept==candidates(x,head,cuts=[43])
    assert all(abs(r.frame-43)>=6 for r in kept)
    assert all(b.frame-a.frame>=16 for a,b in zip(kept,kept[1:]))


def test_no_wav_requires_preserving_original_visual_results(monkeypatch,capsys):
    import sys
    from tennis_engine.multimodal import main
    monkeypatch.setattr(sys,'argv',['prog','blind.csv','640','360','--context'])
    with pytest.raises(SystemExit):
        main()
    assert 'Keep the original visual results' in capsys.readouterr().err
