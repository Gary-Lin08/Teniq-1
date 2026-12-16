import numpy as np
import pytest
from tennis_engine.impact_audio import acoustic_features, clock_origin, wav_features, LogMelImpact
from scipy.io.wavfile import write


def test_wav_origin_stereo_and_silence(tmp_path):
    wav = tmp_path/'impact.wav'
    noise = np.random.default_rng(42).normal(scale=1300, size=200)
    audio = np.zeros(24000, dtype=np.int16)
    audio[12000:12200] = noise
    write(wav, 24000, np.stack((audio, audio), axis=1))
    data = wav_features(wav, start=.5, count=45)
    assert not data[:15].any()
    assert abs(data[:,1].argmax()-30) <= 1
    assert not data[:,3].any()
    for value in (0, float("nan")):
        assert not acoustic_features(np.full(32000, value), 32000, start=0, count=30).any()


def test_reject_bad_clock():
    clock=np.zeros((120,5))
    clock[:,0] = 3 + (np.arange(120)+1)*1024/24000
    assert clock_origin(clock,24000)==pytest.approx(3)
    clock[33,3]=1
    with pytest.raises(ValueError):
        clock_origin(clock,24000)
    clock[33,3]=0
    clock[61:,0]+=1
    with pytest.raises(ValueError):
        clock_origin(clock,24000)


def test_unknown_model_bytes_rejected(tmp_path):
    f=tmp_path/'other.pth'
    f.write_bytes(b'unexpected')
    with pytest.raises(ValueError):
        LogMelImpact(f)
