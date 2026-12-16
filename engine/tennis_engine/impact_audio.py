"""Transient timing for 30 Hz tennis review, without requiring an audio model.

The optional CNN adapter accepts ONLY the pinned tennis_cut log-mel export.
The local numeric arrays are read directly, without deserializing a Learner.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import math
import numpy as np
from scipy.io.wavfile import read as read_wav
from scipy.signal import resample_poly

CHECKSUM = '9de51d252f55012243c7a114294d0d22dcc08810187a79a7200751f9173a522a'


class LogMelImpact:
    """CPU inference for a locally provided 48 kHz, 250 ms tennis impact model."""

    def __init__(self, path):
        import torch
        from torch import nn

        if sha256(Path(path).read_bytes()).hexdigest() != CHECKSUM:
            raise ValueError('Unexpected audio model')
        layers = []
        channels = 1
        for width, dropout in ((32, .1), (64, .15), (128, .2)):
            for _ in range(2):
                layers.extend([nn.Conv2d(channels, width, 3, padding=1),
                               nn.BatchNorm2d(width), nn.ReLU()])
                channels = width
            if width < 128:
                layers.extend([nn.MaxPool2d(2), nn.Dropout(dropout)])
        self.network = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                     nn.Dropout(.2), nn.Linear(128, 64), nn.ReLU(),
                                     nn.Dropout(.2), nn.Linear(64, 2)).eval()
        with ZipFile(path) as archive:
            root = archive.namelist()[0].split('/')[0] + '/data/'
            def tensor(index, dtype=torch.float32):
                return torch.frombuffer(bytearray(archive.read(root + str(index))), dtype=dtype)
            self.window = tensor(0).reshape(1024)
            self.filters = tensor(1).reshape(513, 64)
            params = {k: tensor(i, v.dtype).reshape(v.shape)
                      for i, (k, v) in enumerate(self.network.state_dict().items(), start=2)}
            self.network.load_state_dict(params)

    def predict(self, x, indices):
        import torch

        data = torch.from_numpy(np.pad(x.astype(np.float32), (6000,6000)))
        batches = []
        with torch.inference_mode():
            for start in range(0, len(indices), 48):
                a = torch.stack([data[i:i+12000] for i in indices[start:start+48]])
                a -= a.mean(1, keepdim=True)
                a[:, 1:] -= .97 * a[:, :-1].clone()
                a /= a.square().mean(1, keepdim=True).sqrt()+1e-6
                power = torch.stft(a, 1024, 256, window=self.window, return_complex=True).abs().square()
                bands = (power.transpose(1,2) @ self.filters).transpose(1,2)
                decibels = 10 * bands.clamp_min(1e-10).log10()
                batches.append(self.network(decibels[:,None]).softmax(1)[:,1].numpy())
        return np.concatenate(batches) if batches else np.empty(0)


def clock_origin(clock, rate, block=1024):
    """Map the captured PCM start to video PTS using callback-end observations.

    Reject seeks, muted tracks and substantial drift. Do not use reference hits
    to adjust individual clips. A constant A/V offset can still be present.
    """
    t = np.asarray(clock, dtype=float)
    if t.ndim != 2 or t.shape[1] < 5 or len(t) < 20 or not np.isfinite(t).all() or rate <= 0:
        raise ValueError("Missing audio clock")
    offsets = t[:,0] - (np.arange(len(t)) + 1)*block/rate
    origin = float(np.median(offsets))
    if np.count_nonzero(t[:,3:5]) or np.quantile(abs(offsets-origin),.90)>.045:
        raise ValueError("Muted, paused or discontinuous audio")
    return origin


def wav_features(path, *, start, count, model=None):
    """One row per 30 Hz video tick. start = first audio PTS minus first video PTS."""
    rate,x = read_wav(path)
    if rate < 8000 or not math.isfinite(start) or count < 0:
        raise ValueError('Invalid rate, origin or length')
    if x.dtype.kind in 'iu':
        info = np.iinfo(x.dtype)
        x = x.astype(np.float32)
        if info.min == 0:
            x -= (info.max+1)/2
        x /= (info.max+1 if info.min<0 else (info.max+1)/2)
    if x.ndim==2:
        x=x.mean(1)
    return acoustic_features(x, rate, start=start, count=count, model=model)


def acoustic_features(x, rate, *, start, count, model=None):
    """Return valid, spectral onset, local RMS contrast, learned impact columns."""
    out = np.zeros((count, 4), dtype=float)
    if count==0 or len(x)<rate*.25 or not np.isfinite(x).all() or np.max(np.abs(x))<1e-5:
        return out
    g = math.gcd(48000, rate)
    sig = resample_poly(x.astype(np.float32),48000//g,rate//g)
    # 20 ms Hann, 5 ms step. Compare with the spectrum one window earlier.
    win = np.lib.stride_tricks.sliding_window_view(sig,960)[::240]
    spectrum = abs(np.fft.rfft(win*np.hanning(960),axis=1))[:,3:146]
    log = np.log1p(spectrum / max(1e-6, np.quantile(spectrum,.40)))
    flux = np.maximum(0, log[4:]-log[:-4]).mean(axis=1)
    energy = np.sqrt(np.mean(win**2,axis=1))
    times = start+(np.arange(len(flux))+6)*.005
    frames = np.rint(30*times).astype(int)
    med = np.median(flux)
    scale = max(.06, float(np.quantile(flux,.985)-med))
    strength = np.clip((flux-med)/scale,0,1.6)
    signal = np.clip(np.log1p(energy[4:]/max(1e-6,np.median(energy)))/2.5,0,1.5)
    valid = (frames>=0)&(frames<count)
    np.maximum.at(out[:,1], frames[valid],strength[valid])
    np.maximum.at(out[:,2], frames[valid],signal[valid])
    centers = np.rint((np.arange(count)/30-start)*48000).astype(int)
    ids = np.flatnonzero((centers>=0)&(centers<len(sig)))
    out[ids,0] = 1
    if model is not None:
        out[ids,3] = model.predict(sig,centers[ids])
    return out
