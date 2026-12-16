"""Experimental contact review on an aligned, 30 Hz end-on tennis view.

Scores rank candidates. A detection never implies attribution, stroke type,
speed, point outcome or an edit to the user's match.
"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from .impact_audio import LogMelImpact, wav_features

FEATURES = ('flux','pop','level','onset','body','racket','reach','turn','seen','hit','bounce','travel')
GROUPS = ('sound',)*4 + ('body','racket','body') + ('ball',)*5


def nearby(x, radius, shift=0):
    """Soft max pooling. A positive shift looks earlier in the audio."""
    out=np.zeros_like(x, dtype=float)
    for i in range(-radius, radius+1):
        src=np.arange(len(x)) + i - shift
        mask=(src>=0)&(src<len(x))
        out[mask]=np.maximum(out[mask], x[src[mask]]*(1-.4*abs(i)/max(1,radius)))
    return out


def feature_grid(ball, visual, sound, width, height, cuts=()):
    """Inputs contain measured pixel centers, motion evidence and aligned acoustic data."""
    n=len(ball)
    if n==0 or len(visual)!=n or sound.shape!=(n,4) or width<=0 or height<=0:
        raise ValueError('Expected equally long nonempty inputs and a positive image size')
    boundaries=[0,*sorted(set(cuts)),n]
    if any(a>=b for a,b in zip(boundaries,boundaries[1:])):
        raise ValueError('Cut outside the sampled clip')
    if cuts:
        return np.vstack([feature_grid(ball[a:b],visual[a:b],sound[a:b],width,height)
                          for a,b in zip(boundaries,boundaries[1:])])
    if not np.isfinite(sound).all():
        raise ValueError('Nonfinite sound evidence')
    valid,flux,level,pop=sound.T
    arm,bat,reach=np.asarray([[float(v.get(k,0)) for k in ('body','racket','near')]
                              for v in visual]).T
    hit,bounce=np.asarray([[float(v[k]) for k in ('hit','bounce')]for v in ball]).T
    if not np.isfinite([arm,bat,reach,hit,bounce]).all():
        raise ValueError('Nonfinite visual evidence')
    xy=np.array([[float(v['x'])*640/width,float(v['y'])*360/height]
                 if v.get('x') not in (None,'') and v.get('y') not in (None,'') else [np.nan]*2
                 for v in ball])
    seen=np.isfinite(xy).all(axis=1)
    turn=np.zeros(n)
    travel=np.zeros(n)
    # Fit direction on each side separately so a missing contact pixel
    # cannot join two unrelated background detections.
    for i in range(2,n-2):
        k=np.arange(max(0,i-5), min(n,i+6))
        k=k[seen[k]]
        l,r=k[k<i],k[k>i]
        if min(len(l),len(r))<2:
            continue
        v=(xy[l[-1]]-xy[l[0]])/(l[-1]-l[0])
        u=(xy[r[-1]]-xy[r[0]])/(r[-1]-r[0])
        speeds=np.linalg.norm([v,u],axis=1)
        if min(speeds)<.8 or max(speeds)>38:
            continue
        error=np.linalg.norm(xy[l[-1]]+(i-l[-1])*v-xy[r[0]]+(r[0]-i)*u)
        if error>60:
            continue
        travel[i]=min(1,min(speeds)/5)*(1-error/60)
        turn[i]=travel[i]*.5*(1-np.dot(v,u)/np.prod(speeds))
    grid=np.column_stack([nearby(valid*flux,4,1)/1.6,nearby(valid*pop,5,2),
                          nearby(valid*level,3),nearby(valid*flux,1)/1.6,
                          np.sqrt(nearby(arm,4)),np.sqrt(nearby(bat,4)),nearby(reach,3),
                          nearby(turn,3),nearby(seen,3),nearby(hit*seen,3),
                          nearby(bounce*seen,2),nearby(travel,3)])
    return np.clip(grid,0,1)


@dataclass(frozen=True)
class Candidate:
    frame: int
    rank: float
    evidence: dict
    anchor: int


def candidates(features, model, *, cuts=(), omit=()):
    if list(FEATURES)!=model['features'] or features.ndim!=2 or features.shape[1]!=len(FEATURES):
        raise ValueError('Feature order mismatch')
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite features')
    mask=np.array([group not in omit for group in GROUPS])
    x=features*mask
    scores=expit(x @ np.asarray(model['coef']) + model['bias'])
    kept=[]
    # Very sparse racket observations need not be predictive of event
    # frequency. Use them to align a supported peak to the swing instead.
    for f in np.argsort(-scores,kind='stable'):
        if scores[f]<model['threshold']:
            break
        if any(abs(f-j)<6 for j in cuts) or any(abs(f-q.frame)<model['separation'] for q in kept):
            continue
        # No unopposed soundtrack events. Visual-only review requires
        # either observed ball motion or a nearby moving player/racket.
        if x[f,8]<.5 and max(x[f,4:6])<.2:
            continue
        if max(x[f,0],x[f,1])<.25 and max(x[f,4:6])<.25 and x[f,7]<.25:
            continue
        anchor=int(f)
        local=np.arange(max(0,anchor-3),min(len(x),anchor+4))
        cue=x[local,5]**2
        possible=(cue>=.15)&(x[local,6]>=.25)&(scores[local]>=scores[f]-.12)
        if possible.any():
            proposal=int(local[np.argmax(np.where(possible,cue-.025*np.abs(local-f),-1.))])
            if (all(abs(proposal-j)>=6 for j in cuts)
                    and all(abs(proposal-q.frame)>=model['separation'] for q in kept)):
                f=proposal
        kept.append(Candidate(int(f),float(scores[anchor]),dict(zip(FEATURES,x[anchor].tolist())),anchor))
    return sorted(kept,key=lambda c:c.frame)


def load_features(path, swing, width, height, *, audio=None, offset_s=0, net=None, cuts=()):
    with Path(path).open() as f:
        ball=list(csv.DictReader(f))
    if any(int(row['frame'])!=i for i,row in enumerate(ball)):
        raise ValueError('Expected consecutive rows starting at zero')
    visual=json.loads(Path(swing).read_text()) if swing else [{} for _ in ball]
    sound=wav_features(audio,start=offset_s,count=len(ball),model=net) if audio else np.zeros((len(ball),4))
    return feature_grid(ball,visual,sound,width,height,cuts)


def main():
    import argparse
    from dataclasses import asdict

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, help='Teniq 30 Hz frame,x,y,confidence,hit,bounce')
    parser.add_argument('width', type=int)
    parser.add_argument('height', type=int)
    parser.add_argument('--swing', type=Path, help='Frame-aligned JSON array of body, racket, near')
    parser.add_argument('--audio', type=Path, help='PCM WAV, preferably from the unedited recording')
    parser.add_argument('--audio-model', type=Path, help='Optional pinned LogMelImpact checkpoint')
    parser.add_argument('--offset',type=float,default=0.,help='First audio PTS minus first video PTS in seconds')
    parser.add_argument('--cut',type=int,action='append',default=[])
    parser.add_argument('--model',type=Path,default=Path(__file__).with_name('contact_fusion.json'))
    args=parser.parse_args()
    if args.audio_model and not args.audio:
        parser.error('--audio-model requires --audio')
    net=LogMelImpact(args.audio_model) if args.audio_model else None
    features=load_features(args.csv,args.swing,args.width,args.height,
                           audio=args.audio,net=net,offset_s=args.offset,cuts=args.cut)
    out=candidates(features,json.loads(args.model.read_text()),cuts=args.cut)
    print(json.dumps(dict(fps=30,review=[asdict(r) for r in out]),allow_nan=False))


if __name__=='__main__':
    main()
