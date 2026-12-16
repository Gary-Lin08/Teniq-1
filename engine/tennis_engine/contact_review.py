"""Review-only shot suggestions from two short ball tracks. Never label a hitter.

Coordinates are image pixels in a single camera view, without imputed detections.
This diagnostic is for fixed, end-on tennis footage. Split at cuts before use.
"""
from dataclasses import dataclass
from math import hypot


@dataclass(frozen=True)
class ContactReview:
    frame: int
    point: tuple[float, float]
    support: int
    error: float
    rank: float


def _fit(leg):
    # Sample consensus rejects isolated background detections. Require time
    # separation so a duplicate frame cannot determine an outgoing direction.
    best = None
    for i, (a, x, y) in enumerate(leg):
        for b, u, v in leg[i+1:]:
            if b-a < 2:
                continue
            dx, dy = (u-x)/(b-a), (v-y)/(b-a)
            if not 1.3 <= hypot(dx,dy) <= 33:
                continue
            px, py = x-a*dx, y-a*dy
            error = [(abs(t), hypot(px+t*dx-s, py+t*dy-r)) for t,s,r in leg]
            good = [(t,e) for t,e in error if e <= 3.5]
            if len(good)<3 or min(good)[0]>4:
                continue
            quality = sum(1-e/6 for _,e in good)
            if best is None or best[0]<quality:
                best = quality, len(good), px, py, dx, dy
    return best


def review_contacts(centres, hit, bounce, size, *, occupied=(), cuts=()):
    """30 Hz input, all arrays aligned. Return unconfirmed review timestamps."""
    if len(hit)!=len(centres) or len(bounce)!=len(hit) or min(size)<=0:
        raise ValueError("Inconsistent grid or invalid image size")
    w,h=size
    points={i:(640*x/w,360*y/h) for i,p in enumerate(centres) if p is not None
            for x,y in [p] if 0<=x<w and 0<=y<h}
    proposals=[]
    for f in range(8,len(hit)-8):
        if any(abs(f-v)<=8 for v in cuts) or any(abs(f-v)<12 for v in occupied):
            continue
        near=slice(f-3,f+4)
        peak=max(hit[near])
        if peak<.15:
            continue
        def leg(window):
            return _fit([(i-f,*points[i]) for i in window if i in points])
        a=leg(range(f-8,f))
        if not a:
            continue
        b=leg(range(f+1,f+9))
        if not b:
            continue
        _,na,x,y,vx,vy=a
        _,nb,u,v,dx,dy=b
        turn=hypot(vx-dx,vy-dy)
        if turn<5:
            continue
        dt=((u-x)*(vx-dx)+(v-y)*(vy-dy))/turn**2
        error=hypot(x-u+dt*(vx-dx),y-v+dt*(vy-dy))
        if abs(dt)>1.8 or error>14:
            continue
        # Reject smooth flight and most bounces. A bounce can reverse
        # vertical speed without interrupting lateral travel.
        cos=(vx*dx+vy*dy)/(hypot(vx,vy)*hypot(dx,dy))
        if abs(vx-dx)<1 and vx*dx>0:
            continue
        if cos>0.4 or (vy>0>dy and vx*dx>=0 and cos>-.65):
            continue
        if max(bounce[near])>peak and cos>-.5:
            continue
        px,py=(x+u+dt*(vx+dx))/2,(y+v+dt*(vy+dy))/2
        if not 0<=px<640 or not 0<=py<360:
            continue
        rank=(a[0]+b[0])*(1.3-cos)*(1+peak)/(1+error/6+abs(dt)*.3)
        proposals.append(ContactReview(round(f+dt),(px*w/640,py*h/360),na+nb,error,rank))
    kept=[]
    for p in sorted(proposals,key=lambda r:-r.rank):
        if all(abs(p.frame-v)>=12 for v in occupied) and all(abs(p.frame-q.frame)>=15 for q in kept):
            kept.append(p)
    return sorted(kept,key=lambda r:r.frame)
