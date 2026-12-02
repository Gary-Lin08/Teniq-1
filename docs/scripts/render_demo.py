"""Render a README demo clip from an engine analysis.json (draws only measured data).

usage: PYTHONPATH=engine python docs/scripts/render_demo.py <job_dir> <analysis.json> <out.mp4> <start> <end> [step] [out_width]
"""
import json, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from tennis_engine.schema import Analysis
from tennis_engine.court_track import CourtTrack

J, R, OUT = sys.argv[1:4]
START, END = int(sys.argv[4]), int(sys.argv[5])
STEP = int(sys.argv[6]) if len(sys.argv) > 6 else 1
OW = int(sys.argv[7]) if len(sys.argv) > 7 else 1280

raw = json.load(open(R))
track = CourtTrack.from_analysis(Analysis.model_validate(raw))

# palette (RGB)
INK = (9, 12, 18)
TEXT = (238, 242, 247)
MUTED = (148, 160, 178)
LINE = (255, 255, 255)       # court lines: broadcast white
BALL = (240, 230, 60)        # ball: tennis-ball yellow
TRAIL = [(240, 230, 60), (240, 230, 60), (240, 230, 60)]  # single colour, fades by alpha
NEAR = (63, 178, 127)        # court green
FAR = (240, 160, 60)         # amber
IN_C, OUT_C, HOLD = (63, 178, 127), (230, 90, 80), (200, 200, 200)

cap = cv2.VideoCapture(f"{J}/source.mp4")
fps = cap.get(5); w = int(cap.get(3)); h = int(cap.get(4))
K = w / 1280

def font(size, bold=True):
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", int(size * K), index=1 if bold else 0)
F_XS, F_S, F_M, F_L, F_XL = font(11), font(13), font(15), font(20), font(34)
F_MONO = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", int(12 * K))

W, L = 10.97, 23.77; s = 1.37; sv = 6.40
SEGS = [((0, 0), (W, 0)), ((0, L), (W, L)), ((0, 0), (0, L)), ((W, 0), (W, L)), ((s, 0), (s, L)), ((W - s, 0), (W - s, L)),
        ((s, L / 2 - sv), (W - s, L / 2 - sv)), ((s, L / 2 + sv), (W - s, L / 2 + sv)), ((W / 2, L / 2 - sv), (W / 2, L / 2 + sv))]

def proj(H, P):
    Q = (H @ np.c_[P, np.ones(len(P))].T).T
    if np.all(Q[:, 2] < 0): Q = -Q
    return None if np.any(Q[:, 2] <= 0) else Q[:, :2] / Q[:, 2:3]

ball = {b["frame"]: (b["position_px"] or b["interpolated_position_px"]) for b in raw["ball"]}
players = {p["frame"]: p["players"] for p in raw["players"]}
bounces = raw["bounces"]; rallies = raw["rallies"]
shots = [sh for sh in raw["shots"] if sh.get("speed_kmh")]

def lerp(a, b, t): return tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))
def grad(t):
    t = min(max(t, 0), 1) * (len(TRAIL) - 1); k = min(int(t), len(TRAIL) - 2)
    return lerp(TRAIL[k], TRAIL[k + 1], t - k)

def call_of(b):
    if b["line_call"] == "in": return "IN", IN_C
    if b["line_call"] == "out": return "OUT", OUT_C
    return "CALL WITHHELD", HOLD

def glass(d, box, r=10, a=170):
    d.rounded_rectangle(box, radius=int(r * K), fill=INK + (a,), outline=(255, 255, 255, 28), width=max(1, int(K)))

def pill(d, x, y, text, col, f=F_S, dot=True):
    tw = d.textlength(text, font=f); ph = f.size + int(12 * K); dx = int(16 * K) if dot else 0
    glass(d, [x, y, x + tw + int(20 * K) + dx, y + ph], r=ph / 2 / K, a=190)
    if dot:
        cy = y + ph / 2; rr = 4 * K
        d.ellipse([x + 11 * K - rr, cy - rr, x + 11 * K + rr, cy + rr], fill=col + (255,))
    d.text((x + int(10 * K) + dx, y + int(6 * K)), text, font=f, fill=TEXT + (255,))
    return tw + int(20 * K) + dx

# minimap geometry
mw = int(170 * K); mh = int(mw * 2.0); mx = w - mw - int(20 * K); my = int(20 * K); pad = int(18 * K)
MX0, MX1, MY0, MY1 = -2.0, W + 2.0, -3.5, L + 3.5
def mp(x, y):
    x = min(max(x, MX0), MX1); y = min(max(y, MY0), MY1)
    return (mx + pad + (x - MX0) / (MX1 - MX0) * (mw - 2 * pad), my + pad + int(22 * K) + (y - MY0) / (MY1 - MY0) * (mh - 2 * pad - int(22 * K)))

def rally_at(i):
    for r in rallies:
        if r["start_frame"] <= i <= r["end_frame"] + 12: return r

writer = None
cap.set(cv2.CAP_PROP_POS_FRAMES, START)
for i in range(START, END + 1):
    ok, bgr = cap.read()
    if not ok: break
    if (i - START) % STEP: continue
    base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    # subtle cinematic grade: slight darken + vignette
    base = Image.blend(base, Image.new("RGBA", base.size, INK + (255,)), 0.18)
    glow = Image.new("RGBA", base.size, (0, 0, 0, 0)); gd = ImageDraw.Draw(glow)
    top = Image.new("RGBA", base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(top)
    Hm = track.homography_at(i, inverse=True)
    H = None if Hm is None else np.asarray(Hm)

    # court lines with glow
    if H is not None:
        for a, b in SEGS:
            P = proj(H, np.array([[a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t] for t in np.linspace(0, 1, 40)]))
            if P is None: continue
            pts = [tuple(p) for p in P]
            gd.line(pts, fill=LINE + (40,), width=int(5 * K))
            d.line(pts, fill=LINE + (200,), width=max(2, int(2 * K)))
        net = proj(H, np.array([[-0.9, L / 2], [W + 0.9, L / 2]]))
        if net is not None: d.line([tuple(p) for p in net], fill=(255, 255, 255, 120), width=max(1, int(1.5 * K)))

    # players: corner brackets
    for p in players.get(i, []):
        near = (p.get("foot_m") or [0, 24])[1] > L / 2
        col = NEAR if near else FAR
        x0, y0, x1, y1 = p["box_px"]; k = min(x1 - x0, y1 - y0) * 0.22; lw = max(2, int(2.5 * K))
        for cx, cy, dx, dy in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
            d.line([(cx, cy), (cx + dx * k, cy)], fill=col + (255,), width=lw)
            d.line([(cx, cy), (cx, cy + dy * k)], fill=col + (255,), width=lw)
        gd.ellipse([x0, y1 - 6 * K, x1, y1 + 6 * K], fill=col + (110,))
        pill(d, x0, max(0, y0 - int(30 * K)), "NEAR" if near else "FAR", col, F_XS)

    # ball comet trail with colour gradient
    n = 20
    pts = [ball.get(k) for k in range(i - n, i + 1)]
    for k in range(1, len(pts)):
        if pts[k] and pts[k - 1]:
            t = k / (len(pts) - 1); col = grad(1 - t)
            gd.line([tuple(pts[k - 1]), tuple(pts[k])], fill=col + (int(60 + 140 * t),), width=int((3 + 9 * t) * K))
            d.line([tuple(pts[k - 1]), tuple(pts[k])], fill=col + (int(90 + 165 * t),), width=max(1, int((1 + 3 * t) * K)))
    if pts[-1]:
        cx, cy = pts[-1]; r = 5 * K
        gd.ellipse([cx - 2.5 * r, cy - 2.5 * r, cx + 2.5 * r, cy + 2.5 * r], fill=BALL + (140,))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 255, 255, 255), outline=BALL + (255,), width=max(1, int(2 * K)))

    # bounce ripples (court plane) + label
    for b in bounces:
        age = i - b["frame"]
        if 0 <= age < 36 and H is not None and b["court_position_m"] and b["position_px"]:
            txt, col = call_of(b); cx, cy = b["court_position_m"]
            for ring_k in (0, 8):
                a_ = age - ring_k
                if 0 <= a_ < 20:
                    rr = 0.2 + a_ * 0.06
                    ring = proj(H, np.array([[cx + rr * np.cos(t), cy + rr * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 48)]))
                    if ring is not None:
                        al = int(255 * (1 - a_ / 20))
                        gd.polygon([tuple(p) for p in ring], outline=col + (al,), width=int(6 * K))
                        d.polygon([tuple(p) for p in ring], outline=col + (al,), width=max(2, int(2 * K)))
            dot = proj(H, np.array([[cx, cy]]))
            if dot is not None:
                px, py = dot[0]; rr = 4 * K
                d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=col + (255,))
                if age < 30 and not any(0 <= i - b2["frame"] < age for b2 in bounces):
                    pill(d, px + int(14 * K), py - int(40 * K), f"BOUNCE · {txt}", col, F_XS)

    # minimap card
    glass(d, [mx, my, mx + mw, my + mh], r=12, a=200)
    d.text((mx + int(12 * K), my + int(10 * K)), "COURT MAP", font=F_XS, fill=MUTED + (255,))
    for a, b in SEGS:
        d.line([mp(*a), mp(*b)], fill=LINE + (200,), width=max(1, int(1.2 * K)))
    d.line([mp(-0.5, L / 2), mp(W + 0.5, L / 2)], fill=(255, 255, 255, 200), width=max(1, int(2 * K)))
    # measured 3D flight paths (ground track) for the active shot
    for sh in shots:
        fr = (sh["speed"].get("flight_review") or {})
        path = fr.get("path_m"); f0 = fr.get("first_frame", sh["frame"])
        if path and f0 <= i <= f0 + len(path) + 20:
            m = min(len(path), i - f0 + 1)
            for k in range(1, m):
                (x0_, y0_, _), (x1_, y1_, _) = path[k - 1], path[k]
                d.line([mp(x0_, y0_), mp(x1_, y1_)], fill=grad(k / max(1, len(path))) + (255,), width=max(2, int(2.5 * K)))
    r = rally_at(i)
    if r:
        for b in bounces:
            if r["start_frame"] - 2 <= b["frame"] <= i and b["court_position_m"]:
                _, col = call_of(b); px, py = mp(*b["court_position_m"]); age = i - b["frame"]
                if age < 12: rr = (6 + age * 1.3) * K; d.ellipse([px - rr, py - rr, px + rr, py + rr], outline=col + (int(255 * (1 - age / 12)),), width=max(1, int(1.5 * K)))
                rr = 3.5 * K; d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=col + (255,))
    for p in players.get(i, []):
        if p.get("foot_m"):
            near = p["foot_m"][1] > L / 2; col = NEAR if near else FAR
            px, py = mp(min(max(p["foot_m"][0], -1), W + 1), min(max(p["foot_m"][1], -2), L + 2)); rr = 5 * K
            d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=col + (255,), outline=(255, 255, 255, 255), width=max(1, int(K)))

    # brand tag (top-left)
    bx, by = int(20 * K), int(20 * K)
    glass(d, [bx, by, bx + int(250 * K), by + int(50 * K)], r=12, a=190)
    d.text((bx + int(14 * K), by + int(9 * K)), "Teniq-1", font=F_L, fill=TEXT + (255,))
    d.text((bx + int(90 * K), by + int(10 * K)), "Lite · analysis overlay", font=F_XS, fill=TEXT + (255,))
    d.text((bx + int(90 * K), by + int(26 * K)), "measured values only", font=F_XS, fill=MUTED + (255,))

    # speed card (bottom-left) — only published speeds with their range
    live = [sh for sh in shots if 0 <= i - sh["frame"] < 75]
    cx0, cy1 = int(20 * K), h - int(20 * K)
    cw, ch = int(300 * K), int(118 * K)
    glass(d, [cx0, cy1 - ch, cx0 + cw, cy1], r=14, a=205)
    d.text((cx0 + int(16 * K), cy1 - ch + int(12 * K)), "SHOT SPEED", font=F_XS, fill=MUTED + (255,))
    if live:
        sh = live[-1]; v = sh["speed_kmh"]; lo, hi = sh["speed"]["range_kmh"]
        d.text((cx0 + int(16 * K), cy1 - ch + int(28 * K)), f"{v:.0f}", font=F_XL, fill=TEXT + (255,))
        tw = d.textlength(f"{v:.0f}", font=F_XL)
        d.text((cx0 + int(22 * K) + tw, cy1 - ch + int(44 * K)), "km/h", font=F_M, fill=MUTED + (255,))
        nc = sh["speed"].get("net_clearance_m")
        if nc is not None:
            d.text((cx0 + int(170 * K), cy1 - ch + int(34 * K)), "NET CLEARANCE", font=F_XS, fill=MUTED + (255,))
            d.text((cx0 + int(170 * K), cy1 - ch + int(50 * K)), f"{nc:.1f} m", font=F_L, fill=TEXT + (255,))
        # range bar on a 0–200 km/h scale
        x0b, x1b, yb = cx0 + int(16 * K), cx0 + cw - int(16 * K), cy1 - int(16 * K)
        sc = lambda kmh: x0b + (x1b - x0b) * min(max(kmh / 200, 0), 1)
        d.rounded_rectangle([x0b, yb - 2 * K, x1b, yb + 2 * K], radius=int(2 * K), fill=(255, 255, 255, 40))
        d.rounded_rectangle([sc(lo), yb - 3 * K, sc(hi), yb + 3 * K], radius=int(3 * K), fill=NEAR + (255,))
        rr = 5 * K; xv = sc(v); d.ellipse([xv - rr, yb - rr, xv + rr, yb + rr], fill=(255, 255, 255, 255))
        rt = f"range {lo:.0f}–{hi:.0f} km/h"
        d.text((x0b, yb - int(22 * K)), rt, font=F_XS, fill=MUTED + (255,))
    else:
        d.text((cx0 + int(16 * K), cy1 - ch + int(30 * K)), "—", font=F_XL, fill=MUTED + (255,))
        d.text((cx0 + int(16 * K), cy1 - int(30 * K)), "published only when the 3D fit passes", font=F_XS, fill=MUTED + (255,))

    # status pills (bottom, next to card)
    px_ = cx0 + cw + int(12 * K); py_ = cy1 - int(30 * K)
    px_ += pill(d, px_, py_, "COURT TRACKED" if H is not None else "COURT LOST", IN_C if H is not None else OUT_C, F_XS) + int(8 * K)
    pill(d, px_, py_, f"{i / fps:5.2f} s · frame {i}", LINE, F_XS, dot=False)

    glow = glow.filter(ImageFilter.GaussianBlur(6 * K))
    img = Image.alpha_composite(Image.alpha_composite(base, glow), top).convert("RGB")
    img = img.resize((OW, int(h * OW / w)), Image.LANCZOS)
    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    if writer is None:
        writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps / STEP, (frame.shape[1], frame.shape[0]))
    writer.write(frame)
writer.release()
print("wrote", OUT)
