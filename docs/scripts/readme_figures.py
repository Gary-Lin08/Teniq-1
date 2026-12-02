"""Generate the README banner and pipeline figures (light + dark) in a plain research style."""
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
FONT = "-apple-system, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
THEMES = {
    "light": dict(bg="#FFFFFF", ink="#111418", sub="#57606A", rule="#D0D7DE", soft="#F6F8FA", accent="#0B6B45", accent_soft="#E8F3EE"),
    "dark": dict(bg="#0D1117", ink="#E6EDF3", sub="#8B949E", rule="#30363D", soft="#161B22", accent="#3FB27F", accent_soft="#12261D"),
}


def banner(t):
    W, H = 1200, 280
    # court in perspective (simple line art)
    court = """
    <g fill="none" stroke="{accent}" stroke-width="1.6">
      <path d="M760 248 L1150 248 L1078 92 L832 92 Z"/>
      <path d="M799 248 L850 92 M1111 248 L1060 92"/>
      <path d="M813 205 L1097 205 M842 125 L1068 125"/>
      <path d="M955 205 L955 125"/>
    </g>
    <path d="M818 158 L1092 158" stroke="{ink}" stroke-width="2"/>
    <path d="M1032 236 Q 975 30 905 112" fill="none" stroke="{ink}" stroke-width="1.4" stroke-dasharray="3 5"/>
    <circle cx="905" cy="112" r="5" fill="{accent}"/>
    <ellipse cx="905" cy="112" rx="15" ry="4.5" fill="none" stroke="{accent}" stroke-width="1.2"/>
    <text x="922" y="104" font-family="{mono}" font-size="11" fill="{sub}">bounce</text>
    <text x="1040" y="232" font-family="{mono}" font-size="11" fill="{sub}">60 km/h [48, 74]</text>
    """.format(**t, mono=MONO)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Teniq-1: open models and benchmarks for tennis video analysis, by Cerebel">
  <rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="12" fill="{t['bg']}" stroke="{t['rule']}"/>
  <text x="56" y="70" font-family="{MONO}" font-size="12" letter-spacing="2" fill="{t['accent']}">CEREBEL · MODEL FAMILY</text>
  <text x="54" y="148" font-family="{FONT}" font-size="76" font-weight="700" letter-spacing="-2" fill="{t['ink']}">Teniq-1</text>
  <text x="56" y="188" font-family="{FONT}" font-size="20" fill="{t['ink']}">Open models and benchmarks for tennis video analysis</text>
  <text x="56" y="218" font-family="{FONT}" font-size="15" fill="{t['sub']}">Court · ball · players · bounces · line calls · 3D speed, each reported with its uncertainty</text>
  <g font-family="{MONO}" font-size="12" fill="{t['sub']}">
    <text x="56" y="248">Teniq-1-Lite <tspan fill="{t['accent']}">open weights</tspan>   ·   Teniq-1-Pro   ·   Apache-2.0 code</text>
  </g>
  <line x1="720" y1="40" x2="720" y2="240" stroke="{t['rule']}"/>
  {court}
</svg>
"""


def pipeline(t):
    W, H = 1200, 330
    def box(x, y, w, h, tag, title, sub, key=False):
        fill = t["accent_soft"] if key else t["soft"]
        stroke = t["accent"] if key else t["rule"]
        lines = "".join(f'<text x="{x+16}" y="{y+68+i*17}" font-family="{FONT}" font-size="12" fill="{t["sub"]}">{s}</text>' for i, s in enumerate(sub))
        return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}"/>'
                f'<text x="{x+16}" y="{y+24}" font-family="{MONO}" font-size="10.5" letter-spacing="1.2" fill="{t["accent"] if key else t["sub"]}">{tag}</text>'
                f'<text x="{x+16}" y="{y+47}" font-family="{FONT}" font-size="15" font-weight="600" fill="{t["ink"]}">{title}</text>' + lines)
    e = f'fill="none" stroke="{t["sub"]}" stroke-width="1.3" marker-end="url(#a)"'
    parts = [
        f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{t["sub"]}"/></marker></defs>',
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="12" fill="{t["bg"]}" stroke="{t["rule"]}"/>',
        f'<text x="32" y="38" font-family="{MONO}" font-size="11" letter-spacing="1.5" fill="{t["sub"]}">FIGURE 1 · TENIQ-1 ANALYSIS PIPELINE</text>',
        # edges
        f'<path d="M132 165 C 160 165 160 85 188 85" {e}/>', f'<path d="M132 165 L 188 165" {e}/>', f'<path d="M132 165 C 160 165 160 245 188 245" {e}/>',
        f'<path d="M378 85 C 410 85 410 165 440 165" {e}/>', f'<path d="M378 165 L 440 165" {e}/>', f'<path d="M378 245 C 410 245 410 165 440 165" {e}/>',
        f'<path d="M610 165 L 662 165" {e}/>', f'<path d="M378 70 C 560 40 740 50 762 118" {e}/>',
        f'<path d="M862 165 L 914 165" {e}/>', f'<path d="M1006 197 L 1006 236" {e}/>',
        box(32, 133, 100, 64, "INPUT", "Video", ["any phone"]),
        box(188, 50, 190, 72, "COURT", "Keypoints + geometry", ["per-frame camera"]),
        box(188, 130, 190, 72, "BALL", "TrackNet heatmaps", ["physics-aware cleaning"]),
        box(188, 210, 190, 72, "PLAYERS", "Near + far detection", ["court-aware tracking"]),
        box(440, 130, 170, 72, "EVENTS", "Hits · bounces", ["sub-frame timing"]),
        box(662, 118, 200, 96, "3D FLIGHT FIT", "Gravity · drag · spin", ["speed, landing, net clearance", "with calibrated ranges"], key=True),
        box(914, 133, 186, 64, "LINE CALLS", "In · out · uncertain", []),
        box(914, 236, 186, 64, "OUTPUT", "analysis.json", []),
        f'<text x="32" y="312" font-family="{FONT}" font-size="12" fill="{t["sub"]}">Every stage reports when it is unsure; later stages withhold a number instead of guessing.</text>',
    ]
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Teniq-1 pipeline: video to court, ball and players, then events, then a 3D flight fit, then line calls and analysis.json">' + "".join(parts) + "</svg>\n"


for name, t in THEMES.items():
    (OUT / f"banner-{name}.svg").write_text(banner(t))
    (OUT / f"pipeline-{name}.svg").write_text(pipeline(t))
print("ok")
