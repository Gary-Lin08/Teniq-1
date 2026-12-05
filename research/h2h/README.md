# Offline head-to-head annotation and scoring

Implements `docs/swingvision-head-to-head.md`. All bundled videos/events/results
are absent or explicitly synthetic; no real commercial-app result is asserted.
Python commands below use `/opt/miniconda3/bin/python3` from the workspace root.
No training, network, downloads, third-party script execution or installs needed.

## Label independently

Open `h2h/label.html` directly with a browser using `file://`. Select the shared
main video, enter its **encoded timeline fps**, and enter an annotator ID. Never
load either system's outputs into an annotator's session. Arrow keys step frames,
Shift steps ten, H marks a hit, B marks a bounce, Space plays/pauses; playback is
0.25×/0.5×/1×. Inputs suppress shortcuts. The frame counter is
`round(currentTime * fps)`, zero based; browser seeking is timestamp based, so
verify the recording's actual fps and contact frame visually. Variable-frame-rate
video needs a shared constant-frame-rate time basis prepared before annotation.
Changing fps does not reinterpret existing event frames.

Use the editor for player, preceding stroke (also for bounces), rally ID, tags and
optional radar speed in km/h. Assign a stable rally ID to **every** truth event;
real rally clusters, rather than artificial fixed-duration segments, determine
F1 intervals. Main-video mode preserves existing calls and only permits judging
calls through line-camera mode. Each annotator's draft autosaves to this browser's
localStorage; file-URL storage is browser dependent, errors are shown. Export
regularly, particularly before a new session/import. No video bytes enter storage
or exported JSON. Only one current draft is retained; use separate browser
profiles for two annotators and export each independently.

Load a line video in line-camera mode. Enter its encoded fps and clap offset:

```
offset_seconds = main_clap_seconds - line_clap_seconds
main_time_seconds = line_time_seconds + offset_seconds
```

These settings persist per line-video filename. The nearest main bounce within
0.15 s can be found automatically; equal-distance ties require explicit choice.
Alternatively select an existing main bounce explicitly (useful when correcting
an imperfect alignment). Enter call/distance/line and press B or Save. It updates
that **existing** event and appends a `line_observations` provenance record with
camera filename, camera frame/fps, offset and mapped main time. No duplicate
bounce is created. Latest observation supplies the top-level call; earlier camera
observations remain for human review. A second camera can use its own offset.
Slow-motion files stretched by the phone's export need real-time conversion
before a single additive offset aligns the whole clip; capture fps is not always
encoded playback fps. Keep original camera files as evidence.

## Sidecar contract

The public amateur-bench top-level metadata (`video`, `fps`, `n_frames`, `width`,
`height`, `frame_offset`, `annotator`, `created`, `policy_version`, `notes`, `events`)
is retained. Import accepts legacy sidecars with only fps/events. Label frames
always refer to the original main timeline; the editor rejects nonzero
`frame_offset`. Scoring requires identical fps/video/frame_offset between inputs.
Frame zero is the beginning of the shared main video.

```json
{
  "video": "shared.mp4", "fps": 60, "frame_offset": 0,
  "events": [{
    "id": "bounce-1", "frame": 90, "label": "B", "tag": null,
    "tags": [], "player": "near", "stroke": "FH", "rally_id": "point-001",
    "call": "in", "distance_band": "0-10 cm", "line": "baseline",
    "call_source": "line_camera", "line_observations": []
  }]
}
```

Labels are H/B (scorer additionally normalizes HIT/SHOT/S/BOUNCE); players near/far;
strokes FH/BH/volley/smash/serve; tags serve/toss/dead/offscreen; calls in/out/cannot
tell; distance bands `0-10 cm`, `10-30 cm`, `>30 cm`; lines baseline/sideline/service
line. Missing optional metadata is allowed and reported as unknown where relevant.
An optional `speed_kmh` on a truth hit is the radar reference; on a system hit it
is the predicted speed. Event IDs must be unique strings if supplied. The JSON
literal `EXPORT_SCHEMA` in HTML is checked against `common.SCHEMA` by tests.
Top-level and event extensions are retained on import. Predictions use this same
sidecar; no hidden separate JSON conversion is required.

## Agreement and third-person adjudication

```
/opt/miniconda3/bin/python3 h2h/agreement.py annotator_a.json annotator_b.json --report h2h/agreement.json
```

The report contains per-class event F1 using joint greedy matching, call agreement
and Wilson CI over matched bounces **judged in/out by both**, and an explicit
queue of every disagreement, including frame, class, tags, metadata, uncertain
calls, observation evidence and unmatched events. Agreement uses all tags (no
exclusion). Event F1 is symmetric; P/R describe A relative to B, not accuracy
against a known truth. Exact agreements merge automatically.

Create a decisions file using the report's `input_hashes` verbatim:

```json
{
  "input_hashes": {"a": "copy full report hash", "b": "copy full report hash"},
  "adjudicator": "third-person-id",
  "decisions": [
    {"id": "pair:0:0", "choose": "a"},
    {"id": "a:1", "choose": "delete"},
    {"id": "b:2", "choose": "event", "event": {"frame": 100, "label": "H", "rally_id": "point-001"}}
  ]
}
```

Valid choices are a/b (existing side), delete, or event with a complete replacement
object. Every queue item needs exactly one decision. Missing, duplicate, unknown
or stale decisions fail. The merged sidecar records the decisions and input hashes (SHA-256 of canonicalized validated JSON, not raw whitespace).

```
/opt/miniconda3/bin/python3 h2h/agreement.py annotator_a.json annotator_b.json --report h2h/agreement.json --decisions h2h/decisions.json --merged h2h/adjudicated.json
```

## Score the frozen systems

```
/opt/miniconda3/bin/python3 h2h/score.py h2h/tests/truth.json h2h/tests/system_a.json h2h/tests/system_b.json --output h2h/examples/synthetic_results --bootstrap 2000 --seed 1729
```

Writes Markdown plus JSON and prints the table. NumPy/SciPy are required and are
already available in the specified interpreter. Output prefixes' parent directory
must exist. The example is synthetic and intentionally includes errors.

* Matches are computed **once jointly over H and B**: nearest frame difference,
  same-class tie break, prediction frame, truth frame, input indices. Tolerance is
  `round(0.15 * fps)` frames, including the boundary, following Python rounding.
  Wrong-class matches create predicted-class FP and truth-class FN; neither event
  can be rematched. Candidate generation uses a temporal window to avoid a full
  cross-product when events are sparse.
* Exclusions happen **after** matching. Main excludes truth serve/toss/dead/offscreen;
  a prediction matched to excluded truth is ignored. Tagged and all-event rows
  are reported separately. Unmatched predictions use their own tags for strata.
  The protocol's four tags are used; the benchmark's optional far/replay
  exclusions are not enabled by default here.
* Stroke rows include all tags, allowing serve reporting. Correct-class matches
  are attributed to the **truth** stroke, so this is detection conditional on
  stroke, not stroke classification. Unmatched FPs use their predicted stroke;
  absent bounce preceding-stroke labels appear in `stroke:unknown`. Do not infer
  stroke-specific bounce results if the truth has not been annotated that way.
* Accuracy within 10 cm uses the first band; within 30 cm uses the first two
  bands cumulatively. Only judged in/out truth bounces enter the denominator.
  Missing detections, missing calls and predicted cannot-tell calls are incorrect;
  they are also reported separately. Truth cannot-tell is excluded from both
  systems. Missing distance bands do not enter either distance slice. Main/tagged
  calls have separate rows. Truth calls lacking `call_source=line_camera` raise
  a provenance warning in the report; the tool cannot verify human camera review.
* False-out is true in / predicted out; false-in is true out / predicted in. These
  raw counts, Wilson rates over judged balls, and rally-bootstrap count intervals
  are in JSON; the Markdown table shows counts and bootstrap intervals. Missing
  calls belong to neither false-call count but remain accuracy failures.
* Precision, recall and call accuracy use Wilson 95% intervals. F1 uses 2,000
  seeded whole-rally bootstrap draws by default (100–10,000 allowed). Contributions
  are assigned by truth rally; an unmatched FP uses the temporally nearest truth
  rally. Matching stays fixed across bootstrap resamples. Missing rally IDs or
  fewer than two contributing rallies produce null intervals with a warning or
  table notation, never fabricated independent-event intervals. Empty P/R
  denominators yield null; empty F1 is zero by benchmark convention.
* Optional speed MAE compares km/h on matched hits with radar/predicted speed,
  excludes main tags, reports missing reference coverage, and uses whole-rally
  bootstrap 95% intervals. Missing-speed events cannot contribute to MAE.
* Exact two-sided McNemar compares A-only/B-only correct calls on **the same**
  judged truth balls, including missing system detections as failures. Each
  distance slice has its own n. Below 100 judged main near-line balls in a slice,
  the report suppresses its superiority statement. At n≥100, it only prints a
  wins line for an exact unadjusted p<0.05. McNemar assumes independent balls;
  rally correlation and two nested tests limit interpretation. No model selection
  or training is performed by these tools.

## Import the commercial app's actual export

```
/opt/miniconda3/bin/python3 h2h/import_app.py h2h/examples/app_synthetic.csv h2h/examples/app_mapping.json h2h/examples/app_events.json
```

Adapt `app_mapping.json` to **observed** headers and value vocabulary; its example
headers are invented. There is no automatic header, event type, unit, missing-call,
or stroke guessing. Every referenced source column must exist. Map exactly one
of `frame` or `time_seconds`, plus label. The default required fields additionally
include stroke for H and call for B. An explicitly narrower `required_fields`
(e.g. `["label"]`) is permitted for an event-only export and is recorded in the
output provenance; it does not invent missing calls. Each enum requires an
explicit `value_maps` (identity maps included); unknown values fail. `constants`
may explicitly supply a field (e.g. H for a hit-only export); it cannot also be a
column. Blank optional cells remain absent. CSV/TSV delimiters and encoding are
explicit; no sniffing. `frame_origin: 1` converts a one-based app frame column;
`time_offset_seconds` maps the app timeline onto the shared main video;
`speed_to_kmh` explicitly converts the speed unit (example mph × 1.609344).
`tags_separator` is required for a tags column.

XLSX is parsed without installing Excel libraries. The mapping requires `sheet`
when more than one sheet exists. It supports numeric, shared-string and inline
string cells and cached formula values; a formula without a cached result fails.
Export literal values or CSV for formulas requiring recalculation. Numeric time
cells must already represent seconds; Excel date fractions and clock strings
require an explicit prior conversion. Legacy binary XLS is unsupported. Workbooks
are capped at 20 MB uncompressed. No macros/formulas or third-party scripts run.

## Tests

```
/opt/miniconda3/bin/python3 -m unittest discover -s h2h/tests -v
```

Tests use synthetic JSON fixtures, 40 seeded matching comparisons against the
workspace's own `bench/event_score.py` (not a third-party script), all requested
metric types, tag order, sample gates at 99/100, CI behavior, adjudication,
CSV/XLSX mapping and failures. HTML structure is checked with a strict nesting
parser plus lxml; its schema literal is parsed and compared. Node runs the actual
inline JavaScript in a headless minimal DOM adapter to exercise export, autosave,
frame stepping, hit/bounce conversion and line linking, and feeds its exported
JSON directly into the Python scorer. This is not a browser codec/visual test.
Real video decoding, variable-fps seeking and browser file-localStorage behavior
still need an annotator's device check. No browser package is installed.
