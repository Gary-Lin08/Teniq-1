# Teniq analysis engine

A Python 3.11+ package for local tennis video analysis and game-level benchmarks. It produces frame-indexed ball and player observations, court calibration, shot and bounce measurements, and a reviewable match timeline.

## Run

Install the package in an environment with a compatible PyTorch and TorchVision pair. From the repository root, an environment with the dependencies already available can run the source directly with `PYTHONPATH=engine python3 -m tennis_engine`.

```sh
tennis-engine analyze match.mp4 -o engine/outputs/match \
  --weights engine/runs/tracknet/best.pt --court-weights engine/runs/court/best.pt \
  --event-weights engine/runs/events/best.pt --device auto --overlay

tennis-engine benchmark-tracknet --data /tmp/tracknet/dataset/Dataset \
  --weights engine/runs/tracknet/best.pt --split test -o /tmp/tennis-benchmarks/tracknet
```

`analyze` draws a progress bar for each stage on stderr, with frame counts, frames per second, elapsed and remaining time, then prints a short summary of what was found. Add `--json` to print the result as one JSON line on stdout instead, and `--no-progress` to turn the bars off.

See [TRAINING.md](TRAINING.md) for training, resuming and transferring checkpoints.

## Analysis stages

- **Ball**. OpenCV streams decoded frames. An independently implemented TrackNet encoder–decoder follows the convolution and pooling schedule in Table II of Huang et al. Three chronological RGB frames at 640×360 form nine input channels. The network emits one logit per pixel for the newest frame. Training uses Gaussian targets and weighted binary cross-entropy with logits. The original paper quantized the heatmap as 256 classes. [TrackNet paper](https://arxiv.org/abs/1907.03698)
- **Players**. TorchVision Faster R-CNN MobileNetV3-Large FPN filters COCO detections for people. Projected box footpoints must be within 4 m of the doubles sidelines and 8 m beyond the baselines. The engine selects at most one player per court half and uses greedy IoU matching across short gaps. Without calibration, it favors up to two persistent tracks by box size and how low their feet are in the image. Detector inference uses CPU when TrackNet runs on MPS. The engine checks the Torch cache by default. `--player-weights` supplies a local COCO_V1 state dict, `--download-detector` enables TorchVision's download, and `--no-players` skips this stage. [TorchVision model reference](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html)

### Court

The planar court template defines the 14 doubles, singles and service-line keypoints in metres. Its origin is the far-left doubles corner, with X increasing to the right and Y toward the near baseline. The court model predicts per-keypoint heatmaps from a single 640×360 frame. Confident correspondences feed RANSAC, followed by geometric and reprojection checks. The analysis smooths projected corner trajectories, rejects isolated jumps and limits interpolation to short gaps within detected camera segments. Hard scene changes reset the court fit, player association and temporal ball context. [ITF Rules of Tennis](https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf#page=5)

`CourtTrack.homography_at(frame)` maps source pixels to court metres. Bounce projection and the video overlay use the transform for the event or overlay frame. Frames without a supported fit carry no court projection. The fixed-camera path acquires a Hough calibration per camera segment when court weights are absent. Use court weights for panning and zooming views.

For a fixed view with incomplete or ambiguous lines, supply `--calibration court.json` or `--corners` followed by eight pixel coordinates. The corner order is far-left, far-right, near-right, near-left. Select the sidelines the corners refer to through `corner_lines` in JSON or `--corner-lines` on the command line. Use the outer edge of each line. The coordinates anchor the opening view. In landmark replay, the selected frame anchors its camera scene.

When a near corner is off screen, as with a phone behind the baseline, `--court-points NAME=X,Y ...` accepts four or more visible named landmarks, or the same marks as a `points_px` object in calibration JSON. Use source-resolution coordinates from the opening frame and spread the points across both court axes. The fit uses every point and refuses duplicate, non-finite, out-of-frame, collinear or ill-conditioned marks, a folded projected court, and sets whose reprojection RMS exceeds 5 px at 1280×720 (scaled by image diagonal). The marks and RMS are saved in `court_landmark_fit`, and the terminal summary prints the RMS. With exactly four points the RMS is zero even for wrong marks: it is a fit residual, not an accuracy measurement.

Landmark names: `far_left_doubles`, `far_right_doubles`, `near_right_doubles`, `near_left_doubles`, the same four ending in `_singles`, `far_left_service`, `far_right_service`, `near_right_service`, `near_left_service`, `far_service_t`, `near_service_t`, and `net_centre_ground` where the net meets the ground at the centre. Net tape and post tops are not on the court plane. `--corners`, `--court-points` and `--calibration` are mutually exclusive; `--corner-lines` and `--court-rms-px` apply only to corners.

```sh
teniq analyze match.mp4 -o out/ --overlay \
  --court-points far_left_doubles=270,155 far_right_doubles=706,166 \
  near_left_service=176,398 near_right_service=805,411
```

Automatic calibration from a low phone can confuse distant lines (see the [phone sweep](BENCHMARKS.md#phone-behind-baseline-court-calibration)); mark visible landmarks when the overlay shows the court in the wrong place.

When camera motion is detected, the engine tracks manual anchors and accepted automatic fits in fixed-camera mode. It follows static features with optical flow, masks detected players and the ball, then refines the projected court against adaptive paint ridges. It checks alignment in source pixels, excluding player boxes and off-screen samples. Each retained frame needs a median of at most 3 px, at least 55% of samples within 4 px, and support on the sufficiently visible lines. Empty segments mark tracking gaps so the overlay, bounce positions and calls stop there. Paint-verified landmarks are tracked even in a stationary view. A stationary view with unverified manual landmarks can still use the manual override. Landmark replay reuses available ball and player observations.

```json
{
  "corner_lines": "doubles",
  "corners_px": [[420, 155], [860, 155], [1100, 575], [180, 575]]
}
```

`--court-kind` independently selects singles or doubles boundaries for rally bounce calls. The default is singles. A rally uses the selected outer court lines. The first bounce after an identified serve uses the diagonal service box bounded by the singles sideline, service line, center service line and net. Server foot position must identify both the baseline end and lateral half. A footpoint within 0.15 m of the center has unresolved lateral side. With unresolved context, the outer-court result remains available as a broad boundary check and `measurement.context` is `unknown` with a reason. Scoring ignores a broad in-call as evidence of a successful serve.

Line calls fit incoming and outgoing image trajectories around the detected bounce. The fit uses linear horizontal motion and quadratic vertical motion, excludes interpolated observations, and can discard an outlier from either flight. When the two fits support a common contact time near the detected frame, the engine projects the refined ball position through the court homography at that time. The integer `frame` still indexes the detected event. The refined pixel and time appear in `position_px` and `time_s`, and `measurement.localization_evidence` records the method and any fallback reason.

The 3D flight fit can supply a subframe contact and a 2×2 court-metre covariance in `bounce.trajectory`. When it gives a tighter position than the image fit, the line call uses that covariance along the boundary normal. A learned event keeps its frame and method when measurements are fused. A supported contact without a nearby event is added as `trajectory_3d` if it lies within 3 m of the selected court boundaries. A rebound needs observations on both sides. A terminal crossing needs a detection within 0.75 frames. A separate local fit can verify an image-trajectory kink when the hit event is missing. The fit's confidence measures residual and covariance support.

Signed distance is positive inside, zero on the boundary, and negative outside. Outside a corner it is the negative Euclidean distance to that corner. The engine propagates trajectory intersection covariance and court residual through the homography Jacobian and onto the nearest boundary normal. A frame-snapped fallback adds timing variance from the local observed ball velocity and a uniform one-frame timing error. The fallback requires a measured bounce observation and usable velocity. The fit excludes interpolated observations and observations below the trajectory quality threshold. `--line-k` controls the multiplier and `--line-uncertainty-m` sets an optional minimum half-width.

The limits in `tennis_engine/line_call_limits.json` define close calls and unreliable measurements. The challenge strip includes calls within 30 cm of the boundary with an interval half-width of at most 50 cm. The engine issues `uncertain` only when such an interval touches or crosses the boundary. It withholds calls for wider or ambiguous intervals and for projections that stretch more than 20 cm per pixel at the reference resolution of 1280×720. Whenever an interval can be estimated, the report retains its sigma and records the reason for withholding the call in `measurement.evidence.reason`.

`analyze --ball-sigma /path/to/ball_sigma.json` loads a checkpoint-matched validation fit. The engine also looks for `ball_sigma.json` in `MODELS_DIR` when the analysis option is omitted. Without a usable fit, the engine uses `(1 + 6 × (1 − heatmap_peak)) × source_width / 1280` pixels per image axis and marks the interval evidence `ball_sigma_uncalibrated`. Smoke calibrations are flagged in analysis warnings.

A learned fit supplies median segment inlier reprojection RMS. A Hough fit supplies inlier projected-line distance to image ridges from its calibration frame. Cropped views can lead Hough to select the wrong court lines. A small ridge residual does not validate line identity. For manual corners, use `--court-rms-px` only with an independently measured reprojection RMS. Without RMS or an observed ball confidence, the engine can still report position and signed distance when calibrated. The call and sigma are null and include a reason.

### Events

With event weights, `analyze --recover-hits` enables an experimental second pass. It keeps the original strokes and can add a pair of alternating contacts between them, or a high-confidence near-side contact when there is time for a missing return. It checks observed turns, separation, nearby bounce proposals and player reach when boxes are available. A recovered hit carries `event_evidence.reason = "recovered_turn"`. Review these events before relying on derived rally or scoring changes. The option defaults to off. See the [development replay](BENCHMARKS.md#experimental-hit-recovery).

With `--event-weights`, a temporal CNN scores each frame as none, hit or bounce from nearby ball positions, motion features, visibility and confidence. It can also use the frame-specific court projection. Local peaks compete in non-maximum suppression. Learned hit candidates can be reported without a player ID. If a player track is available, the engine attempts attribution using nearby boxes. The existing upward-kink bounce detector and player-gated hit detector are used with a warning when ball weights are available and event weights are absent. Long visibility gaps, camera cuts, out bounces, repeated same-half bounces after an in bounce, or a projected reversal near the net can end an observed rally. The gap threshold is configurable with `--rally-gap-s`. A first identified serve fault remains unresolved unless a subsequent attempt matches the same observed server and service side without a cut. Double bounce can support the last hitter as the winner when the bounce is on the receiver's side. A confirmed out or suspected net finish can support the opponent as winner when the hitter and opposing track are both identified. These rules are vulnerable to missing hits, missed serve attempts, uncertain line constraints and track switches.

For the [web app](https://github.com/Gary-Lin08/tennis-ai-app), place native checkpoints at `MODELS_DIR/tracknet.pt`, `MODELS_DIR/court.pt` and `MODELS_DIR/events.pt`.

### Shot measurements

For each hit, the engine fits the observed ball pixels up to the next hit, camera cut, long tracking gap or second detected bounce, with a three-second cap. Each observation uses its frame's court homography to recover a pinhole camera with square pixels and a centered principal point. Observations inside court gaps and court-stationary detections are omitted. The two rotation constraints give the focal length or trigger a focal prior of one image width. A pose refinement aligns the camera to the visible court plane when needed.

The flight model uses gravity of 9.81 m/s² and quadratic drag with coefficient 0.00625 m⁻¹. Multistart fits compare free flight with a single ground-plane rebound and estimate bounded vertical restitution and horizontal speed retention. With an observed bounce, the engine can refit the incoming phase separately and reject isolated mistracks. If a long incoming flight fails the full fit, the engine can estimate launch from the first second when two fixed windows agree. Huber loss uses detector quality or confidence to weight the residuals. Launch height is bounded to 0.3–3.2 m and speed to 15–250 km/h. An attributed hitter constrains the launch point to within 3 m of their feet. A sufficiently constrained fit can assign an unattributed hit to the nearest tracked player within that radius.

`shots[].speed_kmh` is launch speed for `speed.kind = "launch"`. Optional `speed` fields provide a calibrated `range_kmh`, contact height and ground position, landing position when the crossing is supported, and ball-center clearance above an approximated net tape. The local geometry fit requires at least six tracked detections spanning 0.25 s, an observation within 0.125 s of the hit, quality-scaled reprojection RMS at or below 3 px at 1280×720, and a pre-calibration interval half-width at or below 15% of speed for a standard local fit. The speed stays null on abstention. `speed.evidence.reason` records `too_few_detections`, `court_untracked`, `fit_residual`, `ambiguous_depth` or `fps_unknown`.

A regularized drag-and-Magnus refit can update the reported launch speed when it improves the fit. The range combines the original fit and camera uncertainty with a 16% relative allowance calibrated on simulated mixed-spin shots. It contains the original range and can be wider than the local geometry threshold. Coverage on synthetic shots is reported in [Benchmarks](BENCHMARKS.md#synthetic-launch-speed).

`speed.average_to_bounce_kmh` uses the straight-line distance from contact height to the ground bounce divided by elapsed time. It uses the hitter's feet as a ground proxy when tracked, or the contact pixel projected through the 0.3–3 m height band. The range includes the court and detection uncertainty, contact height and one frame of timing uncertainty at each endpoint. The engine publishes `speed.average_to_bounce_range_kmh` when its full width is at most 20% of its midpoint. `speed.average_to_bounce_evidence` records the contact source or the reason the estimate was withheld. The rendered video displays launch speed when available and otherwise labels the average to bounce after landing.

The near and far court roles use player IDs 1 and 2 within each rally. `players[].players[].track_id` retains the detector's ID and `player_id` carries the optional court role. `shots[].hitter_evidence` records the source track and the distance for ball-flight attribution.

The engine retries person detection at decoded near-side contacts when the near player is missing. A unique reachable person with measured outgoing ball motion can supply a hitter observation at that contact. This pass runs after court, ball, event and 3D flight estimation.

TorchVision Keypoint R-CNN ResNet-50 FPN loads official COCO weights from the local Torch cache. It resizes a padded hitter crop and maps the keypoints back to source pixels. The engine samples poses at the hit and across about a fifth of a second on either side, within the same scene and neighboring events. It requires observed outgoing motion and withholds a type for low vertical rebounds or ball positions outside plausible racket reach.

First contact above the head from behind the baseline supports a serve. Later high contact supports an overhead. Contact near the net inside the singles sidelines, with no intervening bounce, supports a volley. Groundstrokes use the ball's lateral offset from the torso and the wrist path through the swing. The projected court direction supplies a right/left reference for each end when shoulder labels flip. Conflicting or insufficient swing evidence yields `unknown`. A clear serve grip or repeated consistent swing evidence can establish a track's handedness. `--default-hand` defaults to right and `--player-hand ID=left` overrides the inference for the configured player. Classification confidence reflects detection and pose support on the existing score scale and is not calibrated. Measured accuracy for forehands and backhands is in [stroke-type-benchmark.json](../models/benchmarks/stroke-type-benchmark.json).

```sh
tennis-engine label-shots --video match.mp4 --analysis /tmp/match/analysis.json --out /tmp/labels.json
tennis-engine benchmark-shots --labels /tmp/labels.json --analysis /tmp/match/analysis.json \
  --out /tmp/tennis-benchmarks/shots
```

The labeller prints a preview path for each candidate and saves accepted labels for resuming. The benchmark compares labelled frames to the prediction at the same frame, reports a confusion matrix and class precision and recall, and bootstraps groups of labelled shots by observed rally. There is no labelled shot set yet. Candidate labelling alone cannot measure missed hit recall.

### Score, placement and highlights

The score replays the observed points from love-all with standard tiebreak sets. Set count, no-ad and the initial server can be configured. The engine requires a stable two-player roster. A missing winner stops the score timeline at that point until a correction is available. Source footage that starts mid-match can only give a score relative to the observed opening. Court roles follow the near and far halves. Athlete identity across camera cuts and changes of ends remains unresolved.

Per-player stats count eligible samples, including for speed ranges, serve percentages, inferred winners and errors, placement grids and rally lengths. Forced and unforced errors are unavailable. Serve percentages exclude attempts with unknown outcomes. Placement counts in-court coordinates in the doubles frame, in separate grids for serves and forehands/backhands. Groundstroke depth is measured from the net. The service box ends at the service line, and the midpoint between the service line and baseline divides mid and deep. `--placement-bins X Y` controls grid resolution.

```sh
tennis-engine highlights --video match.mp4 --analysis /tmp/match/analysis.json --out /tmp/match-highlights
```

The exporter requires ffmpeg. It ranks observed rallies by shot count, peak reported shot speed, close line calls and inferred winner shots. It exports padded clips, a reel in rank order, and a chronological condensed match made from merged padded play intervals. The manifest records the inputs to ranking and the exported intervals. The overlay uses the frame-specific court, a confidence-weighted ball trail, bounce labels and distances, shot-speed labels, a minimap, and a score bug where the running score is known.

## Analysis contract

`analysis.json` validates against [the Pydantic models](tennis_engine/schema.py) and writes `tennis-engine.analysis.v3`. The Python reader accepts v1 and v2. It upgrades v1 static calibrations to a single segment and preserves existing event values. New measurements on legacy files remain unavailable until reanalysis.

| Field | Meaning |
|---|---|
| `video` | Decoded frame count and dimensions, nominal FPS and nominal duration. Use `--fps` if nominal metadata needs correction. |
| `court` | First available calibration for summary displays. |
| `court_segments` | Inclusive frame bounds, homography keyframes and fit quality. A single static keyframe applies to its segment. Multiple keyframes interpolate image corners within a segment. Tracked keyframes carry optional paint alignment, and segment quality records the median alignment and tracking gaps. Geometric keyframes with sufficient paint evidence also carry optional `reprojection` for line calls. Partial geometric fits carry `support_polygon_px`, a convex source-pixel region supported by visible lines. The engine withholds court positions and line calls outside it. Empty keyframe lists identify uncalibrated intervals. |
| `court_visibility` | The conventional automatic track uses a 65% clip-wide gate. A moving-camera clip can also report `visible` when it contains verified partial segments. `calibrated_fraction` is the share of frames with calibration evidence. Use the segment and keyframe records to locate calibrated frames and gaps. |
| `ball`, `players` | Frame-indexed ball observations and player tracks. Warm-up frames have null ball positions. Interpolations occupy a separate field with null detection confidence. Player observations retain track IDs and optionally report the near or far player ID. |
| `shots`, `bounces`, `rallies` | Detected event candidates and inclusive observed rally bounds. Each hit and bounce records its method and has a confidence field. A calibrated bounce includes court position. |
| `shots[].spin_rpm`, `shots[].spin`, `shots[].sidespin_rpm`, `shots[].sidespin` | Optional incoming-flight spin components in signed RPM, with a model-based range, axis, kind and evidence for each component. |
| `rally_stats`, `player_stats`, `rally_length` | Counts, distributions, placement and speed summaries with eligible sample counts. |
| `score`, `score_options`, `rally_overrides` | Replay of model or corrected outcomes. Each rally retains distinct model and effective values. |
| `warnings`, `overlay` | Missing stages or inputs and the optional relative path to the silent, fixed-FPS MP4. |

Frames are zero-indexed. Event times use nominal FPS and include the fitted fractional offset when bounce localization succeeds. `null` represents an unavailable measurement or stage. Empty lists and zero counts represent a stage that ran and produced no relevant detections. Player stages need court calibration and detector weights. Ball stages need a native TrackNet checkpoint. New measurements record an evidence method, model where applicable, detector support or uncertainty where available, and reasons for unavailable results.

### Measurement uncertainty

New reports include `numeric_uncertainty`, a map from numeric JSON paths to interpretation rules. Each `*` matches one array index or map key. A `see:` rule identifies the measurement's uncertainty object. A `none:` rule states why the field has no interval. Older v3 reports can omit this map and the new optional fields. Their existing ranges retain their original meaning.

An uncertainty object carries a `method`, a probability `level` such as 0.95, and the evidence population in `scope`. Scalar `interval` bounds have the same units as the measurement. For a 2D region, `covariance` is in squared measurement units and `ellipse_radius` is the calibrated Mahalanobis threshold. The ellipse is centered on the reported point. A null `level` carries a `reason`. Optional `model_sigma` describes the fitted core error scale with no percentile claim. The numeric parameters of an interval or ellipse inherit the parent object's interpretation.

| Measurement | Uncertainty in the output |
|---|---|
| Ball image position | `ball[].position_uncertainty` reports the checkpoint-matched, heatmap/trajectory-based per-axis core sigma in source pixels when supported. Joint labelled image coverage is unavailable. Interpolation, raw candidate peaks and resting peaks have their own unavailable reasons. |
| Player court position | `players[].players[].foot_uncertainty` propagates an anisotropic box-bottom error and the geometric fitter's local reprojection term through the homography. Its scope is rendered courts with simulated box errors, including positions just behind the baselines. Clipped boxes and unstable projections are outside that scope. |
| Hit time | `shots[].subframe_time_s` and `time_uncertainty` describe a resolved two-sided track kink, calibrated on simulated airborne contacts given an event anchor. `shots[].time_s` is still the detector-selected frame timestamp. |
| Bounce time and court position | `bounces[].time_uncertainty` and `court_position_uncertainty` give a scalar time interval and a joint position ellipse for validated image-based localization. Frame-snapped and sub-frame fits use separate calibrated multipliers. A 3D trajectory has its own uncertainty entries. |
| Line distance | `bounces[].measurement.signed_distance_uncertainty` describes the legacy image boundary-normal interval or a bound derived from the 3D position ellipse. Each path records its scope or a reason coverage is unavailable. Line-call logic continues to use `sigma_m`, the configured multiplier and its decision gates. |
| Incoming flight | Net clearance is ball-centre height above the modeled net tape. `shots[].speed.peak_height_m` is the maximum of the fitted incoming arc from launch through the last supported incoming time. The optional height intervals propagate the flight-fit parameter covariance plus a model-error floor. Extrapolated or unsupported values carry reasons. Launch speed and spin intervals identify their synthetic coverage scope. |
| Player and rally summaries | Serve percentages have a Clopper–Pearson interval for independent, correctly attributed attempts, widened over unresolved results. A single-shot speed summary inherits the shot's interval. Multi-shot speed summaries retain the legacy endpoint envelope and mark joint coverage unavailable. Counts and placement histograms describe engine records. Physical event counts and bin assignment errors have no calibrated interval. |

The coverage scopes are conditional on issuing an estimate. Real-video tracking failures, event association, capture-clock error and camera bias can fall outside the tested noise models. See [Uncertainty in the benchmarks](BENCHMARKS.md#uncertainty) for coverage and issuance counts.

For a geometric keyframe, `reprojection.rms_px` is the median radial estimate over the frame's supported line samples, in source pixels. The line call evaluates the estimate at the measured bounce position and records it as `measurement.court_rms_px`. Fractional-frame bounces use the larger estimate from their two bracketing keyframes. The optional `reprojection` object stores `paint_rms_px` (a residual term with a 1.5 source-pixel radial floor), `jitter_rms_px` (motion-adjusted temporal residual), and `warp_factor` (the 8×8 square root factor for the line-fit parameter covariance). The warp Jacobian uses image coordinates centered at half the source dimensions and divided by half the larger dimension. Its parameter order is x/y translation, xx/xy/yx/yy linear terms, then x/y projective terms. A missing object means per-frame paint uncertainty is unavailable. The segment's `median_inlier_rms_px` continues to represent the existing landmark-fit source.

`spin_rpm` is positive for topspin and negative for backspin. Its `axis_court_xyz` is the unit horizontal vector `(-vy, vx, 0)` at launch. `sidespin_rpm` uses axis `(0, 0, 1)` and a positive value deflects the ball toward `(-vy, vx, 0)`. The engine estimates these components from the ball path. Spin about the direction of motion is unmeasured. The output describes incoming flight only.

`spin.range_rpm` and `sidespin.range_rpm` are approximate 95% model-based intervals for the individual components. The comparison fits gravity and quadratic drag to the same pixels with and without Magnus lift. A credible ground-contact observation can help constrain depth. Publication requires a calibrated camera, eight non-interpolated detections across at least 0.28 s, fit improvement and an interval that excludes zero for the component. The range includes allowance for variation in tennis-ball aerodynamics. A withheld component has a null RPM, range, axis and kind, with an `evidence.reason` such as `spin_insufficient_track`, `spin_camera_uncertain`, `spin_not_supported` or `spin_sign_unresolved`. Older analyses may omit the spin fields. The launch-speed refit estimates spin as a nuisance parameter independently of RPM publication. Landing measurements use the gravity-and-drag fit.

## Dataset and benchmarks

The input layout is `Dataset/gameN/ClipN/{Label.csv,0000.jpg,…}`, with 1280×720 JPEGs at 30 FPS. CSV columns are `file name`, `visibility`, `x-coordinate`, `y-coordinate` and `status`. Visibility 0 marks an out-of-frame ball. Classes 1–3 are in-frame annotations and include ambiguous and occluded positions. The dataset's accompanying readme and paper define status 0 as flying, 1 as hit and 2 as bounce. Status 2 is present in the extracted labels, including `game9/Clip1/0042.jpg`. Blank status carries no bounce annotation. [TrackNet paper, Section III](https://arxiv.org/pdf/1907.03698)

The default split uses games 1–7 for training, game 8 for validation and games 9–10 for test.

A game represents one source broadcast. TrackNet windows use consecutive JPEG indices within each clip. Warm-up frames at clip boundaries and after missing indices are excluded from TrackNet-based metrics. Set `--split-config` to a JSON object with three disjoint game lists to configure a different experiment. The checkpoint stores the game split and training/validation label-file fingerprints. The benchmark inherits that split, checks explicit overrides for agreement and rejects identical label files it can identify across partitions.

Published TrackNet weights trained on the frame-level shuffle across games are ineligible for this holdout. Neighboring frames, clips and views from the same source game could otherwise appear in both training and evaluation. Train the ball model from scratch on games 1–7. Use game 8 for selection and games 9–10 for evaluation.

**Ball tracking.** The TrackNet benchmark scores raw decoded positions in 1280×720 pixel coordinates at inclusive Euclidean tolerances of 4, 5 and 10 px. A visible ball with an in-tolerance prediction is TP. Any prediction in an absent frame or beyond tolerance is FP. A visible ball with no prediction is FN. An absent ball with no prediction is TN. As in the paper, recall divides by all in-frame labels, including visible frames assigned FP. Mean and median errors use only TPs for that tolerance. [TrackNet paper, Section V](https://arxiv.org/pdf/1907.03698)

**Court.** `court-audit` runs Hough calibration on evenly spaced frames, selects a shared seed, refits each sampled frame against its own white-line mask and checks corner stability. It then checks how each projected line from the consensus fits every sampled frame. It writes an audit JSON per clip and a contact sheet with the projected template, coverage and acceptance decision. The pairwise drift limit is 10 source pixels at 1280×720, below one percent of the image diagonal. Coverage counts projected line samples within four pixels of white-mask support. The mask uses local contrast to reject uniformly bright surfaces. The consensus must pass a mean coverage threshold of 0.65 and a per-line threshold of 0.42 on each sampled frame. Keep these files outside the repository. Inspect both accepted and rejected clips.

`benchmark-court` measures mean and median keypoint error, PCK at 5, 10 and 20 source pixels, valid homography rate and metre error when projecting visible status-2 ball labels. It reports original and time-varying synthetic pan/zoom results. PCK counts all visible reference points and also reports confidence-gated PCK. Metre error is conditional on a successful projection, with a separate denominator for visible bounce labels. Per-frame fitting is measured before temporal smoothing. The references are auto-generated, audited Hough labels, so this benchmark provides weaker evidence than independent human annotations. Rejected clips reduce coverage. Real moving-camera performance still needs direct evaluation.

**Events.** `benchmark-events` compares the learned model and the existing bounce and direction-change heuristics on clean and corrupted ground-truth trajectories. Supply `--trajectories-from` to add TrackNet-predicted trajectories. The trajectory-only comparison omits the hit detector's player gate. Supply `--labels` and `--player-weights` to add the production player-gated heuristic and a paired learned comparison on clips with accepted court audits. Events match one-to-one within each clip. The report gives precision, recall and F1 separately for hits and bounces at ±2 and ±4 frames. Rows without event status are excluded. Percentile confidence intervals resample whole clips within the held-out broadcasts.

**Line calls.** Calibrate pixel uncertainty on validation detections before benchmarking the test split. The calibration JSON records confidence bins, observation counts, and monotone per-axis pixel RMS knots. The fit pools adjacent bins by detection count and interpolates sigma between occupied bins. An empty fit records why calibration was unavailable. `--device cpu --max-clips 2` runs a bounded smoke check on each command.

```sh
tennis-engine court-audit --data /tmp/tracknet/dataset/Dataset --partition test \
  --out /tmp/tennis-court-audit --no-contact-sheets
tennis-engine calibrate-uncertainty --data /tmp/tracknet/dataset/Dataset \
  --weights /models/tracknet.pt --split validation --device cuda \
  --out /tmp/tennis-benchmarks/ball_sigma.json
tennis-engine benchmark-line-calls --data /tmp/tracknet/dataset/Dataset \
  --labels /tmp/tennis-court-audit --weights /models/tracknet.pt \
  --sigma /tmp/tennis-benchmarks/ball_sigma.json --split test --device cuda \
  --out /tmp/tennis-benchmarks/line-calls.json
```

The line-call benchmark compares paired sub-frame and frame-snapped metre errors at labelled bounce anchors on clips that passed court audit. It uses the refined ground-truth trajectory when supported and also compares both estimates with the original labelled pixel. It reports interval availability, empirical coverage, call agreement, uncertainty rate, and clip-bootstrap confidence intervals. The court error contribution uses the spread of audited corners around their consensus as a repeatability proxy. With `--weights` omitted it evaluates corrupted ground-truth trajectories with simulated confidence. Use that mode as a diagnostic for localization. The reference uses auto-labelled court homographies and ground-truth pixel labels, making this an internal consistency benchmark. It has no independent Hawk-Eye comparison.

**3D flight.** The synthetic benchmark simulates known contacts and rebounds through tracked 869 cameras with independently integrated drag, detector-scale pixel noise and 20% random dropout. It reports speed acceptance, conditional error, interval coverage and bounce recovery. The broadcast benchmark uses cached TrackNet peaks, learned court tracks and the native event checkpoint. It measures bounce events at ±2 frames. Position error uses matched events and audited court projections of the annotated ball trajectories. Broadcast speeds have no reference measurements.

```sh
PYTHONPATH=engine python engine/scripts/benchmark_flight.py --out /tmp/flight-synthetic \
  synthetic --cached /path/to/869/analysis.json
PYTHONPATH=engine python engine/scripts/benchmark_flight.py --out /tmp/flight-broadcast \
  broadcast --data /tmp/tracknet/dataset/Dataset --labels /path/to/court-audits \
  --peaks /tmp/gpu-results/final/tracknet-peaks.json \
  --court-weights models/court.pt --event-weights models/events.pt
PYTHONPATH=engine python engine/scripts/benchmark_flight.py --out /tmp/flight-replay \
  replay --cached /path/to/869/analysis.json --video /path/to/869.mp4 \
  --event-weights models/events.pt --overlay
```

See [PERFORMANCE.md](tennis_engine/PERFORMANCE.md) for measured coverage, errors and timings.

The court and event commands produce `court-benchmark.json` and `event-benchmark.json` with checkpoint provenance, denominators and per-clip results. The TrackNet benchmark produces `benchmark.json` and `benchmark.md`. [BENCHMARKS.md](BENCHMARKS.md) lists release results, synthetic experiments and development results separately. `benchmarks-report` compiles saved reports into [benchmarks/smoke-runs.md](benchmarks/smoke-runs.md) and labels bounded runs as smoke runs. [Training and benchmark commands](TRAINING.md)

```sh
tennis-engine benchmarks-report --runs /tmp/tennis-benchmarks --out engine/benchmarks/smoke-runs.md
```

Keep benchmark JSON inputs, audit labels, annotated shots and checkpoints outside the source tree. New benchmark JSON records dataset, split, run date and an engine source SHA-256 independent of Git.

## Licensing and provenance

The engine implements TrackNet from the paper. The court and event architectures are implemented in this package. The unlicensed reference implementation and its checkpoint are excluded. Dataset distribution terms are unclear, so this repository does not redistribute the TrackNet dataset or checkpoints trained on it. TorchVision's detector implementation is BSD-3-Clause. TorchVision states that pretrained weights may carry separate dataset-derived terms. The official COCO_V1 weights are obtained separately from TorchVision or supplied locally. [TorchVision license](https://github.com/pytorch/vision/blob/main/LICENSE), [TorchVision pretrained-model terms](https://github.com/pytorch/vision#pre-trained-model-license)

## Tests

```sh
python3 -m pytest engine
```

Server and frontend tests live in [tennis-ai-app](https://github.com/Gary-Lin08/tennis-ai-app).
