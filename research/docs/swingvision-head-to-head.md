# Same-court comparison with SwingVision: filming, labelling and scoring protocol (version 2, 2026-12-02)

Purpose: score SwingVision and our model on the same videos against an independently obtained ground truth, and publish the labels and scripts so that anyone can recompute the result.
SwingVision has not published results on any public dataset, so this is the only evidence that could support the sentence "better than SwingVision".

Changes in version 2 from version 1: the radar gun is now required instead of optional; in / out calls are counted separately in three distance bands; every metric reports both accuracy and report rate;
a one-page filming checklist is added (at the end).

## 1. Three overall rules

1. **Shots without a call cannot be dropped from the denominator.** Every metric reports three numbers:
   - Report rate = ground-truth events for which the system gave a call ÷ all ground-truth events;
   - Accuracy on reported events = correct calls ÷ calls given;
   - End-to-end accuracy = correct calls ÷ all ground-truth events (no call counts as wrong). **Public comparisons use end-to-end accuracy.**
2. **Both systems see the same pixels and each runs once.** Our model analyses only the video recorded by iPhone A; the model version is frozen before filming and its sha256 recorded; the footage may not be used for training or tuning.
3. **Publish whatever the outcome**, including the items we lose. Every number carries a 95% interval (resampling rallies).

## 2. Equipment

| Item | Purpose | Required |
|---|---|---|
| iPhone A with SwingVision (a subscription tier that can export video and per-shot data) | System under test; also provides the video both systems use | Yes |
| Tripod or fence mount | Fix iPhone A where SwingVision's official guidance says | Yes |
| Phone B, 240 fps slow motion | Ground level along the baseline; ground truth for close line calls | Yes |
| Phone C, 240 fps slow motion | Along the singles sideline, as above | Yes (with only one, count only balls near the baseline) |
| **Radar gun** | Ball-speed ground truth | **Yes** |
| Phone D (or action camera), normal frame rate | Records the radar gun's display throughout, to match readings to shots | Yes (not needed if the gun keeps its own time-stamped log) |
| Chalk or tape, tape measure | Marks 10 cm and 30 cm outside and inside the lines | Yes |

### Radar gun requirements

- **Can measure tennis balls**: the manual explicitly supports tennis balls or balls of the same size, with a range of at least 200 km/h.
- **Known error**: manufacturer-stated accuracy of ±2 km/h (±1 mph) or better; model, stated accuracy and firmware version go into the result file. Models whose stated accuracy cannot be found cannot be used.
- **Continuous mode**: gives a reading for every shot automatically, without pulling the trigger for each one.
- You choose the model; before buying, check the three points above against the manufacturer's manual. I have not verified any specific model for you.

### Radar gun placement

- The gun measures the component of the ball's speed along the gun–ball line, and larger angles give lower readings: 10° off reads 1.5% low, 20° off reads 6% low.
- Place it **behind the player being measured, on the extension of the ball's flight direction**, at about contact height (1–1.2 m), aimed above the centre of the net.
  In rallies the direction changes, so only balls whose flight direction is within 10° of the gun's axis count towards the speed metric; the angle is derived from the bounce position in the ground-truth labels.
- Measure balls hit by the player at one end only; move to the other end halfway through.
- Before filming, measure 10 balls from a ball machine (or consecutive serves by one person) with the same gun and record the spread of the readings as the gun's repeatability on site.

### Matching each shot to a reading

1. At the start, tap the ground three times with a racket where every camera (including phone D) can see or hear it, as a common time zero.
2. Phone D records the radar gun's screen throughout. While labelling, enter for each shot "the reading that appears on screen within 1 second after the hit";
   shots with no new reading on screen are marked "no radar reading" and leave the denominator of the speed metric (the ground truth is missing; the system did not fail to report).
3. Two labellers each enter the readings; shots where they disagree are decided by a third person from the recording.

## 3. Filming

1. Fix iPhone A strictly following SwingVision's placement guidance and record with its default settings. Do not move the camera to favour our model.
2. Phones B and C sit on the extension of the lines, lenses close to the ground and aimed along the line, 240 fps throughout. The ground marks at 10 cm and 30 cm on either side of the line must be in frame.
3. Three segments (durations and ball counts in the checklist at the end): normal rallies and match points (including serves); **deliberate close-to-the-line shots**; volleys and overheads at the net.
4. At least two sessions: one outdoors in daylight, one indoors or under floodlights at night. If possible add an outdoor session in the late afternoon (low sun, long shadows).
5. Everyone who appears on camera gives written consent to publishing the videos.

## 4. Ground truth

| Item | Source of truth | Rule |
|---|---|---|
| Hit | iPhone A video, manual frame by frame | The frame where the ball first touches the strings |
| Bounce | iPhone A video, manual frame by frame | The frame where the ball first touches the ground |
| In / out | **Ground-level 240 fps close-ups from phones B and C**, manual frame by frame | Any contact between the ball mark and the line is in. Balls that cannot be seen clearly in the close-up are marked "cannot decide", removed from both systems' denominators, and the number removed is reported |
| Distance from the line | As above, against the 10 cm and 30 cm ground marks | Three bands: **≤10 cm, 10–30 cm, >30 cm** (nearest edge of the ball mark to the nearest edge of the line) |
| Ball speed | Radar gun reading | See the previous section |

- Two people label independently, without seeing either system's output; disagreements are decided by a third person, and the agreement rate is published.
- Serves, tosses, dead balls and balls that leave the frame are tagged and counted separately in the main results.
- Tool: `h2h/label.html` (labels hits, bounces, in / out, distance band and radar reading in the browser).

## 5. What is compared

| Metric | Definition | Notes |
|---|---|---|
| Hit detection | Precision / recall / F1, tolerance 0.15 s | Reported for forehand, backhand, volley, overhead and serve |
| Bounce detection | As above | |
| In / out, ≤10 cm from the line | Report rate, accuracy on reported events, end-to-end accuracy | **SwingVision's self-reported "97% within 10 cm of the line" corresponds to this band**; it does not say whether its denominator includes balls without a call, so both versions are reported |
| In / out, 10–30 cm | As above | |
| In / out, >30 cm | As above | This band should be close to 100%; it checks for basic errors |
| Direction of wrong calls | Number of in balls called out, and the reverse | Reported per band |
| Ball speed | Mean absolute error, median error and bias (system reads high or low) against the radar gun, plus **report rate** | Computed for SwingVision and for us; also report "the share of shots with a reading whose error is within ±5 km/h" (shots without a reported speed count as outside) |

A known issue with speed: the radar gun gives the peak speed after the ball leaves the racket. Whether SwingVision's "ball speed" is the peak or an average must be checked in its documentation;
if the definitions differ, the result must say so and compare only whether each system's deviation from the radar gun is stable, not the absolute errors.

## 6. How many balls

| Balls in a band | Half-width of the 95% interval at a true accuracy of 97% |
|---|---|
| 100 | ±3.3% |
| 300 | ±1.9% |
| 600 | ±1.4% |

The "deliberate close-to-the-line" segment decides whether the conclusion holds. With fewer than 100 balls in the ≤10 cm band, no lead may be claimed publicly on that item.
Ball speed: at least 100 balls per player end with a radar reading and an acceptable angle.

## 7. Gaps in the current scripts

`h2h/score.py` currently counts "no call" as wrong (as rule 1 requires), but its distance bands are nested ("within 10 cm / within 30 cm"); there is no >30 cm band yet,
no separate report rate and no ball-speed scoring. These three must be added, with tests, before filming (TODO 6.4).

## 8. To confirm before publishing

- Whether SwingVision's terms of use restrict publishing comparison results. You need to confirm this yourself or with a lawyer; I cannot decide it for you.
- Publishing consent from everyone in the videos.

---

# Filming checklist (one page, take it to the court)

**Equipment**

- [ ] iPhone A: signed in to SwingVision, on a tier that can export video and per-shot data; enough battery and storage for 60 minutes
- [ ] Tripod or fence mount
- [ ] Phones B and C: 240 fps slow motion, each with a small tripod and enough storage (240 fps is about 0.5–1 GB per minute)
- [ ] Radar gun (model and stated accuracy recorded) + mount; phone D aimed at the radar gun's screen
- [ ] Chalk or tape, tape measure; written consent from everyone on camera

**Camera positions**

- [ ] iPhone A: per SwingVision's guidance, centred behind the baseline and as high as possible, with all four corners of the court in frame
- [ ] Phone B: on the extension of the baseline, at ground level, aimed along the baseline
- [ ] Phone C: on the extension of the singles sideline, at ground level, aimed along the sideline
- [ ] Radar gun: behind the measured player, on the extension of the flight direction, 1–1.2 m high, aimed above the centre of the net; move to the other end halfway through
- [ ] Ground marks: on the two filmed lines, 10 cm and 30 cm inside and outside

**Per-session routine (about 45 minutes)**

- [ ] Start recording on every camera → tap the ground three times with a racket
- [ ] Radar repeatability: 10 consecutive serves by one person
- [ ] Segment 1, 15 minutes: normal rallies and match points, including serves
- [ ] Segment 2, 20 minutes: deliberate close-to-the-line shots, alternately aiming at the baseline, the singles sideline and the service line
- [ ] Segment 3, 5 minutes: volleys and overheads at the net
- [ ] Move the radar gun to the other end and play another 5 minutes of baseline rallies
- [ ] Tap the ground three times again before stopping (checks each camera for time drift)

**Sessions**

- [ ] Session 1: outdoors, daylight
- [ ] Session 2: indoors or under floodlights at night
- [ ] Session 3 (recommended): outdoors, late afternoon, low sun

**Ball targets (all sessions together)**

- [ ] At least 300 bounces ≤10 cm from the line, and at least 300 at 10–30 cm
- [ ] At least 100 balls with a radar reading per player end
- [ ] More than 1000 hits in total

**Files to hand back after filming**

- [ ] iPhone A: SwingVision's exported original video and per-shot details (time, type, speed, bounce position, in / out)
- [ ] Original videos from phones B, C and D
- [ ] Radar gun model, stated accuracy, and a photo of where it was placed
