# Head-to-head results

Synthetic inputs produce synthetic results; this scorer makes no commercial-performance claim.

95% intervals: Wilson for proportions; rally bootstrap for F1, error counts and speed MAE.
Stroke rows include tagged events (serve included); main excludes serve/toss/dead/offscreen. All matching occurs before stratification.
Unmatched prediction stroke/tags determine its FP stratum. Matched-event strata use truth metadata.

|System|Stratum|Event|TP / FP / FN|Precision [95% CI]|Recall [95% CI]|F1 [95% CI]|
|---|---|---|---|---|---|---|
|A|main|H|5 / 1 / 0|0.833 [0.436, 0.970]|1.000 [0.566, 1.000]|0.909 [0.857, 1.000]|
|A|main|B|4 / 0 / 1|1.000 [0.510, 1.000]|0.800 [0.376, 0.964]|0.889 [0.800, 1.000]|
|A|all|H|6 / 1 / 0|0.857 [0.487, 0.974]|1.000 [0.610, 1.000]|0.923 [0.857, 1.000]|
|A|all|B|4 / 0 / 1|1.000 [0.510, 1.000]|0.800 [0.376, 0.964]|0.889 [0.800, 1.000]|
|A|tag:dead|H|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|tag:dead|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|tag:offscreen|H|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|tag:offscreen|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|tag:serve|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|A|tag:serve|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|tag:toss|H|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|tag:toss|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|stroke:FH|H|1 / 1 / 0|0.500 [0.095, 0.905]|1.000 [0.207, 1.000]|0.667 [0.000, 1.000]|
|A|stroke:FH|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|stroke:BH|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|A|stroke:BH|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|stroke:volley|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|A|stroke:volley|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|stroke:smash|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|A|stroke:smash|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|stroke:serve|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|A|stroke:serve|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|A|stroke:unknown|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|A|stroke:unknown|B|4 / 0 / 1|1.000 [0.510, 1.000]|0.800 [0.376, 0.964]|0.889 [0.800, 1.000]|
|B|main|H|5 / 0 / 0|1.000 [0.566, 1.000]|1.000 [0.566, 1.000]|1.000 [1.000, 1.000]|
|B|main|B|5 / 0 / 0|1.000 [0.566, 1.000]|1.000 [0.566, 1.000]|1.000 [1.000, 1.000]|
|B|all|H|6 / 0 / 0|1.000 [0.610, 1.000]|1.000 [0.610, 1.000]|1.000 [1.000, 1.000]|
|B|all|B|5 / 0 / 0|1.000 [0.566, 1.000]|1.000 [0.566, 1.000]|1.000 [1.000, 1.000]|
|B|tag:dead|H|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|tag:dead|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|tag:offscreen|H|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|tag:offscreen|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|tag:serve|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|B|tag:serve|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|tag:toss|H|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|tag:toss|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|stroke:FH|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|B|stroke:FH|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|stroke:BH|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|B|stroke:BH|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|stroke:volley|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|B|stroke:volley|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|stroke:smash|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|B|stroke:smash|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|stroke:serve|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|B|stroke:serve|B|0 / 0 / 0|NA|NA|0.000 [CI unavailable]|
|B|stroke:unknown|H|1 / 0 / 0|1.000 [0.207, 1.000]|1.000 [0.207, 1.000]|1.000 [CI unavailable]|
|B|stroke:unknown|B|5 / 0 / 0|1.000 [0.566, 1.000]|1.000 [0.566, 1.000]|1.000 [1.000, 1.000]|

|System|Stratum|Distance ≤ cm|Judged n|Accuracy [95% CI]|False out [95% CI]|False in [95% CI]|Missing calls|
|---|---|---|---|---|---|---|---|
|A|main|10|2|0.500 [0.095, 0.905]|1.000 [0.000, 2.000]|0.000 [0.000, 0.000]|0|
|A|main|30|4|0.250 [0.046, 0.699]|1.000 [0.000, 2.000]|1.000 [0.000, 2.000]|1|
|A|all|10|2|0.500 [0.095, 0.905]|1.000 [0.000, 2.000]|0.000 [0.000, 0.000]|0|
|A|all|30|4|0.250 [0.046, 0.699]|1.000 [0.000, 2.000]|1.000 [0.000, 2.000]|1|
|A|tag:dead|10|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|A|tag:dead|30|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|A|tag:offscreen|10|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|A|tag:offscreen|30|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|A|tag:serve|10|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|A|tag:serve|30|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|A|tag:toss|10|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|A|tag:toss|30|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|B|main|10|2|1.000 [0.342, 1.000]|0.000 [0.000, 0.000]|0.000 [0.000, 0.000]|0|
|B|main|30|4|1.000 [0.510, 1.000]|0.000 [0.000, 0.000]|0.000 [0.000, 0.000]|0|
|B|all|10|2|1.000 [0.342, 1.000]|0.000 [0.000, 0.000]|0.000 [0.000, 0.000]|0|
|B|all|30|4|1.000 [0.510, 1.000]|0.000 [0.000, 0.000]|0.000 [0.000, 0.000]|0|
|B|tag:dead|10|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|B|tag:dead|30|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|B|tag:offscreen|10|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|B|tag:offscreen|30|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|B|tag:serve|10|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|B|tag:serve|30|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|B|tag:toss|10|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|
|B|tag:toss|30|0|NA|0.000 [CI unavailable]|0.000 [CI unavailable]|0|

A speed MAE (km/h): 5.000 [5.000, 5.000]; matched n=5, eligible=5, missing=0.

B speed MAE (km/h): 0.000 [0.000, 0.000]; matched n=5, eligible=5, missing=0.

≤10 cm: paired n=2, A-only correct=0, B-only correct=1; exact McNemar p=1.
Insufficient near-line sample (n < 100); superiority statement suppressed.

≤30 cm: paired n=4, A-only correct=0, B-only correct=3; exact McNemar p=0.25.
Insufficient near-line sample (n < 100); superiority statement suppressed.

Truth call coverage: 5 bounces; 1 cannot tell; 0 unreviewed; 0 judged but missing distance.

McNemar is per ball, assumes independent balls, and is unadjusted across the two nested distance bands. Detection stratum F1 is event detection conditional on truth stroke, not stroke classification accuracy.
