# Replay Export and Session Comparison Acceptance Checklist

## Environment
- Device: A physical iPhone, preferably running iOS 18 or later.
- Data: At least three sessions on the same day, two with local video and one without.

## A. Replay Export
1. Open the replay screen for a session with local video. The initial status should read “Export has not started.”
2. Tap “Export Replay” and verify the default layers.
- Trajectory: On
- Bounces: On
- Shot Labels: Off
- Mini Court Map: Off
3. Export with the default layers. The system share sheet should open when the export finishes.
4. Close the share sheet, turn on Shot Labels and Mini Court Map, and export again. Check that the new overlays appear.
5. Tap “Cancel Export” during export. The status should read “Export canceled.”
6. Send the app to the background during export, then reopen it. The status should read “Export stopped when the app went into the background. Start the export again with the app open.”
7. Open a session without local video. “Export Replay” should be disabled, and the status should explain why.

## B. Target Tracking Consistency
1. On the replay screen, select a tracking target and set a custom zoom and aspect ratio, such as 2.0x and 1:1.
2. Export and compare the replay preview with the exported video.
- The tracking center moves in the same direction.
- The zoom appears the same.
- The aspect ratio matches.

## C. Session Comparison
1. Tap “Enter Comparison Mode” in the replay list. “Generate Comparison Report” should be disabled when one session is selected.
2. Select a second session to enable the report button. Trying to select a third should show a message and prevent the selection.
3. Generate the report. Check that each metric shows values for sessions A and B, the absolute difference, and the better result.
- Ball visibility
- Tracking quality score
- Tracked frame percentage
- Bounce count
- Shot counts (Forehand, Backhand, Serve)
4. If either session has no shot data, verify the report shows zero shot counts and opens without errors.
5. A quality gap above 5% should trigger recommendations about camera stability, framing and calibration, or targeted training.
