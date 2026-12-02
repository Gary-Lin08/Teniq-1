"""Interpretation of numeric fields in the analysis JSON contract.

A path uses * for an array element or a map key. A rule that points to an
uncertainty field inherits that field's explicit reason when coverage is absent.
"""


def numeric_uncertainty_rules() -> dict[str, str]:
    rules = {}

    def add(prefix, fields, rule):
        rules.update({f"{prefix}/{field}": rule for field in fields.split()})

    index = "none: integer frame reference or assigned identifier"
    tally = "none: exact tally of engine records. True-event count error is unmeasured"
    diagnostic = "none: descriptive model score, residual, or fit diagnostic"
    region = "none: parameter of an uncertainty estimate or model range. See the parent measurement"
    config = "none: chosen configuration or nominal court dimension"

    add("/video", "width_px height_px frames", "none: decoded raster dimensions or frame count")
    add("/video", "fps duration_s", "none: nominal video time base; capture-clock error is unmeasured")
    add("", "camera_cuts/*", index)
    add("", "line_uncertainty_m line_sigma_multiplier placement_bins/* score_options/sets_to_win", config)
    add("/score_options", "initial_server_player_id", index)
    add("/ball_model", "width_channels training_steps", "none: exact checkpoint metadata")
    add("/court_landmark_fit", "frame", index)
    add("/court_landmark_fit", "landmarks_px/*/*", "none: landmark location error is unmeasured")
    add("/court_landmark_fit", "reprojection_rms_px line_support", diagnostic)
    add("/court_visibility", "calibrated_fraction", diagnostic)
    add("/court_segments/*", "start_frame end_frame", index)
    key = "/court_segments/*/keyframes/*"
    add(key, "frame", index)
    add(f"{key}/alignment", "median_px within_4px visible_samples", diagnostic)
    add(f"{key}/reprojection", "rms_px paint_rms_px jitter_rms_px warp_factor/*/*", region)
    add("/court_segments/*/quality", "accepted_fits median_inlier_rms_px median_alignment_px median_alignment_within_4px",
        diagnostic)
    for prefix in ("/court", key):
        add(prefix, "corners_px/*/* image_to_court/*/* court_to_image/*/*",
            "none: no coverage per homography coefficient or corner. Reprojection is a local error model")
        add(prefix, "support_polygon_px/*/*",
            "none: boundary of observed support. No positional coverage calibration for its vertices")

    add("/ball/*", "frame", index)
    add("/ball/*", "position_px/* interpolated_position_px/*", "see: position_uncertainty")
    add("/ball/*", "confidence quality trajectory_residual_px", diagnostic)
    for peak in ("candidate_peaks", "resting_ball"):
        add(f"/ball/*/{peak}/*", "position_px/*", "none: no localization calibration for rejected or resting peaks")
        add(f"/ball/*/{peak}/*", "confidence", diagnostic)
    add("/players/*", "frame", index)
    player = "/players/*/players/*"
    add(player, "track_id player_id", index)
    add(player, "box_px/*", "none: box edge coverage is unmeasured")
    add(player, "confidence", diagnostic)
    add(player, "foot_m/*", "see: foot_uncertainty")

    shot = "/shots/*"
    add(shot, "frame player_id hitter_evidence/original_track_id", index)
    add(shot, "confidence event_evidence/confidence classification/evidence/confidence hitter_evidence/confidence",
        diagnostic)
    add(shot, "time_s", "none: timestamp uses the selected frame. See subframe_time_s for the refined estimate")
    add(shot, "subframe_time_s", "see: time_uncertainty")
    add(shot, "position_px/* reversal_deg hitter_evidence/distance_m",
        "none: event association or pose error is unmeasured")
    add(shot, "speed_kmh", "see: speed.speed_uncertainty")
    add(shot, "spin_rpm", "see: spin.rate_uncertainty")
    add(shot, "sidespin_rpm", "see: sidespin.rate_uncertainty")
    for component in ("spin", "sidespin"):
        add(f"{shot}/{component}", "range_rpm/*", region)
        add(f"{shot}/{component}", "axis_court_xyz/*", "none: axis orientation coverage is unmeasured")
        add(f"{shot}/{component}", "evidence/confidence", diagnostic)
    speed = f"{shot}/speed"
    add(speed, "range_kmh/* contact_height_band_m/* average_to_bounce_range_kmh/*", region)
    add(speed, "average_to_bounce_kmh", "none: legacy chord range has no published coverage")
    add(speed, "bounce_frame flight_review/first_frame flight_review/fitted_through_frame", index)
    add(speed, "flight_review/incoming/*/frame flight_review/rebound/*/frame", index)
    add(speed, "detections detections_before associated_inliers rebound_inliers untracked_detections outlier_detections "
        "resting_detections", tally)
    add(speed, "span_s reprojection_rms_px scaled_reprojection_rms_px evidence/confidence "
        "average_to_bounce_evidence/confidence", diagnostic)
    add(speed, "contact_ground_m/* contact_height_m flight_review/path_m/*/* "
        "flight_review/predicted_ground_frame flight_review/incoming/*/position_px/* "
        "flight_review/rebound/*/position_px/*", "none: pointwise flight reconstruction coverage is unmeasured")
    add(speed, "bounce_position_m/*", "see: bounce_position_uncertainty")
    add(speed, "net_clearance_m", "see: net_clearance_uncertainty")
    add(speed, "peak_height_m", "see: peak_height_uncertainty")

    bounce = "/bounces/*"
    add(bounce, "frame", index)
    add(bounce, "confidence event_evidence/confidence trajectory/evidence/confidence", diagnostic)
    add(bounce, "position_px/*", "none: bounce image position coverage is unmeasured")
    add(bounce, "court_position_m/*", "see: court_position_uncertainty")
    add(bounce, "time_s", "see: time_uncertainty")
    add(bounce, "trajectory/position_m/*", "see: position_uncertainty")
    add(bounce, "trajectory/time_s", "see: time_uncertainty")
    add(bounce, "trajectory/covariance_m2/*/*", region)
    add(f"{bounce}/measurement", "service_box_m/*", config)
    add(f"{bounce}/measurement", "evidence/confidence localization_evidence/confidence", diagnostic)
    add(f"{bounce}/measurement", "sigma_m ball_sigma_px court_rms_px timing_sigma_s", region)
    add(f"{bounce}/measurement", "signed_distance_m", "see: signed_distance_uncertainty")

    add("/rallies/*", "rally_id start_frame end_frame shot_frames/* bounce_frames/* winner_player_id "
        "model_winner_player_id model_server_player_id server_player_id model_loser_player_id "
        "terminal_shot_frame serve_frames/* participant_ids/* play_intervals/*/*", index)
    add("/rallies/*", "duration_s", "none: elapsed time over selected frames. Event-boundary error is unmeasured")
    add("/rallies/*", "winner_evidence/confidence server_evidence/confidence end_evidence/confidence "
        "model_server_evidence/confidence model_winner_evidence/confidence", diagnostic)
    add("/rally_stats/*", "rally_id", index)
    add("/rally_stats/*", "shots bounces in_bounces out_bounces uncertain_bounces", tally)
    add("/player_stats/*", "track_id", index)
    add("/player_stats/*", "observed_frames detected_shots detected_rallies_with_shot", tally)
    match = "/player_stats/*/match"
    for name in ("shots_by_type", "depth", "rally_length", "serve_placement", "groundstroke_placement"):
        prefix = f"{match}/{name}"
        add(prefix, "n", tally)
        add(prefix, "evidence/confidence", diagnostic)
        if name.endswith("_placement"):
            add(prefix, "bounds_m/* bins/*", config)
            add(prefix, "counts/*/*", "none: exact histogram of point estimates. Bin assignment error is unmeasured")
        else:
            add(prefix, "counts/*", tally if name != "depth" else
                "none: exact histogram of point estimates. Bin assignment error is unmeasured")
    for name in ("average_speed_kmh", "max_speed_kmh", "first_serve_in_pct", "second_serve_in_pct",
                 "winners", "errors", "forced_errors", "unforced_errors"):
        prefix = f"{match}/{name}"
        add(prefix, "n", tally)
        add(prefix, "range/*", region)
        add(prefix, "evidence/confidence", diagnostic)
        add(prefix, "value", "see: value_uncertainty" if name.endswith(("kmh", "pct")) else tally)

    add("/score", "player_ids/* timeline/*/rally_id timeline/*/end_frame timeline/*/after/server_player_id "
        "timeline/*/after/match_winner_player_id", index)
    add("/score/timeline/*/after", "sets/* games/* points/* completed_sets/*/*",
        "none: deterministic score replay conditional on accepted rally outcomes")
    add("/score", "timeline/*/evidence/confidence evidence/confidence", diagnostic)
    add("/rally_overrides/*", "winner_player_id server_player_id", index)
    add("/rally_overrides/*", "evidence/confidence", diagnostic)
    add("/unavailable/*", "confidence", diagnostic)
    add("/rally_length", "n counts/*", tally)
    add("/rally_length", "evidence/confidence", diagnostic)
    return rules
