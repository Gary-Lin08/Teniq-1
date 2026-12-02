"""Schema completeness and regressions in the published uncertainty contract."""

from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from tennis_engine.ball import BallPoint
from tennis_engine.court import CourtReprojection, calibrate
from tennis_engine.court_track import CourtKeyframe, CourtSegment, CourtTrack
from tennis_engine.measurement_uncertainty import ball_image_uncertainty, bundled_ball_sigma
from tennis_engine.measurements import measure_bounce, measure_hit_time, player_foot_uncertainty
from tennis_engine.numeric_fields import numeric_uncertainty_rules
from tennis_engine.schema import Analysis, Bounce, MeasurementUncertainty, Shot
from tennis_engine.stats import _serve_pct


def _numeric_paths(node, definitions, path=""):
    if "$ref" in node:
        yield from _numeric_paths(definitions[node["$ref"].rsplit("/", 1)[1]], definitions, path)
    if node.get("type") in ("integer", "number"):
        yield path
    for key, child in node.get("properties", {}).items():
        if key != "numeric_uncertainty" and not key.endswith("_uncertainty"):
            yield from _numeric_paths(child, definitions, f"{path}/{key}")
    for child in [*node.get("prefixItems", ()), *node.get("patternProperties", {}).values()]:
        yield from _numeric_paths(child, definitions, f"{path}/*")
    for keyword in ("items", "additionalProperties"):
        if isinstance(node.get(keyword), dict):
            yield from _numeric_paths(node[keyword], definitions, f"{path}/*")
    for child in node.get("anyOf", ()):
        yield from _numeric_paths(child, definitions, path)


def test_every_numeric_schema_leaf_has_an_uncertainty_rule():
    schema = Analysis.model_json_schema()
    rules = numeric_uncertainty_rules()
    assert set(_numeric_paths(schema, schema["$defs"])) == rules.keys()
    assert all(rule.startswith(("none: ", "see: ")) for rule in rules.values())


def test_region_requires_scope_or_an_explicit_reason():
    with pytest.raises(ValidationError):
        MeasurementUncertainty(method="test", interval=(0, 1), level=.95)
    with pytest.raises(ValidationError):
        MeasurementUncertainty(method="test", scope="synthetic", level=.95, covariance=((1, 2), (2, 1)),
                               ellipse_radius=2)
    valid = MeasurementUncertainty(method="test", reason="unmeasured", model_sigma=(1., 2.))
    assert MeasurementUncertainty.model_validate_json(valid.model_dump_json()) == valid
    assert valid.level is None


def test_ball_sigma_scales_each_axis_and_withholds_level():
    sigma = bundled_ball_sigma()
    point = BallPoint((300., 200.), .8, quality=.72, residual_px=2.)
    result = ball_image_uncertainty(point, sigma, (2560, 720))
    expected = sigma.observation_sigma(point, 2.)
    assert result.model_sigma == pytest.approx((2. * expected, expected))
    assert result.reason == "joint_image_coverage_not_measured"
    assert result.level is None
    assert ball_image_uncertainty(replace(point, interpolated=True), sigma, (1280, 720)).model_sigma is None


def test_player_ellipse_consumes_local_court_error():
    size = (1280, 720)
    box = (610., 285., 670., 440.)
    fit = calibrate(((310., 250.), (940., 250.), (1080., 660.), (180., 660.)), source="geometric")
    foot = fit.project((640., 440.))
    def uncertainty(rms):
        geometry = replace(fit, reprojection=CourtReprojection(np.asarray(size) / 2, rms, 0., np.zeros((8, 8))))
        court = CourtTrack([CourtSegment(0, 2, (CourtKeyframe(0, geometry),))])
        return player_foot_uncertainty(box, foot, 1, geometry, court, size)

    narrow, wide = uncertainty(1.5), uncertainty(10.)
    assert narrow.level == wide.level == .95
    assert np.linalg.det(wide.covariance) > np.linalg.det(narrow.covariance)
    assert player_foot_uncertainty(box, foot, 1, fit, CourtTrack(), size).level is None


def test_hit_time_refines_an_airborne_kink_and_keeps_frame_timestamp():
    truth = 8.25
    points = [
        BallPoint((400 + 12 * (i - truth) - 30 * max(0., i - truth),
                   330 - 6 * (i - truth) + .18 * (i - truth)**2), .9, quality=.85)
        for i in range(17)
    ]
    shot = Shot(frame=8, time_s=8/30, player_id=None, position_px=points[8].xy, reversal_deg=None)
    result = measure_hit_time(shot, points, 30., (1280, 720), bundled_ball_sigma(), start=0, stop=len(points))
    assert result.time_s == shot.time_s and result.frame == shot.frame
    assert result.subframe_time_s == pytest.approx(truth / 30, abs=.001)
    low, high = result.time_uncertainty.interval
    assert low < truth / 30 < high
    truncated = measure_hit_time(shot, points, 30., (1280, 720), bundled_ball_sigma(), start=8, stop=len(points))
    assert truncated.time_uncertainty.reason == "no_resolved_two_sided_contact_kink"


def test_snapped_bounce_region_has_explicit_scope_and_decouples_line_k():
    fit = calibrate(((300., 200.), (700., 200.), (900., 650.), (100., 650.)))
    court = CourtTrack([CourtSegment(0, 4, (CourtKeyframe(0, fit),), inlier_rms_px=2.)])
    points = [BallPoint((530., 420 + 2*i), .85, quality=.8) for i in range(5)]
    bounce = Bounce(frame=2, time_s=2/30, position_px=points[2].xy, court_position_m=None, line_call=None)
    kwargs = dict(trajectory=points, fps=30., image_size=(1280, 720), ball_sigma_calibration=bundled_ball_sigma())
    measured = measure_bounce(bounce, points[2], court, "singles", **kwargs)
    custom = measure_bounce(bounce, points[2], court, "singles", k=3., **kwargs)
    assert measured.court_position_uncertainty.level == .95
    assert custom.court_position_uncertainty == measured.court_position_uncertainty
    assert measured.time_uncertainty.interval[0] < 2/30 < measured.time_uncertainty.interval[1]
    assert measured.measurement.signed_distance_uncertainty.level == .95
    assert custom.measurement.signed_distance_uncertainty.level is None


def test_serve_binomial_interval_handles_resolution_and_boundary_counts():
    resolved = _serve_pct(["in", "fault", "let"])
    missing = _serve_pct(["in", "fault", "let", "unknown", "unknown"])
    assert missing.value == resolved.value == 50.
    assert missing.n == resolved.n == 2
    assert missing.value_uncertainty.interval[0] < resolved.value_uncertainty.interval[0]
    assert missing.value_uncertainty.interval[1] > resolved.value_uncertainty.interval[1]
    assert _serve_pct(["in"]).value_uncertainty.interval == pytest.approx((2.5, 100.))
    assert _serve_pct(["unknown"]).value is None
