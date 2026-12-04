from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from tennis_engine import shot_flight
from tennis_engine.ball import BallPoint
from tennis_engine.camera import recover_camera
from tennis_engine.court import COURT_KEYPOINTS, calibrate, project_points
from tennis_engine.court_track import CourtKeyframe, CourtSegment, CourtTrack
from tennis_engine.flight import BALL_RADIUS_M, DRAG_PER_M, GRAVITY, LIFT_PER_M, fit_flight, integrate, project
from tennis_engine.hit_decoding import decode_strokes, depth_reversals
from tennis_engine.measurements import measure_bounce
from tennis_engine.players import Detection, Player
from tennis_engine.schema import Bounce, PlayerObservation, Shot
from tennis_engine.shot_flight import fit_shots, recover_bounces
from tennis_engine.spin import fit_spin, spin_axis

SIZE = (1280, 720)
FPS = 30.
START = np.array((6., 20., 1.25))
VELOCITY = np.array((.8, -24., 1.4))


def camera_fixture(center=(5.8, -30., 9.)):
    center = np.asarray(center)
    direction = np.array((5.4, -10., .0)) - center
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, (0., 0., 1.))
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(direction, right), direction))
    intrinsics = np.array(((1010., 0., 640.), (0., 1010., 360.), (0., 0., 1.)))
    translation = -rotation @ center
    matrix = intrinsics @ np.column_stack((rotation * (1, -1, 1), translation))
    return intrinsics, rotation, translation, matrix


@pytest.fixture
def scene():
    _, _, _, matrix = camera_fixture()
    homography = matrix[:, (0, 1, 3)]
    court = calibrate(project_points(np.asarray(COURT_KEYPOINTS[:4]), homography))
    return matrix, CourtTrack([CourtSegment(0, 100, (CourtKeyframe(0, court),), .5)])


def simulate(matrix, *, start=START, velocity=VELOCITY):
    def dynamics(_, state):
        v = state[3:]
        return np.r_[v, GRAVITY - DRAG_PER_M * np.linalg.norm(v) * v]

    def ground(_, state):
        return state[2]

    ground.terminal = True
    ground.direction = -1
    before = solve_ivp(dynamics, (0, 2), np.r_[start, velocity], events=ground,
                       dense_output=True, rtol=1e-9, atol=1e-10)
    time = before.t_events[0][0]
    contact = before.sol(time)
    after = solve_ivp(dynamics, (0, .27), contact * (1, 1, 1, .85, .85, -.70),
                      dense_output=True, rtol=1e-9, atol=1e-10)
    times = np.arange(0, time + .24, 1 / FPS)
    positions = before.sol(np.minimum(times, time))[:3].T
    positions[times > time] = after.sol(times[times > time] - time)[:3].T
    pixels, _ = project(matrix, positions)
    return times, pixels, time, contact[:2]


def test_recover_metric_camera_from_homography():
    intrinsics, rotation, translation, matrix = camera_fixture()
    camera = recover_camera(-2.5 * matrix[:, (0, 1, 3)], SIZE)
    assert camera is not None and not camera.focal_from_prior
    assert camera.K == pytest.approx(intrinsics)
    assert camera.R == pytest.approx(rotation)
    assert np.linalg.det(camera.R) == pytest.approx(1.)
    assert camera.t == pytest.approx(translation)
    assert camera.projection == pytest.approx(matrix)
    elevated = np.array((5., 10., 1.))
    floor = elevated * (1., 1., 0.)
    assert project(camera.projection, elevated)[0][1] < project(camera.projection, floor)[0][1]


def test_focal_prior_is_used_for_nadir_view():
    K = np.array(((900., 0., 640.), (0., 900., 360.), (0., 0., 1.)))
    matrix = K @ np.column_stack((np.diag((1., 1., -1.)), (-5., -12., 25.)))
    camera = recover_camera(matrix[:, (0, 1, 3)], SIZE, focal_prior_px=900.)
    assert camera is not None and camera.focal_from_prior
    assert camera.projection == pytest.approx(matrix)


def test_camera_refinement_polishes_noisy_homography():
    _, _, _, matrix = camera_fixture()
    homography = matrix[:, (0, 1, 3)].copy()
    # Perturb the depth gradient along the court to exercise pose refinement.
    homography[2, 1] *= 1.01
    camera = recover_camera(homography, SIZE)
    assert camera is not None
    assert camera.plane_rms_px < 1.


def test_magnus_lift_is_perpendicular_and_zero_for_axial_spin():
    velocity = np.array((3., 25., 1.))
    omega = 200 * spin_axis(velocity)
    dt = 1e-6
    _, no_spin = integrate(START, velocity, dt, steps=1)
    _, axial = integrate(START, velocity, dt, steps=1, omega_rad_s=10 * velocity)
    assert axial == pytest.approx(no_spin, abs=1e-10)
    for sign in (-1, 1):
        _, spun = integrate(START, velocity, dt, steps=1, omega_rad_s=sign * omega)
        measured = (spun - no_spin) / dt
        cross = np.cross(sign * omega, velocity)
        speed = np.linalg.norm(velocity)
        parameter = BALL_RADIUS_M * np.linalg.norm(cross) / speed**2
        expected = LIFT_PER_M * speed**2 * (.6 * parameter / (1 + parameter)) * cross / np.linalg.norm(cross)
        assert measured == pytest.approx(expected, abs=1e-4)
        assert measured[2] * sign < 0


@pytest.mark.parametrize("top, side", [(2600., 1100.), (-1800., 0.), (0., 0.)])
def test_spin_publication_requires_magnus_evidence(top, side):
    _, _, _, first_matrix = camera_fixture()
    _, _, _, second_matrix = camera_fixture(center=(-13., -23., 12.))
    matrices = np.stack((first_matrix, second_matrix))
    cameras = [recover_camera(matrix[:, (0, 1, 3)], SIZE) for matrix in matrices]
    velocity = np.array((.5, -28., 4.))
    start = np.array((6., 20., 1.55))
    times = np.arange(33) / 60
    omega = (2 * np.pi / 60) * (top * spin_axis(velocity) + np.array((0., 0., side)))
    xyz = integrate(start, velocity, times, steps=18, omega_rad_s=omega)[0]
    pixels, _ = project(matrices[np.arange(len(times)) % 2], xyz)
    sigma = np.full_like(pixels, .65)
    options = dict(image_size=SIZE, frame_period_s=1 / 60)
    views = [cameras[i % 2] for i in range(len(times))]
    result = fit_spin(times, pixels, views, sigma, **options)
    for rpm, component, truth in (("spin_rpm", "spin", top), ("sidespin_rpm", "sidespin", side)):
        if truth:
            assert result[rpm] == pytest.approx(truth, abs=5.)
            assert result[component].range_rpm[0] < truth < result[component].range_rpm[1]
            assert result[component].evidence.reason is None
        else:
            assert result[rpm] is None
            assert result[component].evidence.reason in {"spin_not_supported", "spin_sign_unresolved"}
    insufficient = fit_spin(times[:8], pixels[:8], views[:8], sigma[:8], **options)
    assert insufficient["spin_rpm"] is None
    assert insufficient["spin"].evidence.reason == "spin_insufficient_track"


def test_shot_spin_from_one_camera_calibrates_launch_speed_independently(monkeypatch):
    _, _, _, matrix = camera_fixture(center=(-13., -23., 12.))
    calibration = calibrate(project_points(np.asarray(COURT_KEYPOINTS[:4]), matrix[:, (0, 1, 3)]))
    court = CourtTrack([CourtSegment(0, 100, (CourtKeyframe(0, calibration),), .5)])
    fps, rpm = 60., 3600.
    velocity = np.array((.6, -24., 4.1))
    start = np.array((6., 20., 1.55))
    omega = (2 * np.pi / 60) * rpm * spin_axis(velocity)

    def path(times):
        return integrate(start, velocity, times, steps=16, omega_rad_s=omega)[0]

    ground_s = brentq(lambda time: path(time)[2], 0., 2.)
    bounce_px = tuple(project(matrix, path(ground_s))[0])
    pixels, _ = project(matrix, path(np.arange(0, ground_s, 1 / fps)))
    points = [BallPoint(tuple(pixel), .95) for pixel in pixels] + [BallPoint(bounce_px, .95)]
    hit = Shot(frame=0, time_s=0., player_id=1, position_px=points[0].xy, reversal_deg=None)
    bounce = Bounce(frame=round(ground_s * fps), time_s=ground_s, position_px=bounce_px,
                    method="learned", court_position_m=None, line_call=None)
    player = PlayerObservation(track_id=1, box_px=(0, 0, 1, 1), foot_m=(6., 20.), confidence=.9)
    args = (points, [hit], [bounce], {0: [player]}, court)
    options = dict(fps=fps, image_size=SIZE, camera_cuts=[], kind="singles", gap_s=.40)
    (shot,), bounces = fit_shots(*args, **options)
    (spin_disabled,), same_bounces = fit_shots(*args, **options, estimate_spin=False)
    monkeypatch.setattr(shot_flight, "_launch_speed", lambda fit, *_: (fit.speed_kmh, fit.range_kmh, shot_flight.MODEL))
    (legacy,), legacy_bounces = fit_shots(*args, **options)
    assert shot.spin_rpm == pytest.approx(rpm, abs=5.)
    assert shot.spin.kind == "topspin"
    assert shot.spin.range_rpm[0] < rpm < shot.spin.range_rpm[1]
    assert shot.sidespin_rpm is None
    assert (shot.speed_kmh, shot.speed, bounces) == (spin_disabled.speed_kmh, spin_disabled.speed, same_bounces)
    assert bounces == legacy_bounces
    truth = np.linalg.norm(velocity) * 3.6
    assert legacy.speed.range_kmh[1] < truth
    assert shot.speed_kmh == pytest.approx(truth, rel=.03)
    assert shot.speed.range_kmh[0] <= legacy.speed.range_kmh[0]
    assert shot.speed.range_kmh[1] > truth


def test_metric_hit_turn_when_image_vertical_velocity_never_reverses():
    _, _, _, matrix = camera_fixture(center=(8., -30., 4.))
    homography = matrix[:, (0, 1, 3)]
    camera = recover_camera(homography, SIZE)
    calibration = calibrate(project_points(np.asarray(COURT_KEYPOINTS[:4]), homography))
    contact = np.array((6., 20., 1.4))
    times = np.arange(-8., 9.) / FPS
    velocities = np.where((times < 0)[:, None], (0., 15., -5.), (0., -18., -5.))
    locations = contact + velocities * times[:, None] + .5 * times[:, None]**2 * GRAVITY
    pixels, _ = project(matrix, locations)
    feet, _ = project(matrix, np.array((6., 20., 0.)))
    x, y = feet
    player = Player(7, Detection((x - 25, y - 110, x + 25, y), .99), (6., 20.))
    points = [BallPoint(tuple(pixel), .95) for pixel in pixels]
    proposal = Shot(frame=8, time_s=None, player_id=None, position_px=points[8].xy,
                    reversal_deg=None, method="learned", confidence=.9)
    assert not any(i in depth_reversals(points, SIZE, FPS, lambda _: calibration) for i in range(5, 12))
    strokes = decode_strokes(
        [proposal], points, [[player] for _ in points], fps=FPS, image_size=SIZE,
        calibration_at=lambda _: calibration, camera_at=lambda _: camera,
    )
    assert [(stroke.shot.frame, stroke.shot.player_id, stroke.side) for stroke in strokes] == [(8, 7, 1)]


def test_recovers_launch_and_unknown_bounce_and_attributes_hitter(scene):
    matrix, court = scene
    times, pixels, bounce_time, position = simulate(matrix)
    rng = np.random.default_rng(11)
    points = [BallPoint(tuple(pixel + rng.normal(0, .45, 2)), .98) for pixel in pixels]
    for index in (3, 9, 16):
        points[index] = None
    hit = Shot(frame=0, time_s=0., player_id=None, position_px=points[0].xy, reversal_deg=None)
    player = PlayerObservation(track_id=10, player_id=1, box_px=(10, 10, 20, 30), foot_m=(6, 20), confidence=.9)
    [result], [bounce] = fit_shots(points, [hit], [], {0: [player]}, court, fps=FPS, image_size=SIZE,
                                  camera_cuts=[], kind="singles", gap_s=.4)
    speed = np.linalg.norm(VELOCITY) * 3.6
    assert result.speed_kmh == pytest.approx(speed, rel=.08)
    assert result.speed.range_kmh[0] < speed < result.speed.range_kmh[1]
    assert result.speed.average_to_bounce_kmh is None
    assert result.speed.average_to_bounce_evidence.reason == "range_too_wide"
    assert result.speed.net_clearance_m > 0
    assert result.speed.peak_height_m >= START[2]
    for height, region in ((result.speed.net_clearance_m, result.speed.net_clearance_uncertainty),
                           (result.speed.peak_height_m, result.speed.peak_height_uncertainty)):
        assert region.level == .95
        assert region.interval[0] < height < region.interval[1]
    assert result.player_id == 1 and result.hitter_evidence.original_track_id == 10
    assert bounce.method == "trajectory_3d"
    assert bounce.trajectory.position_m == pytest.approx(position, abs=.15)
    assert bounce.trajectory.time_s == pytest.approx(bounce_time, abs=.015)
    assert np.linalg.eigvalsh(bounce.trajectory.covariance_m2)[0] > 0
    assert bounce.trajectory.position_uncertainty.level == .95
    assert bounce.trajectory.time_uncertainty.interval[0] < bounce_time < bounce.trajectory.time_uncertainty.interval[1]

    learned_frame = bounce.frame + 1
    learned = Bounce(frame=learned_frame, time_s=learned_frame / FPS, position_px=points[learned_frame].xy,
                     court_position_m=None, line_call=None, method="learned", confidence=.9)
    _, [fused] = fit_shots(points, [hit], [learned], {}, court, fps=FPS, image_size=SIZE, camera_cuts=[],
                          kind="singles", gap_s=.4)
    assert fused.frame == learned.frame and fused.method == "learned"
    measured = measure_bounce(fused, None, court, "singles", fps=FPS)
    assert measured.measurement.evidence.method == "trajectory_3d_covariance"
    assert measured.court_position_m == pytest.approx(position, abs=.15)
    assert measured.line_call == "in"


@pytest.mark.parametrize("reason", ["too_few_detections", "court_untracked", "fit_residual", "ambiguous_depth"])
def test_flight_gate_reasons(scene, reason):
    matrix, _ = scene
    times, pixels, _, _ = simulate(matrix)
    camera = recover_camera(matrix[:, (0, 1, 3)], SIZE)
    cameras = [camera] * len(times)
    if reason == "too_few_detections":
        times, pixels, cameras = times[:5], pixels[:5], cameras[:5]
    elif reason == "court_untracked":
        cameras[:len(cameras) - 5] = [None] * (len(cameras) - 5)
    elif reason == "fit_residual":
        pixels[::2, 1] += 15
    elif reason == "ambiguous_depth":
        cameras = [replace(camera, focal_from_prior=True)] * len(times)
    fit = fit_flight(times, pixels, cameras, np.full_like(pixels, 1.5), image_size=SIZE)
    assert fit.reason == reason
    assert fit.speed_kmh is None and fit.range_kmh is None


def test_launch_fit_skips_untracked_observations_and_isolated_mistracks(scene):
    matrix, _ = scene
    times, pixels, _, _ = simulate(matrix)
    camera = recover_camera(matrix[:, (0, 1, 3)], SIZE)
    cameras = [camera] * len(times)
    cameras[4] = cameras[5] = None
    pixels[10] += (35., -38.)
    fit = fit_flight(times, pixels, cameras, np.full_like(pixels, 1.5), image_size=SIZE, reject_outliers=True)
    assert fit.reason is None
    assert fit.untracked_detections == 2 and fit.outlier_detections == 1
    assert fit.speed_kmh == pytest.approx(np.linalg.norm(VELOCITY) * 3.6, rel=.03)


@pytest.mark.parametrize("tracked_hitter", [False, True])
def test_average_to_bounce_reports_bounded_independent_speed(tracked_hitter):
    rate = 90.
    width, height = SIZE
    matrix = np.array([[850., 0., -width / 2, (width / 2) * 28 - 850 * 5.5],
                       [0., 850., -height / 2, (height / 2) * 28 - 850 * 12],
                       [0., 0., -1., 28.]])
    corners = project_points(np.asarray(COURT_KEYPOINTS[:4]), matrix[:, (0, 1, 3)])
    calibration = calibrate(corners)
    court = CourtTrack([CourtSegment(0, 90, (CourtKeyframe(0, calibration),), 1.)])
    start, stop, contact_height = (5.5, 22., 1.5), (5.5, 1.), 1.5
    frames = np.arange(91)
    xyz = np.column_stack((np.full_like(frames, start[0], dtype=float),
                           np.linspace(start[1], stop[1], len(frames)),
                           np.linspace(contact_height, 0, len(frames))))
    pixels, _ = project(matrix, xyz)
    pixels[1:-1:2, 0] += 15.  # Enough incoherent observations to withhold launch.
    points = [BallPoint(tuple(pixel), .99) for pixel in pixels]
    hit = Shot(frame=0, time_s=0, player_id=1 if tracked_hitter else None, position_px=points[0].xy,
               reversal_deg=None)
    bounce = Bounce(frame=90, time_s=1., position_px=points[-1].xy, court_position_m=None, line_call=None)
    player = PlayerObservation(track_id=1, box_px=(600, 500, 660, 620), foot_m=start[:2], confidence=.95)
    [result], _ = fit_shots(points, [hit], [bounce], {0: [player]} if tracked_hitter else {}, court,
                            fps=rate, image_size=SIZE, camera_cuts=[], kind="singles", gap_s=.4)
    assert result.speed_kmh is None
    mean = result.speed.average_to_bounce_kmh
    low, high = result.speed.average_to_bounce_range_kmh
    true = 3.6 * np.hypot(start[1] - stop[1], contact_height)
    assert low <= true <= high and high - low <= .2 * mean
    assert mean == pytest.approx(true, rel=.05)


def test_interpolated_observations_and_subquarter_second_span_do_not_count(scene):
    matrix, court = scene
    _, pixels, _, _ = simulate(matrix)
    points = [BallPoint(tuple(pixel), .95, interpolated=i > 6) for i, pixel in enumerate(pixels)]
    hit = Shot(frame=0, time_s=0, player_id=None, position_px=points[0].xy, reversal_deg=None)
    [shot], [] = fit_shots(points, [hit], [], {}, court, fps=FPS, image_size=SIZE,
                           camera_cuts=[], kind="singles", gap_s=.4)
    assert shot.speed.detections == 7 and shot.speed.evidence.reason == "too_few_detections"


def test_rebound_can_be_recovered_without_a_hit_event(scene):
    matrix, court = scene
    _, pixels, bounce_time, position = simulate(matrix, velocity=np.array((.8, -15., 3.8)))
    points = [BallPoint(tuple(pixel), .99) for pixel in pixels]
    [bounce] = recover_bounces(points, [], [], court, fps=FPS, image_size=SIZE, camera_cuts=[],
                               kind="singles", sigma_calibration=None)
    assert bounce.method == "trajectory_3d" and bounce.frame == round(bounce_time * FPS)
    assert bounce.court_position_m == pytest.approx(position, abs=.15)


def test_arc_consensus_uses_alternate_peaks_and_recovers_the_same_balls_bounce(scene):
    matrix, court = scene
    times, pixels, bounce_time, landing = simulate(matrix)
    _, distractor, _, _ = simulate(matrix, start=np.array((8., 17., 1.7)), velocity=np.array((-1., -15., 3.)))
    resting = tuple(project(matrix, np.array((7., 17., 0.)))[0])
    true_points = [BallPoint(tuple(pixel), .78) for pixel in pixels]
    peaks = [[BallPoint(tuple(distractor[i]), .94), BallPoint(resting, .98), actual]
             for i, actual in enumerate(true_points)]
    points = [row[i % 2] if i % 4 else row[2] for i, row in enumerate(peaks)]
    hit = Shot(frame=0, time_s=0., player_id=None, position_px=tuple(pixels[0]), reversal_deg=None,
               hitter_side="near")
    [shot], [bounce] = fit_shots(points, [hit], [], {}, court, fps=FPS, image_size=SIZE,
                                camera_cuts=[], kind="singles", gap_s=.4, candidate_peaks=peaks)
    assert shot.speed.evidence.method == "trajectory_3d_associated"
    assert shot.speed.detections_before == 3 * len(times)
    assert shot.speed.rebound_inliers >= 3
    assert shot.speed_kmh == pytest.approx(np.linalg.norm(VELOCITY) * 3.6, rel=.03)
    assert all(point.position_px == true_points[point.frame].xy for point in shot.speed.flight_review.incoming)
    assert bounce.method == "trajectory_3d"
    assert bounce.trajectory.position_m == pytest.approx(landing, abs=.2)
    assert bounce.trajectory.time_s == pytest.approx(bounce_time, abs=.02)


def test_single_state_integration_matches_the_array_path_bit_for_bit():
    rng = np.random.default_rng(20261203)
    for case in range(2000):
        start = rng.normal(size=3) * 5
        velocity = rng.normal(size=3) * rng.choice([.01, 1., 30., 1e3])
        time = rng.uniform(-1., 3.)
        steps = int(rng.integers(1, 15))
        drag = DRAG_PER_M if case % 2 else float(rng.uniform(0., .02))
        for position, speed, times in ((start[None], velocity[None], np.array([time])),
                                       (start, velocity, np.asarray(time)),
                                       (start[None], velocity, np.array([time]))):
            single = integrate(position, speed, times, steps=steps, drag=drag)
            # Two times take the array path. Each row depends only on its own time.
            paired = integrate(position, speed, np.r_[np.atleast_1d(times), 0.], steps=steps, drag=drag)
            for fast, array in zip(single, paired, strict=True):
                assert fast.shape == (*np.broadcast_shapes(position.shape[:-1], speed.shape[:-1], times.shape), 3)
                assert np.array_equal(fast.reshape(3), array.reshape(-1, 3)[0])


def test_helper_processes_fit_the_same_shots(scene):
    from tennis_engine import process_pool

    matrix, court = scene
    _, pixels, _, _ = simulate(matrix)
    rng = np.random.default_rng(11)
    points = [BallPoint(tuple(pixel + rng.normal(0, .45, 2)), .98) for pixel in pixels]
    hits = [Shot(frame=frame, time_s=frame / FPS, player_id=None, position_px=points[frame].xy, reversal_deg=None)
            for frame in (0, len(points) - 4)]
    player = PlayerObservation(track_id=10, player_id=1, box_px=(10, 10, 20, 30), foot_m=(6, 20), confidence=.9)
    args = points, hits, [], {0: [player]}, court
    options = dict(fps=FPS, image_size=SIZE, camera_cuts=[], kind="singles", gap_s=.4)
    process_pool.shutdown()
    local = fit_shots(*args, **options)
    process_pool.start(2)
    try:
        helped = fit_shots(*args, **options)
        # A helper that could not take a job is retired, so both must remain.
        assert len(process_pool._helpers) == 2
    finally:
        process_pool.shutdown()
    assert [shot.model_dump_json() for shot in helped[0]] == [shot.model_dump_json() for shot in local[0]]
    assert [bounce.model_dump_json() for bounce in helped[1]] == [bounce.model_dump_json() for bounce in local[1]]
