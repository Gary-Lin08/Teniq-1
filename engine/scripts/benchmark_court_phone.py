"""Seeded low-camera court sweep; all outputs stay in the requested run directory.

The crop target is the fraction of the near baseline's physical length below
the image, measured with 2,001 uniformly spaced world samples. Side cropping
is reported separately and is not silently removed from the denominator.
This evaluates the single-frame geometric fallback, including its partial
support region, rather than claiming a clip-level learned-tracker benchmark.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from tennis_engine.court import (
    COURT_KEYPOINTS, COURT_LANDMARKS, DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M,
    calibrate_landmarks, court_lines, project_points,
)
from tennis_engine.court_alignment import PaintDistance, paint_mask
from tennis_engine.court_geometric import fit_geometric

SIZE = (960, 540)
NAMES = list(COURT_LANDMARKS)[:14]
WORLD = np.asarray([COURT_LANDMARKS[name] for name in NAMES])


def camera(position, pitch_deg, focal, roll_deg=0., yaw_deg=0.):
    pitch, yaw, roll = np.deg2rad([pitch_deg, yaw_deg, roll_deg])
    forward = np.array([np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
    # Public court axes are image-right / toward-near / up; recover_camera
    # explicitly supports this left-handed court convention.
    right = -np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(right, forward)
    rotation = np.stack((np.cos(roll) * right + np.sin(roll) * down,
                         -np.sin(roll) * right + np.cos(roll) * down, forward))
    intrinsic = np.array([[focal, 0., SIZE[0] / 2], [0., focal, SIZE[1] / 2], [0., 0., 1.]])
    return intrinsic @ np.column_stack((rotation, -rotation @ np.asarray(position)))


def phone_cases(seed):
    rng = np.random.default_rng(seed)
    baseline = np.column_stack((np.linspace(0., DOUBLES_WIDTH_M, 2001), np.full(2001, LENGTH_M)))
    for height in (1.2, 1.8, 2.5):
        for behind in (0., 2., 4., 6.):
            for crop in (0., .15, .30):
                for roll in (-2., 2.):
                    position = [DOUBLES_WIDTH_M / 2 + rng.uniform(-.5, .5), LENGTH_M + behind, height]
                    fov = float(rng.uniform(65., 110.))
                    focal = SIZE[0] / (2 * np.tan(np.deg2rad(fov / 2)))
                    # Raising the downward pitch moves the near baseline up.
                    low, high = -10., 85.
                    for _ in range(45):
                        pitch = (low + high) / 2
                        projection = camera(position, pitch, focal, roll)
                        floor = projection[:, [0, 1, 3]]
                        pixels = project_points(baseline, floor)
                        below = np.mean(pixels[:, 1] >= SIZE[1] - 4)
                        if below > crop:
                            low = pitch
                        else:
                            high = pitch
                    projection = camera(position, high + (.3 if crop == 0 else 0), focal, roll)
                    floor = projection[:, [0, 1, 3]]
                    pixels = project_points(baseline, floor)
                    yield projection, {
                        'height_m': height, 'behind_baseline_m': behind, 'roll_deg': roll,
                        'horizontal_fov_deg': fov, 'target_bottom_crop_fraction': crop,
                        'bottom_crop_fraction': float(np.mean(pixels[:, 1] >= SIZE[1] - 4)),
                        'side_crop_fraction': float(np.mean((pixels[:, 0] < 4) | (pixels[:, 0] >= SIZE[0] - 4))),
                    }


def control_cases(seed):
    """A new 72-view control, not the unavailable historical sweep."""
    rng = np.random.default_rng(seed + 3)
    settings = [('elevated_baseline', 6., 24., 0., 60.), ('oblique', 8., 25., 55., 65.),
                ('side', 10., 27., 88., 65.), ('high', 22., 18., 20., 75.)]
    for name, height, radius, yaw, fov in settings:
        for replicate in range(18):
            angle = np.deg2rad(yaw + rng.uniform(-3., 3.))
            distance = radius + rng.uniform(-1., 1.)
            z = height + rng.uniform(-.5, .5)
            target = np.array([DOUBLES_WIDTH_M / 2, LENGTH_M / 2])
            position = [*(target - distance * np.array([np.sin(angle), -np.cos(angle)])), z]
            pitch = np.rad2deg(np.arctan2(z, distance))
            focal = SIZE[0] / (2 * np.tan(np.deg2rad(fov / 2)))
            yield camera(position, pitch, focal, rng.uniform(-3., 3.), np.rad2deg(angle)), {
                'view': name, 'replicate': replicate, 'height_m': z, 'horizontal_fov_deg': fov,
            }


def render(projection, seed):
    rng = np.random.default_rng(seed)
    floor = projection[:, [0, 1, 3]]
    frame = np.full((*SIZE[::-1], 3), (70, 94, 60), np.uint8)
    polygon = project_points(np.array(COURT_KEYPOINTS[:4]), floor)
    cv2.fillConvexPoly(frame, np.clip(polygon, -100000, 100000).round().astype(np.int32), (115, 91, 65))
    for a, b in project_points(court_lines().reshape(-1, 2), floor).reshape(-1, 2, 2):
        if np.isfinite([a, b]).all():
            cv2.line(frame, tuple(np.clip(a, -100000, 100000).round().astype(int)),
                     tuple(np.clip(b, -100000, 100000).round().astype(int)), (225, 234, 237), 3, cv2.LINE_AA)
    # The baseline centre ticks and elevated net supply independent line identity.
    for y, sign in ((0., 1), (LENGTH_M, -1)):
        tick = project_points(np.array([[DOUBLES_WIDTH_M / 2, y], [DOUBLES_WIDTH_M / 2, y + sign * .1]]), floor)
        cv2.line(frame, *[tuple(p.round().astype(int)) for p in tick], (225, 234, 237), 3, cv2.LINE_AA)
    net = np.array([[-.914, NET_Y_M, 0.], [DOUBLES_WIDTH_M + .914, NET_Y_M, 0.],
                    [DOUBLES_WIDTH_M + .914, NET_Y_M, 1.07], [-.914, NET_Y_M, 1.07]])
    net_px = np.column_stack((net, np.ones(4))) @ projection.T
    net_px = np.rint(net_px[:, :2] / net_px[:, 2:]).astype(np.int32)
    overlay = frame.copy()
    cv2.fillConvexPoly(overlay, net_px, (27, 30, 35), cv2.LINE_AA)
    cv2.addWeighted(overlay, .35, frame, .65, 0., dst=frame)
    cv2.line(frame, tuple(net_px[0]), tuple(net_px[1]), (35, 39, 44), 3, cv2.LINE_AA)
    cv2.line(frame, tuple(net_px[2]), tuple(net_px[3]), (230, 235, 240), 3, cv2.LINE_AA)
    # A fixed foreground occlusion and mild sensor noise are present in every trial.
    cv2.rectangle(frame, (710, 390), (739, 510), (42, 45, 49), -1)
    noise = rng.normal(0., 1.6, frame.shape[:2])[..., None]
    return np.clip(frame.astype(float) + noise, 0, 255).astype(np.uint8)


def ground_error(fit, floor, *, symmetry):
    x, y = np.meshgrid(np.linspace(.1, DOUBLES_WIDTH_M - .1, 41), np.linspace(.1, LENGTH_M - .1, 81))
    world = np.column_stack((x.ravel(), y.ravel()))
    pixels = project_points(world, floor)
    visible = np.all((pixels >= 4) & (pixels < np.array(SIZE) - 4), axis=1)
    supported = visible & np.array([fit.supports_pixel(tuple(p)) for p in pixels])
    if not supported.any():
        return {'ground_p95_m': None, 'supported_grid_points': 0, 'visible_grid_points': int(visible.sum())}
    expected = world[supported]
    actual = project_points(pixels[supported], fit.image_to_court)
    options = [expected]
    if symmetry:
        options += [expected * [-1, 1] + [DOUBLES_WIDTH_M, 0],
                    expected * [1, -1] + [0, LENGTH_M], [DOUBLES_WIDTH_M, LENGTH_M] - expected]
    errors = min((np.linalg.norm(actual - target, axis=1) for target in options), key=lambda e: np.quantile(e, .95))
    return {'ground_p95_m': float(np.quantile(errors, .95)), 'supported_grid_points': int(supported.sum()),
            'visible_grid_points': int(visible.sum()), 'ground_median_m': float(np.median(errors))}


def summarize(rows, key):
    fits = [row[key] for row in rows if row[key]['accepted']]
    values = [fit['ground_p95_m'] for fit in fits if fit['ground_p95_m'] is not None]
    wrong = sum(value > .50 for value in values)
    return {'accepted': len(fits), 'trials': len(rows), 'acceptance_fraction': len(fits) / len(rows),
            'wrong_fits_gt_0_50m': wrong, 'wrong_fit_fraction_all': wrong / len(rows),
            'wrong_fit_fraction_accepted': wrong / len(fits) if fits else None,
            'median_view_ground_p95_m': float(np.median(values)) if values else None,
            'max_view_ground_p95_m': max(values, default=None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=83127)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--family', choices=('phone', 'controls'), default='phone')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(args.seed + 1)
    rows = []
    cases = phone_cases if args.family == 'phone' else control_cases
    for i, (projection, parameters) in enumerate(cases(args.seed)):
        if args.limit is not None and i >= args.limit:
            break
        frame = render(projection, args.seed + i)
        floor = projection[:, [0, 1, 3]]
        mask = paint_mask(frame)
        result = fit_geometric(frame, mask, PaintDistance(mask))
        automatic = {'accepted': result is not None}
        if result is not None:
            automatic.update(ground_error(result.calibration, floor, symmetry=True))
            automatic['partial'] = result.calibration.support_polygon_px is not None
        pixels = project_points(WORLD, floor)
        visible = np.all((pixels >= 5) & (pixels < np.array(SIZE) - 5), axis=1)
        # Only visible, unoccluded template landmarks can be supplied manually.
        visible &= ~((pixels[:, 0] >= 705) & (pixels[:, 0] <= 744) & (pixels[:, 1] >= 385) & (pixels[:, 1] <= 515))
        marks = {name: tuple(pixel + rng.normal(0., .75, 2))
                 for name, pixel, keep in zip(NAMES, pixels, visible) if keep}
        manual = {'accepted': False, 'landmark_count': len(marks)}
        try:
            fit = calibrate_landmarks(marks, SIZE)
        except ValueError as exc:
            manual['reason'] = str(exc)
        else:
            manual.update(accepted=True, reprojection_rms_px=fit.reprojection_rms_px,
                          **ground_error(fit, floor, symmetry=False))
        row = {'id': i, **parameters, 'automatic': automatic, 'manual_points': manual,
               'projection': projection.tolist(), 'points_px': marks}
        rows.append(row)
        if i % 6 == 0 or (automatic['accepted'] and automatic.get('ground_p95_m', 0) > .5):
            cv2.imwrite(str(args.out / f'view-{i:03}.jpg'), frame)
        (args.out / 'progress.json').write_text(json.dumps(rows, indent=2))
        print(i, automatic, manual, flush=True)
    import tennis_engine.court_geometric as geometric
    report = {'protocol': f'{args.family}-court-v1', 'seed': args.seed, 'opencv': cv2.__version__,
              'image_size_px': SIZE, 'manual_noise_sigma_px': .75,
              'automatic_path': 'single-frame geometric fallback with partial support restriction',
              'source_sha256': {name: sha256(Path(geometric.__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ('court.py', 'court_geometric.py', 'court_partial.py')},
              'automatic': summarize(rows, 'automatic'), 'manual_points': summarize(rows, 'manual_points'), 'views': rows}
    (args.out / 'sweep.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ('automatic', 'manual_points')}, indent=2))


if __name__ == '__main__':
    main()
