"""Associate one flight with a decoded contact using metric RANSAC."""

from dataclasses import dataclass

import numpy as np

from .court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M
from .flight import (
    GRAVITY, HEIGHT_BOUNDS, MAX_HITTER_DISTANCE_M, MIN_DETECTIONS, MIN_SPAN_S, SPEED_BOUNDS,
    FlightFit, project, state,
)

INLIER_SIGMAS = 3.


@dataclass(frozen=True)
class ArcObservations:
    times: np.ndarray
    pixels: np.ndarray
    sigma: np.ndarray
    projections: np.ndarray


def _seeds(rays, times, groups, rng):
    """Draw three distinct frames, with at least one close to the contact."""
    early = np.flatnonzero(times[groups[:, 0]] <= .17)
    if not len(early):
        return np.empty((0, 6))
    triplets = np.sort(rng.integers(len(groups), size=(1400, 3)), axis=1)
    local = len(triplets) // 2
    triplets[:local] = np.sort(rng.integers(min(24, len(groups)), size=(local, 3)), axis=1)
    triplets[:, 0] = rng.choice(early, size=len(triplets))
    first, middle, last = triplets.T
    frame_times = times[groups[:, 0]]
    span = frame_times[last] - frame_times[first]
    picks = triplets[(first < middle) & (middle < last) & (span >= .16) & (span <= 1.4)]
    mixed = groups[picks, rng.integers(groups.shape[1], size=picks.shape)]
    # Deterministically include coherent rank choices as well as mixed
    # triples. This retains the archived track as a source of hypotheses.
    same_rank = [groups[picks, rank] for rank in range(groups.shape[1])]
    choices = np.unique(np.concatenate((mixed, *same_rank)), axis=0)
    t = times[choices]
    ray = rays[choices]
    xyz = ray[..., :3]
    design = np.concatenate((xyz, xyz * t[..., None, None]), axis=-1).reshape(-1, 6, 6)
    rhs = (-ray[..., 3] - .5 * t[..., None]**2 * (xyz @ GRAVITY)).reshape(-1, 6, 1)
    free = (np.linalg.pinv(design, rcond=1e-7) @ rhs)[..., 0]

    # Three monocular rays can be nearly singular. Hold contact height
    # across the permitted band to seed the shallowly constrained dimension.
    heights = np.linspace(*HEIGHT_BOUNDS, 7)
    reduced = design[..., [0, 1, 3, 4, 5]]
    fixed = np.linalg.pinv(reduced, rcond=1e-7) @ (rhs - design[..., 2:3] * heights)
    fixed = np.moveaxis(fixed, -1, 1)
    z = np.broadcast_to(heights, fixed.shape[:2])[..., None]
    return np.concatenate((free, np.concatenate((fixed[..., :2], z, fixed[..., 2:]), axis=-1).reshape(-1, 6)))


def _score(params, data, frame_groups, contact_px, contact_view, contact_tolerance, steps=5):
    # Pad groups with a sentinel so every frame casts at most one vote.
    xyz = state(params, data.times, False, steps)[0]
    pixels, depth = project(data.projections, xyz)
    error = np.linalg.norm((pixels - data.pixels) / data.sigma, axis=-1)
    error = np.where((depth > .1) & (xyz[..., 2] >= -.09), error, np.inf)
    error = np.concatenate((error, np.full((len(params), 1), np.inf)), axis=1)
    ranked = error[:, frame_groups]
    best = ranked.argmin(axis=-1)
    votes = np.take_along_axis(ranked, best[..., None], axis=-1)[..., 0]
    selected = frame_groups[np.arange(len(frame_groups)), best]
    at_contact, contact_depth = project(contact_view, params[:, :3])
    contact_error = np.linalg.norm((at_contact[:, None] - contact_px) / contact_tolerance, axis=-1)
    anchored = (contact_depth > .1) & (contact_error.min(axis=1) <= 1.)
    return selected, votes, anchored


def _connected(indices, times, max_gap):
    if not len(indices) or times[indices[0]] > .125:
        return indices[:0]
    gaps = np.flatnonzero(np.diff(times[indices]) > max_gap)
    return indices[:gaps[0] + 1] if len(gaps) else indices


def associate_arc(data, groups, contact_px, contact_view, *, image_size, hitter, side, frame_period, fit_incoming):
    """Find a contact-anchored consensus, then apply the production drag-fit gates.

    `fit_incoming` takes indices and returns a FlightFit for those detections.
    The fit must retain its support when the refined arc reprojects all peaks.
    """
    if len(groups) < MIN_DETECTIONS or np.ptp(data.times) + 1e-9 < MIN_SPAN_S:
        return None
    size = np.asarray(image_size) / (1280, 720)
    contact_tolerance = 11. * size
    max_gap = max(3 * frame_period, .24)
    padded = np.array([np.pad(row, (0, 3 - len(row)), constant_values=len(data.times)) for row in groups])
    sample = np.array([np.pad(row, (0, 3 - len(row)), constant_values=row[0]) for row in groups])
    rays = data.projections[:, :2] - data.pixels[..., None] * data.projections[:, 2:3]
    hypotheses = _seeds(rays, data.times, sample, np.random.default_rng(21))
    speed = np.linalg.norm(hypotheses[:, 3:], axis=1)
    start = hypotheses[:, :3]
    valid = ((start[:, 2] >= HEIGHT_BOUNDS[0] - .05) & (start[:, 2] <= HEIGHT_BOUNDS[1] + .05)
             & np.all((start[:, :2] >= -6.) & (start[:, :2] <= (DOUBLES_WIDTH_M + 6., LENGTH_M + 6.)), axis=1)
             & (speed >= SPEED_BOUNDS[0]) & (speed <= SPEED_BOUNDS[1]))
    if side is not None:
        near = side == "near"
        valid &= (start[:, 1] >= NET_Y_M) == near
    if hitter is not None:
        valid &= np.linalg.norm(start[:, :2] - hitter, axis=1) <= MAX_HITTER_DISTANCE_M + .35
    hypotheses = hypotheses[valid]

    # Three-point gravity seeds approximate drag; allow wider proposal
    # support, then require the exact 3-sigma gate after nonlinear fitting.
    proposals = {}
    if not len(hypotheses):
        return None
    for batch in np.array_split(hypotheses, max(1, (len(hypotheses) + 127) // 128)):
        choices, votes, anchored = _score(batch, data, padded, contact_px, contact_view, contact_tolerance)
        for row in np.flatnonzero(anchored & ((votes <= 1.6 * INLIER_SIGMAS).sum(axis=1) >= MIN_DETECTIONS)):
            for limit in (INLIER_SIGMAS, 1.6 * INLIER_SIGMAS):
                mask = votes[row] <= limit
                indices = _connected(choices[row, mask], data.times, max_gap)
                if len(indices) < MIN_DETECTIONS or np.ptp(data.times[indices]) + 1e-9 < MIN_SPAN_S:
                    continue
                quality = float(votes[row, mask][:len(indices)].mean())
                key = tuple(indices)
                proposals[key] = min(proposals.get(key, np.inf), quality)

    def rescore(fit):
        chosen, votes, anchored = _score(fit.arc.params[None, :], data, padded,
                                         contact_px, contact_view, contact_tolerance, fit.arc.steps)
        if not anchored[0]:
            return np.empty(0, dtype=int)
        return _connected(chosen[0, votes[0] <= INLIER_SIGMAS], data.times, max_gap)

    accepted: list[tuple[FlightFit, np.ndarray]] = []
    fitted_masks = []
    for proposal in sorted(proposals, key=lambda key: (-len(key), proposals[key])):
        mask = set(proposal)
        if any(len(mask & previous) / len(mask | previous) > .9 for previous in fitted_masks):
            continue
        fitted_masks.append(mask)
        indices = np.asarray(proposal)
        for _ in range(3):
            fit = fit_incoming(indices)
            if fit.arc is None or fit.reason not in (None, "ambiguous_depth"):
                break
            kept = rescore(fit)
            if np.array_equal(indices, kept):
                if side is None or (fit.start_m[1] >= NET_Y_M) == (side == "near"):
                    accepted.append((fit, indices))
                break
            indices = kept
        if len(fitted_masks) >= 16:
            break

    if not accepted:
        return None
    accepted.sort(key=lambda item: (-len(item[1]), item[0].scaled_rms_px))
    best, indices = accepted[0]
    # Two materially different tracks with comparable support are unsafe to
    # associate with this contact, even if either could fit on its own.
    for other, alternate in accepted[1:]:
        if len(alternate) < .85 * len(indices):
            break
        shared = len(np.intersect1d(indices, alternate))
        if shared < .65 * len(alternate) and other.scaled_rms_px <= best.scaled_rms_px + .5:
            return FlightFit("ambiguous_association", 0, 0.), np.empty(0, dtype=int)
    return best, indices
