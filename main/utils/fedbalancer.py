"""FedBalancer deadline efficiency utilities.

This module implements DDL-E (deadline efficiency) and a peak deadline
selection algorithm using either event-based or grid-based scanning.
"""

from __future__ import annotations

from bisect import bisect_right
import math
from typing import Dict, Iterable, List, Tuple


EPSILON = 1e-12


def _validate_and_filter_times(completion_times: Iterable[float]) -> List[float]:
    """Filter completion times, keeping only finite values strictly greater than zero."""

    if completion_times is None:
        raise ValueError("completion_times must be a non-empty iterable of numbers.")

    filtered: List[float] = []
    for value in completion_times:
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("completion_times must contain only numeric values.") from exc

        if math.isfinite(numeric) and numeric > 0:
            filtered.append(numeric)

    if not filtered:
        raise ValueError("completion_times must contain at least one finite value > 0.")

    return filtered


def ddle_at_t(completion_times_sorted: List[float], t: float) -> Tuple[int, float]:
    """Compute DDL-E at a specific deadline.

    DDL-E(t) = (# clients with completion_time <= t) / t, with t > 0.

    Args:
        completion_times_sorted: Sorted list of completion times in seconds.
        t: Deadline in seconds (must be > 0).

    Returns:
        A tuple of (completed_count, ddle).

    Raises:
        ValueError: If t <= 0 or completion_times_sorted is empty.
    """

    if t <= 0:
        raise ValueError("t must be > 0 for DDL-E computation.")
    if not completion_times_sorted:
        raise ValueError("completion_times_sorted must be non-empty.")

    count = bisect_right(completion_times_sorted, t)
    ddle = count / t
    return count, ddle


def find_peak_ddle(
    completion_times: List[float],
    t_min: float = 1.0,
    t_max: float | None = None,
    step: float = 1.0,
    method: str = "events",
) -> Tuple[float, float, int, Dict[str, object]]:
    """Find the deadline that maximizes DDL-E.

    DDL-E(t) = (# clients with completion_time <= t) / t, where completion_time
    is the estimated end-to-end time (local training + communication) for a
    client to finish a round and upload its update. Units are seconds.

    Args:
        completion_times: List of per-client completion times in seconds.
            Values that are <= 0 or non-finite are filtered out.
        t_min: Minimum candidate deadline in seconds (must be > 0).
        t_max: Maximum candidate deadline. If None, uses max(filtered times).
        step: Step size in seconds for method="grid" (must be > 0).
        method: "events" (default) evaluates only event times
            (unique completion times, optionally including t_min), while
            "grid" scans [t_min, t_max] with a fixed step size.

    Returns:
        (peak_deadline, peak_ddle, completed_count, debug)

    Raises:
        ValueError: For invalid inputs or unsupported methods.
    """

    filtered = _validate_and_filter_times(completion_times)

    if t_min <= 0:
        raise ValueError("t_min must be > 0.")

    if t_max is None:
        t_max_value = max(filtered)
    else:
        t_max_value = float(t_max)

    if t_max_value < t_min:
        raise ValueError("t_max must be >= t_min.")

    if method not in {"events", "grid"}:
        raise ValueError("method must be either 'events' or 'grid'.")

    if method == "grid" and step <= 0:
        raise ValueError("step must be > 0 when method is 'grid'.")

    completion_times_sorted = sorted(filtered)

    candidates: List[float] = []
    include_t_min = False

    if method == "events":
        unique_times = sorted(set(completion_times_sorted))
        candidates = unique_times
        if t_min <= t_max_value and all(abs(t_min - value) > EPSILON for value in candidates):
            include_t_min = True
            candidates = sorted(set([t_min] + candidates))
    else:
        span = t_max_value - t_min
        steps = int(math.floor(span / step)) + 1
        candidates = [t_min + i * step for i in range(steps + 1) if t_min + i * step <= t_max_value + EPSILON]

    if not candidates:
        raise ValueError("No candidate deadlines available after filtering.")

    peak_deadline = candidates[0]
    peak_count, peak_ddle = ddle_at_t(completion_times_sorted, peak_deadline)
    tie_count = 1

    for t in candidates[1:]:
        count, ddle = ddle_at_t(completion_times_sorted, t)
        if ddle > peak_ddle + EPSILON:
            peak_deadline = t
            peak_ddle = ddle
            peak_count = count
            tie_count = 1
        elif abs(ddle - peak_ddle) <= EPSILON:
            tie_count += 1
            if t > peak_deadline:
                peak_deadline = t
                peak_ddle = ddle
                peak_count = count

    debug = {
        "method": method,
        "candidate_count": len(candidates),
        "filtered_count": len(filtered),
        "tie_count": tie_count,
        "included_t_min": include_t_min,
    }

    return peak_deadline, peak_ddle, peak_count, debug


if __name__ == "__main__":
    sample_times = [30, 40, 60, 200]
    peak_deadline, peak_ddle, completed_count, debug = find_peak_ddle(sample_times)
    print("Peak deadline:", peak_deadline)
    print("Peak DDL-E:", peak_ddle)
    print("Completed count:", completed_count)
    print("Debug:", debug)

    sorted_times = sorted(sample_times)
    candidates = sorted(set(sorted_times))
    if 1.0 not in candidates:
        candidates = sorted([1.0] + candidates)

    print("\nCandidate DDL-E values:")
    for t in candidates:
        count, ddle = ddle_at_t(sorted_times, t)
        print(f"t={t:.2f}s count={count} ddle={ddle:.6f}")
