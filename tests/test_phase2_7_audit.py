"""Phase 2.7 independent audit tests: all 9 TTC cases, CPA, validity, and data integrity."""

import math

import pytest

from opendrivelab.scenarios.phase2_7_scenarios import evaluate_scenario_validity
from opendrivelab.tracking.object_tracker import (
    compute_crossing_cpa,
    compute_object_ttc,
    compute_time_headway,
)


def test_ttc_case_1_stationary_obstacle() -> None:
    # gap=20m, ego=10 m/s, obj=0 m/s -> closing=10 m/s, TTC=2.0 s, THW=2.0 s
    closing, ttc = compute_object_ttc(20.0, 10.0, 0.0)
    assert closing == pytest.approx(10.0)
    assert ttc == pytest.approx(2.0)
    assert compute_time_headway(20.0, 10.0) == pytest.approx(2.0)


def test_ttc_case_2_approaching_vehicle() -> None:
    # gap=30m, ego=15 m/s, obj=5 m/s -> closing=10 m/s, TTC=3.0 s, THW=2.0 s (distinct!)
    closing, ttc = compute_object_ttc(30.0, 15.0, 5.0)
    assert closing == pytest.approx(10.0)
    assert ttc == pytest.approx(3.0)
    assert compute_time_headway(30.0, 15.0) == pytest.approx(2.0)


def test_ttc_case_3_receding_vehicle() -> None:
    closing, ttc = compute_object_ttc(25.0, 8.0, 14.0)
    assert closing == pytest.approx(-6.0)
    assert ttc is None


def test_ttc_case_4_equal_velocity_vehicle() -> None:
    closing, ttc = compute_object_ttc(15.0, 12.0, 12.0)
    assert closing == pytest.approx(0.0)
    assert ttc is None


def test_ttc_case_5_zero_relative_velocity() -> None:
    closing, ttc = compute_object_ttc(10.0, 0.0, 0.0)
    assert closing == pytest.approx(0.0)
    assert ttc is None
    assert compute_time_headway(10.0, 0.0) is None


def test_ttc_case_6_non_finite_velocity() -> None:
    assert compute_object_ttc(10.0, math.nan, 5.0) == (None, None)
    assert compute_object_ttc(10.0, 5.0, math.inf) == (None, None)
    assert compute_object_ttc(10.0, -math.inf, 5.0) == (None, None)
    assert compute_crossing_cpa((10.0, 0.0), (math.nan, 1.0)) == (None, None)


def test_ttc_case_7_missing_position() -> None:
    assert compute_object_ttc(None, 10.0, 5.0) == (None, None)
    assert compute_time_headway(None, 10.0) is None
    assert compute_crossing_cpa(None, (-5.0, 0.0)) == (None, None)


def test_ttc_case_8_crossing_vehicle_cpa() -> None:
    # Object at (20, 10) moving with rel_vel = (-10, -5) -> hits (0, 0) at t=2.0 s
    t_cpa, sep = compute_crossing_cpa((20.0, 10.0), (-10.0, -5.0))
    assert t_cpa == pytest.approx(2.0)
    assert sep == pytest.approx(0.0, abs=1e-9)

    # Diverging crossing object -> (None, None)
    assert compute_crossing_cpa((20.0, 10.0), (10.0, 5.0)) == (None, None)


def test_ttc_case_9_lateral_cut_in_cpa() -> None:
    # Adjacent vehicle at (16m ahead, 4m left), closing 4 m/s longitudinally, 1 m/s inward
    t_cpa, sep = compute_crossing_cpa((16.0, 4.0), (-4.0, -1.0))
    assert t_cpa == pytest.approx(4.0)
    assert sep == pytest.approx(0.0, abs=1e-9)


def test_scenario_validity_checker() -> None:
    valid = evaluate_scenario_validity(
        actor_spawned=True,
        entered_interaction_zone=True,
        lateral_displacement_m=3.1,
        min_longitudinal_gap_m=8.5,
        valid_ttc_count=12,
    )
    assert valid["scenario_valid"] is True
    assert valid["validity_notes"] == "ok"

    invalid = evaluate_scenario_validity(
        actor_spawned=True,
        entered_interaction_zone=False,
        lateral_displacement_m=0.1,
        min_longitudinal_gap_m=22.0,
        valid_ttc_count=0,
    )
    assert invalid["scenario_valid"] is False
    assert "actor_never_entered_interaction_zone" in invalid["validity_notes"]
    assert "insufficient_relative_motion" in invalid["validity_notes"]
