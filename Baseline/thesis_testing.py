"""Shared numerical evaluation functions and a standalone CSV benchmark runner.

Offline (teacher-forced): predict the next ratio on an RK45 baseline trajectory.
Online (closed-loop): let NN predictions control the trajectory after warm-up.
evaluate_baseline.py imports these functions and adds plots and a readable report.
Importing this module does not load weights or run the benchmark; main() does.

The code calls the baseline 'PI' for consistency with the other project scripts.
Its actual controller is implemented by RK45_counting in rk45utils.py.
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import RK45, solve_ivp

from nn_model import load_ensemble
from rk45utils import (
    NUM_HIST,
    RK45_counting,
    build_feature,
    stiffness_estimate,
    trial_step,
)


# Statistics/results use this directory. load_ensemble uses relative weight paths,
# so standalone execution needs this directory as the working directory.
ROOT = Path(__file__).resolve().parent
# Test tolerances and a tighter reference solve used to estimate solution error.
TOLERANCES = (1e-4, 1e-6, 1e-8)
REFERENCE_RTOL = 1e-12
REFERENCE_ATOL = 1e-14
MAX_STEPS = 100_000
SEVERE_RATIO_DIFFERENCE = 0.2


# Benchmark right-hand sides. Lotka-Volterra is not part of the training data.
def exponential_decay(t, y):
    return -2.0 * y


def multiple_scales(t, y):
    k = 1000.0
    return -k * (y - np.cos(t)) - np.sin(t)


def lotka_volterra(t, y):
    prey, predator = y
    alpha, beta, delta, gamma = 1.5, 1.0, 1.0, 3.0
    return [alpha * prey - beta * prey * predator,
            delta * prey * predator - gamma * predator]


# Fixed initial conditions and reference methods make reruns comparable.
CASES = [
    {
        "name": "in_family_nonstiff_exp_decay",
        "fcn": exponential_decay,
        "initial_conditions": [[0.75], [1.25], [2.5]],
        "t_span": (0.0, 10.0),
        "reference_method": "DOP853",
    },
    {
        "name": "in_family_stiff_multiple_scales_k1000",
        "fcn": multiple_scales,
        "initial_conditions": [[0.25], [1.5], [2.5]],
        "t_span": (0.0, 6.0 * np.pi),
        "reference_method": "Radau",
    },
    {
        "name": "unseen_lotka_volterra",
        "fcn": lotka_volterra,
        "initial_conditions": [[10.0, 5.0], [8.0, 4.0], [12.0, 6.0]],
        "t_span": (0.0, 10.0),
        "reference_method": "DOP853",
    },
]


def run_pi(fcn, y0, t_span, tol):
    """Integrate with baseline error control and retain states/work/failure details."""
    # SciPy's PI-controlled RK45 is the adaptive-controller baseline.
    solver = RK45_counting(
        fcn, t_span[0], y0, t_span[1], rtol=tol, atol=tol
    )
    times = [float(solver.t)]
    states = [solver.y.copy()]
    failure = ""

    while solver.status == "running" and solver.accepted_steps < MAX_STEPS:
        try:
            solver.step()
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            break
        if solver.status == "failed":
            failure = "RK45 step failed"
            break
        times.append(float(solver.t))
        states.append(solver.y.copy())

    if solver.status == "running" and not failure:
        failure = "maximum step count reached"

    # Keep accepted/rejected work and local RK error estimates for comparison.
    return {
        "times": np.asarray(times),
        "states": np.asarray(states),
        "accepted_steps": solver.accepted_steps,
        "rejected_steps": solver.rejected_steps,
        "nfev": solver.nfev,
        "error_estimates": np.asarray(solver.error_norms),
        "success": solver.status == "finished",
        "failure": failure,
    }


def run_nn(fcn, y0, t_span, tol, model, train_mean, train_std, sol_component):
    """Warm up with RK45, then take NN-chosen steps without error-based rejection.

    Every new NN state is used to construct the next input: prediction errors can
    therefore accumulate and move inputs away from the training distribution.
    The solver object supplies the RK tableau and function counter after warm-up;
    times/states/steps hold the current NN trajectory, not solver.t/solver.y.
    """
    # The same RK45 tableau is used for steps, but after warm-up the NN selects h.
    solver = RK45_counting(
        fcn, t_span[0], y0, t_span[1], rtol=tol, atol=tol
    )
    times = [float(solver.t)]
    states = [solver.y.copy()]
    steps = []
    error_estimates = []
    failure = ""

    while times[-1] < t_span[1] and len(steps) < MAX_STEPS:
        # Use PI briefly to collect enough history for the trained feature vector.
        if len(times) <= NUM_HIST + 3:
            try:
                solver.step()
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
                break
            if solver.status == "failed":
                failure = "RK45 warm-up step failed"
                break
            h = float(solver.t - times[-1])
            steps.append(h)
            times.append(float(solver.t))
            states.append(solver.y.copy())
            error_estimates.append(solver.error_norms[-1])
            continue

        # Build the exact feature schema used by training and normalize it with
        # the statistics saved alongside this ensemble.
        current_t = times[-1]
        current_y = states[-1]
        window = NUM_HIST + 1
        derivs = [
            float(np.asarray(fcn(t, y)).reshape(-1)[sol_component])
            for t, y in zip(times[-window:], states[-window:])
        ]
        feature = build_feature(
            times[-window:],
            derivs,
            steps[-(NUM_HIST + 2):],
            tol,
            current_y[sol_component],
            stiffness_estimate(fcn, current_t, current_y),
        )
        if not np.all(np.isfinite(feature)):
            failure = "non-finite feature vector"
            break

        standardized = (np.asarray(feature).reshape(1, -1) - train_mean) / train_std
        with torch.inference_mode():
            log_ratio = float(
                model(torch.tensor(standardized, dtype=torch.float32)).item()
            )
        # Training targets are log(h_next / h_previous); invert the log here.
        ratio = float(np.exp(log_ratio))
        h = min(steps[-1] * ratio, t_span[1] - current_t)
        # Also catch positive steps too small to advance floating-point time.
        if not np.isfinite(h) or h <= 0 or current_t + h <= current_t:
            failure = f"invalid predicted step size: {h}"
            break

        try:
            # Take the NN-proposed step once. No rejection/shrink-and-retry loop is
            # applied; the error estimate is recorded to expose over-tolerance steps.
            next_y, error_norm = trial_step(solver, current_t, current_y, h)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            break
        if not np.all(np.isfinite(next_y)) or not np.isfinite(error_norm):
            failure = "non-finite trial solution or error estimate"
            break

        steps.append(float(h))
        times.append(float(current_t + h))
        states.append(next_y.copy())
        error_estimates.append(float(error_norm))

    if times[-1] < t_span[1] and not failure:
        failure = "maximum step count reached"

    # Rejections are zero for NN-proposed steps; warm-up PI rejections remain counted.
    return {
        "times": np.asarray(times),
        "states": np.asarray(states),
        "accepted_steps": len(steps),
        "rejected_steps": solver.rejected_steps,
        "nfev": solver.nfev,
        "error_estimates": np.asarray(error_estimates),
        "success": times[-1] >= t_span[1] and not failure,
        "failure": failure,
    }


def run_teacher_forced(case, y0, tol, pi_result, model, train_mean, train_std,
                       sol_component):
    """Predict ratios on the PI trajectory without letting NN predictions affect it."""
    times = pi_result["times"]
    states = pi_result["states"]
    steps = np.diff(times)
    # steps[i] advances states[i] to states[i+1]. Features at states[i]
    # may use only earlier steps; steps[i] is the held-out target step.
    predicted_ratios = []
    pi_ratios = []
    prediction_rows = []

    # At each eligible PI state, compare the NN proposal with PI's next accepted step.
    # Exclude only the terminal step of completed PI trajectories.
    for index in range(NUM_HIST + 3, len(steps) - int(pi_result["success"])):
        window_start = index - NUM_HIST
        window_times = times[window_start:index + 1]
        window_states = states[window_start:index + 1]
        derivs = [
            float(np.asarray(case["fcn"](t, y)).reshape(-1)[sol_component])
            for t, y in zip(window_times, window_states)
        ]
        feature = build_feature(
            window_times,
            derivs,
            steps[index - (NUM_HIST + 2):index],
            tol,
            states[index][sol_component],
            stiffness_estimate(case["fcn"], times[index], states[index]),
        )
        if not np.all(np.isfinite(feature)):
            continue

        standardized = (np.asarray(feature).reshape(1, -1) - train_mean) / train_std
        with torch.inference_mode():
            log_ratio = float(
                model(torch.tensor(standardized, dtype=torch.float32)).item()
            )
        predicted_ratio = float(np.exp(log_ratio))
        # Compare both controllers' next-step proposal relative to the same last h.
        pi_ratio = float(steps[index] / steps[index - 1])
        if np.isfinite(predicted_ratio) and np.isfinite(pi_ratio):
            predicted_ratios.append(predicted_ratio)
            pi_ratios.append(pi_ratio)
            prediction_rows.append({
                "case": case["name"],
                "initial_condition": repr(list(y0)),
                "tol": tol,
                "pi_step_index": index,
                "pi_ratio": pi_ratio,
                "nn_ratio": predicted_ratio,
                "absolute_ratio_difference": abs(predicted_ratio - pi_ratio),
                "direction_disagreement": bool(
                    (predicted_ratio - 1.0) * (pi_ratio - 1.0) < 0
                ),
            })

    predicted_ratios = np.asarray(predicted_ratios)
    pi_ratios = np.asarray(pi_ratios)
    if predicted_ratios.size == 0:
        ratio_mae = ratio_rmse = relative_error = direction_agreement = float("nan")
        severe_wrong_count = 0
        severe_wrong_pct = float("nan")
    else:
        # Ratio errors describe imitation, not solution accuracy. Direction tests
        # ask whether the controller increases (>1) or decreases (<1) the step.
        difference = predicted_ratios - pi_ratios
        ratio_mae = float(np.mean(np.abs(difference)))
        ratio_rmse = float(np.sqrt(np.mean(difference**2)))
        relative_error = float(
            np.mean(np.abs(difference) / np.maximum(np.abs(pi_ratios), 1e-12))
        )
        direction_agreement = float(
            np.mean((predicted_ratios > 1.0) == (pi_ratios > 1.0))
        )
        # Match the prior criterion: opposite step directions and a large ratio gap.
        severe_wrong = (
            ((predicted_ratios - 1.0) * (pi_ratios - 1.0) < 0)
            & (np.abs(difference) > SEVERE_RATIO_DIFFERENCE)
        )
        severe_wrong_count = int(np.sum(severe_wrong))
        severe_wrong_pct = float(100.0 * np.mean(severe_wrong))

    return {
        "case": case["name"],
        "initial_condition": repr(list(y0)),
        "evaluation_mode": "teacher_forced_imitation",
        "controller": "NN_vs_PI_ratio",
        "tol": tol,
        "reference_method": "",
        "reference_rtol": "",
        "success": pi_result["success"],
        "failure": pi_result["failure"],
        "accepted_steps": "",
        "rejected_steps": "",
        "function_evaluations": "",
        "max_abs_solution_error": "",
        "max_error_in_tolerance_units": "",
        "steps_with_error_estimate_over_1": "",
        "max_step_error_estimate": "",
        "ratio_predictions": int(predicted_ratios.size),
        "ratio_mae": ratio_mae,
        "ratio_rmse": ratio_rmse,
        "ratio_mean_relative_error": relative_error,
        "ratio_direction_agreement": direction_agreement,
        "severe_wrong_behavior_threshold": SEVERE_RATIO_DIFFERENCE,
        "severe_wrong_behavior_count": severe_wrong_count,
        "severe_wrong_behavior_pct": severe_wrong_pct,
        "_prediction_rows": prediction_rows,
    }


def summarize(case, y0, tol, controller, result, reference):
    """Measure solution error at this trajectory's nodes and summarize solver work.

    success means the interval finished; it does not imply an accuracy pass.
    Global error against the reference differs from the embedded local RK estimate.
    """
    # Dense reference output lets each solver be scored at its own accepted times.
    reference_states = reference.sol(result["times"]).T
    absolute_errors = np.abs(result["states"] - reference_states)
    # Scale by the requested local tolerance scale for an interpretable error ratio.
    tolerance_scale = tol * (1.0 + np.abs(reference_states))
    scaled_errors = absolute_errors / tolerance_scale
    estimates = result["error_estimates"]

    return {
        "case": case["name"],
        "initial_condition": repr(list(y0)),
        "evaluation_mode": "closed_loop_solver",
        "controller": controller,
        "tol": tol,
        "reference_method": case["reference_method"],
        "reference_rtol": REFERENCE_RTOL,
        "success": result["success"],
        "failure": result["failure"],
        "accepted_steps": result["accepted_steps"],
        "rejected_steps": result["rejected_steps"],
        "function_evaluations": result["nfev"],
        "max_abs_solution_error": float(np.max(absolute_errors)),
        "max_error_in_tolerance_units": float(np.max(scaled_errors)),
        "steps_with_error_estimate_over_1": int(np.sum(estimates > 1.0)),
        "max_step_error_estimate": (
            float(np.max(estimates)) if estimates.size else 0.0
        ),
        "ratio_predictions": "",
        "ratio_mae": "",
        "ratio_rmse": "",
        "ratio_mean_relative_error": "",
        "ratio_direction_agreement": "",
        "severe_wrong_behavior_threshold": SEVERE_RATIO_DIFFERENCE,
        "severe_wrong_behavior_count": "",
        "severe_wrong_behavior_pct": "",
    }


def evaluate_case(case, y0, tol, model, train_mean, train_std):
    """Return offline metrics and two online summaries (baseline, then NN)."""
    # Build a high-accuracy continuous reference before running either controller.
    t0, tf = case["t_span"]
    reference = solve_ivp(
        case["fcn"],
        (t0, tf),
        y0,
        method=case["reference_method"],
        rtol=REFERENCE_RTOL,
        atol=REFERENCE_ATOL,
        dense_output=True,
    )
    if not reference.success:
        raise RuntimeError(f"Reference solve failed for {case['name']}: {reference.message}")

    pi_result = run_pi(case["fcn"], y0, case["t_span"], tol)
    # Match training's rule: construct features from the component with greatest range.
    component = int(np.argmax(np.ptp(pi_result["states"], axis=0)))
    nn_result = run_nn(
        case["fcn"], y0, case["t_span"], tol,
        model, train_mean, train_std, component,
    )
    return [
        run_teacher_forced(
            case, y0, tol, pi_result, model, train_mean, train_std, component
        ),
        summarize(case, y0, tol, "PI", pi_result, reference),
        summarize(case, y0, tol, "NN", nn_result, reference),
    ]


def main():
    # Standalone CSV suite: all three ICs per ODE, three tolerances, 100000-step
    # limit by default. evaluate_baseline instead adds plots and a report, with
    # one IC per ODE and a configurable 20000-step default limit.
    parser = argparse.ArgumentParser(
        description="Compare the saved NN ensemble and PI RK45 on fixed benchmarks."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run only exponential decay at tolerance 1e-4 to verify setup",
    )
    args = parser.parse_args()

    # Load the saved ensemble and its training-time feature normalization.
    torch.set_num_threads(1)
    model = load_ensemble()
    stats = np.load(ROOT / "standardization_NN3.npz")
    train_mean, train_std = stats["mean"], stats["std"]

    cases = CASES[:1] if args.smoke else CASES
    tolerances = (1e-4,) if args.smoke else TOLERANCES
    teacher_rows = []
    closed_loop_rows = []
    prediction_rows = []
    for case in cases:
        initial_conditions = case["initial_conditions"][:1] if args.smoke else case["initial_conditions"]
        for y0 in initial_conditions:
            for tol in tolerances:
                print(
                    f"Running {case['name']} y0={y0} tol={tol:g}",
                    flush=True,
                )
                start = time.perf_counter()
                case_rows = evaluate_case(
                    case, y0, tol, model, train_mean, train_std
                )
                elapsed = time.perf_counter() - start
                for row in case_rows:
                    row["case_wall_seconds"] = elapsed
                    prediction_rows.extend(row.pop("_prediction_rows", []))
                    if row["evaluation_mode"] == "teacher_forced_imitation":
                        teacher_rows.append(row)
                        print(
                            f"  teacher-forced NN-vs-PI: "
                            f"n={row['ratio_predictions']}, "
                            f"ratio RMSE={row['ratio_rmse']:.3g}, "
                            f"direction agreement={row['ratio_direction_agreement']:.1%}, "
                            f"severe wrong={row['severe_wrong_behavior_pct']:.1f}% "
                            f"(ratio gap > {SEVERE_RATIO_DIFFERENCE:g})"
                        )
                    else:
                        closed_loop_rows.append(row)
                        print(
                            f"  closed-loop {row['controller']}: "
                            f"success={row['success']}, steps={row['accepted_steps']}, "
                            f"max scaled error={row['max_error_in_tolerance_units']:.3g}, "
                            f"over-1 estimates={row['steps_with_error_estimate_over_1']}"
                        )

    # Separate timestamped files distinguish ratio imitation from solver behavior.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outputs = [
        (ROOT / f"teacher_forced_results_{timestamp}.csv", teacher_rows),
        (ROOT / f"closed_loop_results_{timestamp}.csv", closed_loop_rows),
        (ROOT / f"teacher_forced_predictions_{timestamp}.csv", prediction_rows),
    ]
    for output, result_rows in outputs:
        if not result_rows:
            continue
        with output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(result_rows[0]))
            writer.writeheader()
            writer.writerows(result_rows)
        print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
