from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

def load_xy(path: Path) -> pd.DataFrame:
    data_frame = pd.read_csv(path)
    if set(data_frame.columns) != {"x", "y"}:
        raise ValueError("Expected columns 'x' and 'y' in the input CSV.")
    return data_frame

def parametric_curve(
    t_values: np.ndarray, theta_degrees: float, growth_factor: float, x_shift: float
) -> tuple[np.ndarray, np.ndarray]:
    # Convert θ into radians so trigonometric functions operate on consistent units.
    theta = np.deg2rad(theta_degrees)
    sinusoid = np.sin(0.3 * t_values)
    exp_term = np.exp(growth_factor * np.abs(t_values))
    modulation = exp_term * sinusoid
    fitted_x = t_values * np.cos(theta) - modulation * np.sin(theta) + x_shift
    fitted_y = 42.0 + t_values * np.sin(theta) + modulation * np.cos(theta)
    return fitted_x, fitted_y

def l1_error(
    params: np.ndarray,
    t_values: np.ndarray,
    observed_x: np.ndarray,
    observed_y: np.ndarray,
) -> float:
    theta_degrees, growth_factor, x_shift = params
    fitted_x, fitted_y = parametric_curve(t_values, theta_degrees, growth_factor, x_shift)

    # Project observed samples onto the candidate curve direction to recover ordering.
    theta = np.deg2rad(theta_degrees)
    direction = np.array([np.cos(theta), np.sin(theta)])
    obs_vectors = np.column_stack(
        (observed_x - x_shift, observed_y - 42.0),
    )
    projections = obs_vectors @ direction
    order = np.argsort(projections)

    x_sorted = observed_x[order]
    y_sorted = observed_y[order]

    return np.sum(np.abs(fitted_x - x_sorted) + np.abs(fitted_y - y_sorted))

def optimize_params(
    t_values: np.ndarray,
    observed_x: np.ndarray,
    observed_y: np.ndarray,
    seed: int | None = None,
) -> dict[str, float]:
    bounds = [
        (0.0, 50.0),   # theta in degrees
        (-0.05, 0.05), # M
        (0.0, 100.0),  # X offset
    ]
    result_global = differential_evolution(
        l1_error,
        bounds=bounds,
        args=(t_values, observed_x, observed_y),
        # Differential evolution handles global exploration under simple bounds.
        strategy="best1bin",
        maxiter=500,
        tol=1e-7,
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=True,
        seed=seed,
        updating="deferred",
        workers=1,
    )
    local_guess = result_global.x
    result_local = minimize(
        l1_error,
        x0=local_guess,
        args=(t_values, observed_x, observed_y),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    best = min(result_global, result_local, key=lambda res: res.fun)
    theta_degrees, growth_factor, x_shift = best.x
    return {
        "theta_degrees": float(theta_degrees),
        "growth_factor": float(growth_factor),
        "x_shift": float(x_shift),
        "objective": float(best.fun),
        "global_success": bool(result_global.success),
        "local_success": bool(result_local.success),
    }

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("/Users/viswanathadarsh/Desktop/Flam/xy_data.csv"),
        help="Path to the xy data CSV file.",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Optional output path for a diagnostic plot (PNG).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2025,
        help="Random seed for the global optimizer.",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    data_frame = load_xy(args.data)
    num_points = len(data_frame)
    t_values = np.linspace(6.0, 60.0, num_points, endpoint=True)
    observed_x = data_frame["x"].to_numpy()
    observed_y = data_frame["y"].to_numpy()
    fit_result = optimize_params(t_values, observed_x, observed_y, seed=args.seed)
    print("Optimized parameters:")
    print(f"  theta (degrees): {fit_result['theta_degrees']:.6f}")
    print(f"  M:               {fit_result['growth_factor']:.6f}")
    print(f"  X:               {fit_result['x_shift']:.6f}")
    print(f"  L1 objective:    {fit_result['objective']:.6f}")
    print(f"  global success:  {fit_result['global_success']}")
    print(f"  local success:   {fit_result['local_success']}")

    if args.plot:
        import matplotlib.pyplot as plt

        fitted_x, fitted_y = parametric_curve(
            t_values,
            fit_result["theta_degrees"],
            fit_result["growth_factor"],
            fit_result["x_shift"],
        )
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(
            observed_x,
            observed_y,
            s=10,
            c="tab:blue",
            alpha=0.6,
            label="Observed",
        )
        ax.plot(
            fitted_x,
            fitted_y,
            c="tab:orange",
            linewidth=2,
            label="Fitted curve",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Parametric Curve Fit")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()

