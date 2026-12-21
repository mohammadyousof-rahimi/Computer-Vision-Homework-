"""2D constant-velocity Kalman Filter experiment using OpenCV."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
SHOTS = BASE / "screenshots"


def simulate_data(n=80, seed=12):
    rng = np.random.default_rng(seed)
    dt = 1.0
    true_x = np.zeros((n, 4), dtype=float)  # x, y, vx, vy
    true_x[0] = [10, 15, 1.0, 0.65]
    for i in range(1, n):
        true_x[i] = [true_x[i-1, 0] + true_x[i-1, 2] * dt,
                     true_x[i-1, 1] + true_x[i-1, 3] * dt,
                     true_x[i-1, 2], true_x[i-1, 3]]
    measurements = true_x[:, :2] + rng.normal(0, 3.0, size=(n, 2))
    # Five consecutive missing measurements, represented by NaN.
    measurements[30:35] = np.nan
    return true_x, measurements


def make_filter(process_noise, measurement_noise):
    kf = cv2.KalmanFilter(4, 2)
    dt = 1.0
    kf.transitionMatrix = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)
    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], dtype=np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise
    kf.errorCovPost = np.eye(4, dtype=np.float32) * 10
    kf.statePost = np.array([[0], [0], [0], [0]], dtype=np.float32)
    return kf


def run_filter(measurements, q, r):
    kf = make_filter(q, r)
    estimates = []
    predictions = []
    uncertainties = []
    for z in measurements:
        prediction = kf.predict()
        predictions.append(prediction[:2, 0].copy())
        if np.all(np.isfinite(z)):
            measurement = np.array([[z[0]], [z[1]]], dtype=np.float32)
            corrected = kf.correct(measurement)
            estimates.append(corrected[:2, 0].copy())
        else:
            # No correction is possible: use the prediction as the current estimate.
            estimates.append(prediction[:2, 0].copy())
        uncertainties.append(float(np.trace(kf.errorCovPost[:2, :2])))
    return np.array(predictions), np.array(estimates), np.array(uncertainties)


def plot_experiment(true_state, measurements, predictions, estimates, uncertainties, name):
    RESULTS.mkdir(exist_ok=True)
    SHOTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(true_state[:, 0], true_state[:, 1], label="True trajectory", linewidth=2)
    valid = np.all(np.isfinite(measurements), axis=1)
    ax.scatter(measurements[valid, 0], measurements[valid, 1],
               label="Noisy measurements", s=18, alpha=0.6)
    ax.plot(predictions[:, 0], predictions[:, 1], "--", label="Predicted positions")
    ax.plot(estimates[:, 0], estimates[:, 1], label="Corrected/current estimates")
    ax.axvspan(30, 34, alpha=0.15, label="Five missing measurements")
    ax.set_title(f"2D Kalman Filter — {name}")
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(SHOTS / f"trajectory_{name}.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(uncertainties)
    ax.axvspan(30, 34, alpha=0.15, label="Missing measurements")
    ax.set_title(f"Position covariance trace — {name}")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Trace of position covariance")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(SHOTS / f"uncertainty_{name}.png", dpi=160)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    SHOTS.mkdir(exist_ok=True)
    truth, measurements = simulate_data()
    configurations = [
        ("config_A_low_Q", 0.01, 9.0),
        ("config_B_high_Q", 0.5, 9.0)
    ]
    summary = []
    for name, q, r in configurations:
        pred, est, uncertainty = run_filter(measurements, q, r)
        plot_experiment(truth, measurements, pred, est, uncertainty, name)
        rmse = float(np.sqrt(np.mean((est - truth[:, :2]) ** 2)))
        summary.append({"configuration": name, "Q_scalar": q, "R_scalar": r,
                        "position_RMSE": rmse,
                        "mean_position_covariance_trace": float(np.mean(uncertainty))})
        frame = pd.DataFrame({
            "time_step": np.arange(len(truth)),
            "true_x": truth[:, 0], "true_y": truth[:, 1],
            "measurement_x": measurements[:, 0], "measurement_y": measurements[:, 1],
            "prediction_x": pred[:, 0], "prediction_y": pred[:, 1],
            "estimate_x": est[:, 0], "estimate_y": est[:, 1],
            "position_covariance_trace": uncertainty
        })
        frame.to_csv(RESULTS / f"{name}_data.csv", index=False)
    pd.DataFrame(summary).to_csv(RESULTS / "configuration_comparison.csv", index=False)
    print("Five consecutive measurements are missing at time steps 30–34.")
    print(pd.DataFrame(summary).to_string(index=False))
    print("Plots and CSV results saved in results/ and screenshots/.")


if __name__ == "__main__":
    main()
