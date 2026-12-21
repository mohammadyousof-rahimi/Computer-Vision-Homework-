# Project 2 Report: 2D Constant-Velocity Kalman Filter

## 1. Objective
The objective is to implement a two-dimensional constant-velocity Kalman Filter using OpenCV. The filter estimates an object's position and velocity from noisy position measurements.

## 2. State-space model
The state vector is:

\[
\mathbf{x}_k = [x_k,\ y_k,\ v_{x,k},\ v_{y,k}]^T
\]

For a time interval \(\Delta t\), the constant-velocity transition model is:

\[
\mathbf{x}_k = F\mathbf{x}_{k-1} + \mathbf{w}_k
\]

where

\[
F =
\begin{bmatrix}
1&0&\Delta t&0\\
0&1&0&\Delta t\\
0&0&1&0\\
0&0&0&1
\end{bmatrix}
\]

The measurement contains position only:

\[
\mathbf{z}_k = H\mathbf{x}_k + \mathbf{v}_k,\quad
H =
\begin{bmatrix}
1&0&0&0\\
0&1&0&0
\end{bmatrix}
\]

Here, process noise represents uncertainty in the motion model and measurement noise represents uncertainty in the observed positions.

## 3. Simulation
The program simulates an object moving with constant horizontal and vertical velocities. Gaussian noise is added to the true positions to create noisy measurements. Measurements at time steps 30, 31, 32, 33, and 34 are removed to simulate five consecutive missing observations.

## 4. Prediction and correction
At every time step, the filter first predicts the next state using its motion model. If a measurement is available, `correct()` combines the prediction with the new measurement. If a measurement is missing, the correction step is skipped and the prediction is retained as the current estimate.

## 5. Q/R experiments
Two configurations are tested:
- Configuration A: lower process-noise covariance scalar Q = 0.01 and R = 9.0.
- Configuration B: higher process-noise covariance scalar Q = 0.5 and R = 9.0.

Q controls how much uncertainty is assigned to the motion model. R controls the assumed measurement noise. Increasing Q generally makes the filter more willing to adapt to measurements and model changes. Increasing R makes it trust measurements less and rely more on prediction. In the executed experiment, Configuration A produced position RMSE 1.676 and mean position covariance trace 5.277. Configuration B produced position RMSE 2.692 and mean position covariance trace 13.701. These results are specific to the simulation and random seed; the CSV file contains the full precision values.

## 6. Missing measurements and uncertainty
When measurements are missing, the filter cannot perform a correction. It continues to predict using the constant-velocity model. Prediction uncertainty generally grows during this period because process noise accumulates without measurement updates. When measurements return, correction can reduce uncertainty again.

## 7. Kalman Filter versus Particle Filter
A Kalman Filter represents the state estimate with a mean and covariance. In its standard form, it is efficient and works well for approximately linear systems with Gaussian noise. The constant-velocity model used here is linear.

A Particle Filter represents the probability distribution using many weighted samples (particles). It can represent nonlinear and non-Gaussian distributions and more complicated motion models, but it usually requires more computation and careful particle management.

The Kalman Filter is a suitable baseline for this linear constant-velocity example. A Particle Filter may be more appropriate when motion or measurement models are strongly nonlinear or uncertainty is multimodal.

## 8. Conclusion
The project implements a 2D constant-velocity Kalman Filter, compares two Q/R settings, visualizes measurements, predictions, and estimates, and tests five consecutive missing observations. The saved plots and CSV files provide the experimental evidence.
