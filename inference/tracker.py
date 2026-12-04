import numpy as np

VELOCITY_PROCESS_NOISE_FACTOR = 2.0
UNINFORMED_INITIAL_VARIANCE = 1000.0


class KalmanBallTracker:
    """Kalman filter for smoothing ball position detections.

    State: [x, y, vx, vy] -- position and velocity.
    Measurement: [x, y] -- detected ball position.
    """

    def __init__(self, process_noise: float = 50.0, measurement_noise: float = 5.0):
        self.F = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float64,
        )

        self.H = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=np.float64,
        )

        self.Q = np.eye(4, dtype=np.float64) * process_noise
        self.Q[2, 2] *= VELOCITY_PROCESS_NOISE_FACTOR
        self.Q[3, 3] *= VELOCITY_PROCESS_NOISE_FACTOR

        self.R = np.eye(2, dtype=np.float64) * measurement_noise

        self.reset()

    def _predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def _correct(self, z: np.ndarray):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = z.reshape(2, 1) - self.H @ self.x
        self.x = self.x + K @ y
        identity = np.eye(4, dtype=np.float64)
        self.P = (identity - K @ self.H) @ self.P

    def update(self, x: float, y: float) -> tuple[float, float]:
        """Update tracker with a new measurement and return smoothed position."""
        measurement = np.array([x, y], dtype=np.float64)

        if not self._initialized:
            self.x[:2] = measurement.reshape(2, 1)
            self._initialized = True
        else:
            self._predict()
            self._correct(measurement)

        return (float(self.x[0, 0]), float(self.x[1, 0]))

    def predict(self) -> tuple[float, float]:
        self._predict()
        return (float(self.x[0, 0]), float(self.x[1, 0]))

    def reset(self):
        self.x = np.zeros((4, 1), dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * UNINFORMED_INITIAL_VARIANCE
        self._initialized = False
