"""Position/velocity tracking law shared by the waypoint and lab attitude controllers."""

import math

import numpy as np
from crazyflow.dynamics import load_params as load_dynamics_params
from ml_collections import ConfigDict
from scipy.spatial.transform import Rotation as R


class AttitudeTracking:
    """Track a world-frame reference with the original attitude-controller PID gains."""

    def init_tracking(self, config: ConfigDict) -> None:
        """Start the integrator at zero for this flight."""
        self._freq = config.env.freq

        # For more info on the models, check out https://github.com/learnsyslab/crazyflow
        drone_params = load_dynamics_params(config.sim.dynamics, config.sim.drone)
        self.drone_mass = drone_params["mass"]

        self.kp = np.array([0.4, 0.4, 1.25])
        self.ki = np.array([0.05, 0.05, 0.05])
        self.kd = np.array([0.2, 0.2, 0.4])
        self.ki_range = np.array([2.0, 2.0, 0.4])
        self.i_error = np.zeros(3)
        self.g = 9.81

    def track(
        self, obs: dict, des_pos: np.ndarray, des_vel: np.ndarray, des_yaw: float = 0.0
    ) -> np.ndarray:
        """Return roll, pitch, yaw field and collective thrust in SI units."""
        # Calculate the deviations from the desired trajectory
        pos_error = des_pos - obs["pos"]
        vel_error = des_vel - obs["vel"]

        # Update integral error
        self.i_error += pos_error * (1 / self._freq)
        self.i_error = np.clip(self.i_error, -self.ki_range, self.ki_range)

        # Compute target thrust
        target_thrust = np.zeros(3)
        target_thrust += self.kp * pos_error
        target_thrust += self.ki * self.i_error
        target_thrust += self.kd * vel_error
        target_thrust[2] += self.drone_mass * self.g

        # Update z_axis to the current orientation of the drone
        z_axis = R.from_quat(obs["quat"]).as_matrix()[:, 2]

        # update current thrust
        thrust_desired = target_thrust.dot(z_axis)

        # update z_axis_desired
        z_axis_desired = target_thrust / np.linalg.norm(target_thrust)
        x_c_des = np.array([math.cos(des_yaw), math.sin(des_yaw), 0.0])
        y_axis_desired = np.cross(z_axis_desired, x_c_des)
        y_axis_desired /= np.linalg.norm(y_axis_desired)
        x_axis_desired = np.cross(y_axis_desired, z_axis_desired)

        R_desired = np.vstack([x_axis_desired, y_axis_desired, z_axis_desired]).T
        euler_desired = R.from_matrix(R_desired).as_euler("xyz", degrees=False)

        action = np.concatenate([euler_desired, [thrust_desired]], dtype=np.float32)

        return action
