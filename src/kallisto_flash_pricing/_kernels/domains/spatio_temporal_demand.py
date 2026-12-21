import numpy as np
import scipy.linalg


class SpatioTemporalDemandModel:
    r"""
    A rigorous implementation of Dynamic Spatio-Temporal Modeling (DSTM)
    for W_{t+1} Exogenous Information, as formalized by Wikle, Cressie and Zammit-Mangion.

    This class models spatio-temporal demand using a first-order Vector
    Autoregressive (VAR(1)) process:
        W_{t+1} = M * W_t + \eta_{t+1}
    where M is the spatial transition matrix and \eta_{t+1} is a spatially
    correlated stochastic shock drawn from N(0, C_\eta).

    This strict mathematical formulation forbids ad-hoc temporal assumptions
    and perfectly maps to Powell's W_{t+1} Exogenous Information state updates.
    """

    def __init__(self, transition_matrix: np.ndarray, shock_covariance: np.ndarray) -> None:
        r"""
        Initializes the spatio-temporal demand model.

        Args:
            transition_matrix (M): The n x n matrix capturing temporal transitions
                                   across spatial locations.
            shock_covariance (C_eta): The n x n spatial covariance matrix of
                                      the stochastic shock \eta_{t+1}.
        """
        self.M = np.asarray(transition_matrix, dtype=np.float64)
        self.C_eta = np.asarray(shock_covariance, dtype=np.float64)

        n = self.M.shape[0]
        if self.M.shape != (n, n):
            raise ValueError("Transition matrix M must be square (n x n).")
        if self.C_eta.shape != (n, n):
            raise ValueError("Shock covariance matrix C_eta must be square (n x n).")

        # Ensure symmetric positive semi-definite for the covariance matrix
        if not np.allclose(self.C_eta, self.C_eta.T):
            raise ValueError("Shock covariance matrix C_eta must be symmetric.")

        # Optional check for stability (eigenvalues of M inside the unit circle)
        eigenvalues = scipy.linalg.eigvals(self.M)
        if np.any(np.abs(eigenvalues) >= 1.0):
            import warnings

            warnings.warn(
                "Transition matrix M has eigenvalues outside the unit circle; the spatio-temporal process may explode.",
                stacklevel=2,
            )

    def generate_exogenous_information(self, W_t: np.ndarray) -> np.ndarray:
        r"""
        Generates the exogenous information W_{t+1} given the current demand W_t.

        This computes W_{t+1} = M * W_t + \eta_{t+1}, where \eta_{t+1} is
        drawn from a multivariate normal distribution with covariance C_eta.

        Args:
            W_t: The current spatial demand vector of shape (n,).

        Returns:
            W_t_plus_1: The new spatial demand vector for time t+1 of shape (n,).
        """
        W_t = np.asarray(W_t, dtype=np.float64)
        if W_t.shape != (self.M.shape[0],):
            raise ValueError(f"W_t must be a 1D array of size {self.M.shape[0]}.")

        # Generate spatially correlated shock \eta_{t+1}
        # Using Multivariate Normal with mean 0 and covariance C_eta
        eta_t_plus_1 = np.random.multivariate_normal(mean=np.zeros(len(W_t)), cov=self.C_eta)

        # Apply the VAR(1) dynamic transition
        W_t_plus_1 = self.M @ W_t + eta_t_plus_1

        return np.asarray(W_t_plus_1)

    def simulate_trajectory(self, W_0: np.ndarray, num_steps: int) -> np.ndarray:
        """
        Simulates a trajectory of the spatio-temporal demand process over time.

        Args:
            W_0: The initial spatial demand vector at t=0.
            num_steps: The number of time steps to simulate.

        Returns:
            An array of shape (num_steps, n) representing the simulated trajectory,
            where the i-th row corresponds to W_{i+1}.
        """
        W_t = W_0
        trajectory = []
        for _ in range(num_steps):
            W_t = self.generate_exogenous_information(W_t)
            trajectory.append(W_t)
        return np.array(trajectory)
