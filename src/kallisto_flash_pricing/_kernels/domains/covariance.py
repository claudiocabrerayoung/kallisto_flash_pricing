import numpy as np
import scipy.linalg


class MultivariateDemandModel:
    """
    A rigorous implementation of Multivariate Demand Modeling using
    Principal Component Analysis (PCA) as specified by Johnson & Wichern (2013).

    This class explicitly forbids the assumption of independent and identically
    distributed (i.i.d) variables for multivariate demand, and instead strictly
    relies on the sample or population covariance matrix to capture interactions.
    """

    def __init__(self, mean: np.ndarray, covariance: np.ndarray):
        """
        Initializes the model with the mean vector and covariance matrix.

        Args:
            mean: The mean vector of the demand variables (shape: p).
            covariance: The full covariance matrix (shape: p x p).
        """
        self.mean = np.asarray(mean, dtype=np.float64)
        self.covariance = np.asarray(covariance, dtype=np.float64)

        if self.covariance.shape[0] != self.covariance.shape[1]:
            raise ValueError("Covariance matrix must be square.")
        if self.mean.shape[0] != self.covariance.shape[0]:
            raise ValueError("Mean vector size must match covariance matrix dimensions.")

        # Ensure symmetric positive semi-definite
        if not np.allclose(self.covariance, self.covariance.T):
            raise ValueError("Covariance matrix must be symmetric.")

        self._eigenvalues: np.ndarray | None = None
        self._eigenvectors: np.ndarray | None = None
        self._decompose()

    def _decompose(self) -> None:
        """
        Computes the eigenvalue-eigenvector pairs for the covariance matrix.
        """
        eigenvalues, eigenvectors = scipy.linalg.eigh(self.covariance)
        # Sort in descending order of eigenvalues
        idx = np.argsort(eigenvalues)[::-1]
        self._eigenvalues = eigenvalues[idx]
        self._eigenvectors = eigenvectors[:, idx]

    @classmethod
    def fit_from_data(cls, data: np.ndarray) -> "MultivariateDemandModel":
        """
        Fits the Multivariate Demand Model using historical data.

        Args:
            data: An n x p matrix of n historical demand observations across p products.

        Returns:
            An instantiated MultivariateDemandModel.
        """
        mean = np.mean(data, axis=0)
        # Sample covariance matrix (ddof=1 for unbiased estimator)
        covariance = np.cov(data, rowvar=False, ddof=1)
        return cls(mean, covariance)

    def get_principal_components(self, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Retrieves the top k principal components.

        Args:
            k: Number of components to retrieve. If None, retrieves all.

        Returns:
            A tuple of (eigenvalues, eigenvectors) for the top k components.
        """
        assert self._eigenvalues is not None
        assert self._eigenvectors is not None
        if k is None:
            k = len(self._eigenvalues)
        return self._eigenvalues[:k], self._eigenvectors[:, :k]

    def generate_demand(self, num_samples: int, k_components: int | None = None) -> np.ndarray:
        """
        Generates demand scenarios using the principal components.
        This fundamentally relies on generating orthogonal principal component
        scores and projecting them back to the original demand space, capturing
        all cross-product correlations.

        Args:
            num_samples: Number of demand scenarios to generate.
            k_components: Number of principal components to use for approximation.

        Returns:
            An array of shape (num_samples, p) representing the generated demand.
        """
        p = len(self.mean)
        if k_components is None:
            k_components = p

        # The principal components Y have variance lambda_i
        # We generate standard normal scores and scale them by sqrt(lambda)
        Z = np.random.randn(num_samples, k_components)

        eigenvals, eigenvecs = self.get_principal_components(k_components)

        # Scale Z by the standard deviation of each principal component
        Y = Z * np.sqrt(np.maximum(eigenvals, 0))

        # Project back to the original demand space: X = mu + E * Y
        # Y is (num_samples, k), E is (p, k), so Y @ E.T gives (num_samples, p)
        demand_samples = self.mean + Y @ eigenvecs.T

        return np.asarray(demand_samples)
