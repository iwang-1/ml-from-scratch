import numpy as np
import matplotlib.pyplot as plt

def pca(X, k):
    """
    Compute the top-k principal components of X.

    Parameters
    ----------
    X : ndarray, shape (N, D)
        Data matrix — N samples, each with D features.
    k : int
        Target dimensionality.  Will be capped at min(N, D).

    Returns
    -------
    P     : ndarray, shape (N, k)
        Projected (low-dimensional) data.  Column 0 has the highest
        variance, column 1 the second highest, and so on.
    Z     : ndarray, shape (D, k)
        Projection matrix such that P = (X - mean(X)) @ Z.
    evals : ndarray, shape (k,)
        Eigenvalues sorted in descending order.
    """
    N, D = X.shape
    k = min(k, N, D)

    # Step 1: Center the data (subtract the per-feature mean).
    X_centered = X - X.mean(axis=0)

    # Step 2: Compute the unbiased sample covariance matrix.
    #   - Normalize by (N - 1), not N.
    cov_matrix = (X_centered.T @ X_centered) / (N - 1)

    # Step 3: Eigendecompose the covariance matrix.
    evals, evecs = np.linalg.eig(cov_matrix)

    evals = np.real(evals)
    evecs = np.real(evecs)

    sorted_indices = np.argsort(evals)[::-1]
    evals = evals[sorted_indices][:k]
    Z = evecs[:, sorted_indices][:, :k]

    # Step 4: Project the centered data onto the top-k eigenvectors.

    return np.dot(X_centered, Z), Z, evals

