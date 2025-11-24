import numpy as np

def generate_synthetic_data(n_samples=600, random_state=42):
    """
    Create a simple 2D synthetic dataset with three clusters.
    Returns a NumPy array of shape (n_samples, 2).
    """
    rng = np.random.RandomState(random_state)
    n = n_samples // 3
    c1 = rng.randn(n, 2) * 0.6 + np.array([0, 0])
    c2 = rng.randn(n, 2) * 0.5 + np.array([4, 4])
    c3 = rng.randn(n - 0 + (n_samples - 2*n), 2) * 0.7 + np.array([0, 5])
    X = np.vstack([c1, c2, c3])
    return X

if __name__ == '__main__':
    X = generate_synthetic_data(600)
    print('Data shape:', X.shape)
