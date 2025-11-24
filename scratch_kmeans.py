import numpy as np

class ScratchKMeans:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None  # WCSS

    def _init_centroids(self, X):
        rng = np.random.RandomState(self.random_state)
        indices = rng.choice(X.shape[0], self.n_clusters, replace=False)
        return X[indices].astype(float)

    def _assign_labels(self, X, centroids):
        # compute squared distances and choose nearest centroid
        dists = np.sum((X[:, np.newaxis, :] - centroids[np.newaxis, :, :])**2, axis=2)
        return np.argmin(dists, axis=1)

    def _compute_centroids(self, X, labels):
        centroids = np.zeros((self.n_clusters, X.shape[1]))
        for k in range(self.n_clusters):
            members = X[labels == k]
            if len(members) == 0:
                # reinitialize empty cluster to a random point
                centroids[k] = X[np.random.randint(0, X.shape[0])]
            else:
                centroids[k] = members.mean(axis=0)
        return centroids

    def _compute_inertia(self, X, labels, centroids):
        # sum of squared distances to assigned centroids
        s = 0.0
        for k in range(self.n_clusters):
            members = X[labels == k]
            if members.size == 0:
                continue
            s += np.sum((members - centroids[k])**2)
        return s

    def fit(self, X):
        X = np.array(X, dtype=float)
        centroids = self._init_centroids(X)
        for i in range(self.max_iter):
            labels = self._assign_labels(X, centroids)
            new_centroids = self._compute_centroids(X, labels)
            shift = np.sqrt(np.sum((centroids - new_centroids)**2, axis=1)).max()
            centroids = new_centroids
            if shift <= self.tol:
                break
        self.cluster_centers_ = centroids
        self.labels_ = self._assign_labels(X, centroids)
        self.inertia_ = self._compute_inertia(X, self.labels_, centroids)
        return self

    def predict(self, X):
        return self._assign_labels(np.array(X, dtype=float), self.cluster_centers_)
