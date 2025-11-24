import numpy as np
from generate_data import generate_synthetic_data
from scratch_kmeans import ScratchKMeans

def main():
    X = generate_synthetic_data(600, random_state=0)
    # Fit scratch implementation
    skm = ScratchKMeans(n_clusters=3, random_state=0)
    skm.fit(X)
    print("Scratch KMeans WCSS (inertia):", skm.inertia_)

    # Compare with scikit-learn
    try:
        from sklearn.cluster import KMeans as SKKMeans
        from sklearn.metrics import silhouette_score
        sk = SKKMeans(n_clusters=3, random_state=0, n_init=10)
        sk.fit(X)
        print("scikit-learn KMeans inertia:", sk.inertia_)
        # Silhouette score for both (labels from scratch)
        sil_scratch = silhouette_score(X, skm.labels_)
        sil_sklearn = silhouette_score(X, sk.labels_)
        print("Silhouette score (scratch):", sil_scratch)
        print("Silhouette score (sklearn):", sil_sklearn)
    except Exception as e:
        print("sklearn or metrics not available in this environment. Exception:", e)
        print("If you run this locally, please install scikit-learn to get full comparison.")

if __name__ == '__main__':
    main()
