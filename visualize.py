import matplotlib.pyplot as plt
from generate_data import generate_synthetic_data
from scratch_kmeans import ScratchKMeans

def plot_clusters(X, labels, centers, out='clusters.png'):
    plt.figure(figsize=(6,6))
    plt.scatter(X[:,0], X[:,1], c=labels, s=20)
    plt.scatter(centers[:,0], centers[:,1], s=200, marker='X', edgecolor='k')
    plt.title('Clusters (scratch k-means)')
    plt.tight_layout()
    plt.savefig(out)
    print('Saved cluster plot to', out)

if __name__ == '__main__':
    X = generate_synthetic_data(300)
    skm = ScratchKMeans(n_clusters=3, random_state=0)
    skm.fit(X)
    plot_clusters(X, skm.labels_, skm.cluster_centers_)
