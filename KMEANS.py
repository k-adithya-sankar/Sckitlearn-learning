import matplotlib.pyplot as plt 
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
x,y=make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)
wcss = []

for k in range(1,11):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(x)

    wcss.append(model.inertia_)
    
model=KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

plt.plot(range(1,11), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()
model.fit(x)
labels=model.predict(x)
score = silhouette_score(x, labels)
print(score)
centroids=model.cluster_centers_
print("Cluster Labels:")
print(labels)
print("\nCentroids:")
print(centroids)
plt.scatter(x[:,0], x[:,1], c=labels, cmap='viridis')
plt.scatter(
    centroids[:,0],
    centroids[:,1],
    color='red',
    marker='X',
    s=200
)

plt.title("K-Means Clustering")
plt.show()