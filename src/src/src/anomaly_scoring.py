import numpy as np
from sklearn.neighbors import NearestNeighbors

class AnomalyScorer:
    def __init__(self, reference_embeddings, k=15):
        self.k = k
        self.reference_embeddings = reference_embeddings
        self.nn_model = NearestNeighbors(n_neighbors=k+1, metric='cosine').fit(reference_embeddings)
        self.mean_vector = np.mean(reference_embeddings, axis=0)
        cov_matrix = np.cov(reference_embeddings, rowvar=False)
        self.inv_cov = np.linalg.pinv(cov_matrix + 1e-4 * np.eye(cov_matrix.shape[0]))

    def compute_knn_score(self, target_embedding):
        distances, _ = self.nn_model.kneighbors(target_embedding.reshape(1, -1))
        return np.mean(distances[0][1:]) # Exclude self

    def compute_mahalanobis_score(self, target_embedding):
        diff = target_embedding - self.mean_vector
        return np.sqrt(diff.T @ self.inv_cov @ diff)

def z_score_normalize(scores):
    mean = np.mean(scores)
    std = np.std(scores) + 1e-8
    return (scores - mean) / std

def get_composite_score(r, d_knn, d_mahalanobis, w_r=0.45, w_k=0.30, w_m=0.25):
    r_bar = z_score_normalize(r)
    k_bar = z_score_normalize(d_knn)
    m_bar = z_score_normalize(d_mahalanobis)
    return w_r * r_bar + w_k * k_bar + w_m * m_bar
