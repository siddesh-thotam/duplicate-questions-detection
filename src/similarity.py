import numpy as np

def create_features(emb1, emb2):

    # Cosine similarity
    cosine = np.sum(emb1 * emb2, axis=1) / (
        np.linalg.norm(emb1, axis=1) * np.linalg.norm(emb2, axis=1)
    )

    # Absolute difference
    abs_diff = np.abs(emb1 - emb2)

    # Element-wise multiplication
    multiply = emb1 * emb2

    return np.hstack([
        cosine.reshape(-1, 1),
        abs_diff,
        multiply
    ])