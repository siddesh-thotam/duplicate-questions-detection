from src.similarity import compute_similarity
import numpy as np

def test_similarity_shape():
    emb1 = np.random.rand(5, 384)
    emb2 = np.random.rand(5, 384)
    
    sims = compute_similarity(emb1, emb2)
    
    assert len(sims) == 5