from sentence_transformers import SentenceTransformer
from .config import MODEL_NAME

def load_model():
    return SentenceTransformer(MODEL_NAME)

def generate_embeddings(model, texts):
    return model.encode(texts, show_progress_bar=True)