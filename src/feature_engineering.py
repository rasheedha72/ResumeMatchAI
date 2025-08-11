import os
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Directory to save embeddings
EMBED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "embeddings")
os.makedirs(EMBED_DIR, exist_ok=True)

def compute_tfidf(texts, max_features=5000):
    """
    Compute TF-IDF vectors for the given list of texts.
    
    Args:
        texts (list of str): List of cleaned text documents.
        max_features (int): Maximum number of features for TF-IDF.
    
    Returns:
        tfidf_vectorizer: The fitted TfidfVectorizer object.
        tfidf_matrix: Sparse matrix of TF-IDF features.
        meta: Dictionary with metadata, e.g., feature names.
    """
    tfidf_vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english"
    )
    tfidf_matrix = tfidf_vectorizer.fit_transform(texts)
    meta = {"feature_names": tfidf_vectorizer.get_feature_names_out()}
    return tfidf_vectorizer, tfidf_matrix, meta

def compute_bert_embeddings(texts, model_name="all-MiniLM-L6-v2", batch_size=32):
    """
    Compute BERT embeddings for a list of texts using SentenceTransformer.
    
    Args:
        texts (list of str): List of cleaned text documents.
        model_name (str): Pretrained model name for SentenceTransformer.
        batch_size (int): Batch size for encoding.
    
    Returns:
        numpy.ndarray: Array of shape (num_texts, embedding_dim)
    """
    model = SentenceTransformer(model_name)
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Computing BERT embeddings"):
        batch_texts = texts[i:i+batch_size]
        batch_embeddings = model.encode(batch_texts, show_progress_bar=False)
        embeddings.append(batch_embeddings)
    return np.vstack(embeddings)

def save_tfidf(tfidf_vectorizer, tfidf_matrix, save_name="tfidf"):
    """
    Save TF-IDF vectorizer and matrix to disk.
    
    Args:
        tfidf_vectorizer: Fitted TfidfVectorizer object.
        tfidf_matrix: Sparse matrix of TF-IDF features.
        save_name (str): Base filename prefix.
    """
    vectorizer_path = os.path.join(EMBED_DIR, f"{save_name}_vectorizer.joblib")
    matrix_path = os.path.join(EMBED_DIR, f"{save_name}_matrix.joblib")
    joblib.dump(tfidf_vectorizer, vectorizer_path)
    joblib.dump(tfidf_matrix, matrix_path)

def save_bert_embeddings(embeddings, save_name="bert_embeddings.npy"):
    """
    Save BERT embeddings numpy array to disk.
    
    Args:
        embeddings (np.ndarray): BERT embeddings array.
        save_name (str): Filename for numpy save.
    """
    save_path = os.path.join(EMBED_DIR, save_name)
    np.save(save_path, embeddings)
