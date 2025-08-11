import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def rank_resumes(jd_embedding: np.ndarray, resume_embeddings: np.ndarray, resume_metadata: pd.DataFrame, top_n: int = None):
    """
    Rank resumes by similarity to a given job description embedding.
    
    Args:
        jd_embedding (np.ndarray): Embedding vector for the JD (shape: embedding_dim,).
        resume_embeddings (np.ndarray): Embeddings for all resumes (shape: num_resumes x embedding_dim).
        resume_metadata (pd.DataFrame): DataFrame with metadata (e.g., filenames) for resumes.
        top_n (int, optional): Number of top candidates to return. Returns all if None.
        
    Returns:
        pd.DataFrame: Sorted DataFrame with 'file_name' and 'match_score' (0-100%).
    """
    # Compute cosine similarity scores between JD and each resume
    scores = cosine_similarity(jd_embedding.reshape(1, -1), resume_embeddings).flatten()
    
    # Convert similarity to percentage scores
    match_scores = scores * 100
    
    # Create a result DataFrame combining metadata and scores
    results = resume_metadata.copy()
    results['match_score'] = match_scores
    
    # Sort descending by match score
    results = results.sort_values(by='match_score', ascending=False).reset_index(drop=True)
    
    # Return top N if specified
    if top_n is not None:
        results = results.head(top_n)
    
    return results
