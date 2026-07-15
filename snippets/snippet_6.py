# Pseudocódigo: boosting por recencia aplicado tras el ANN
def score_with_recency(chunk, base_similarity, now):
    weight = chunk.metadata.get("recency_weight", 1.0)
    return base_similarity * weight