results = collection.query(
    query_texts=["¿Cuál es el umbral diagnóstico de hipertensión?"],
    n_results=20,   # subimos num_neighbours_to_score
    where={"valid_until": None}
)