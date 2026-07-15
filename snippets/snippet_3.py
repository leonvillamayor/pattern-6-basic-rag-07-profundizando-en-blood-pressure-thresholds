results = collection.query(
    query_texts=["¿Cuál es el umbral diagnóstico de hipertensión?"],
    n_results=3,
    where={
        "$or": [
            {"valid_until": None},                          # vigente actualmente
            {"valid_until": {"$gt": "2024-01-01"}}         # o caducada pero reciente
        ]
    }
)