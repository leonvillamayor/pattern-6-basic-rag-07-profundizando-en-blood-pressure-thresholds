import chromadb

client = chromadb.PersistentClient(path="./hipertension_db")
collection = client.get_or_create_collection(name="guias_hipertension")

# Versión 1: guideline pre-2017 (JNC 8)
collection.add(
    ids=["jh-1", "jh-2"],
    documents=[
        "Hipertensión se define como PA ≥ 140/90 mm Hg...",
        "En mayores de 65 años se acepta umbral de 150/80 mm Hg..."
    ],
    metadatas=[
        {"year": 2014, "authority": "JNC8", "valid_from": "2014-01-01", "valid_until": "2017-11-13"},
        {"year": 2014, "authority": "JNC8", "valid_from": "2014-01-01", "valid_until": "2017-11-13"}
    ]
)

# Versión 2: ACC/AHA 2017
collection.add(
    ids=["aha-1", "aha-2"],
    documents=[
        "Hipertensión se redefine como PA ≥ 130/80 mm Hg...",
        "Esta reclasificación afecta a millones de adultos norteamericanos..."
    ],
    metadatas=[
        {"year": 2017, "authority": "ACC_AHA", "valid_from": "2017-11-14", "valid_until": None},
        {"year": 2017, "authority": "ACC_AHA", "valid_from": "2017-11-14", "valid_until": None}
    ]
)

# Versión 3: AAFP 2022
collection.add(
    ids=["aafp-1"],
    documents=[
        "El umbral de 140/90 mm Hg reduce la mortalidad cardiovascular..."
    ],
    metadatas=[
        {"year": 2022, "authority": "AAFP", "valid_from": "2022-01-01", "valid_until": None}
    ]
)