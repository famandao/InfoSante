import json
import numpy as np
from sentence_transformers import SentenceTransformer
from SPARQLWrapper import SPARQLWrapper, JSON

# 1. Connexion à GraphDB
GRAPHDB_ENDPOINT = "http://localhost:7200/repositories/sante_senegal"
sparql = SPARQLWrapper(GRAPHDB_ENDPOINT)
sparql.setReturnFormat(JSON)

query = """
PREFIX sante: <http://www.sante-info-senegal.sn/ontologie#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?id ?nom ?categorie ?horaires ?tel ?lat ?lon ?commune ?departement ?region
       (GROUP_CONCAT(DISTINCT ?srvLabel; separator=", ") AS ?services)
       (GROUP_CONCAT(DISTINCT ?progLabel; separator=", ") AS ?programmes)
WHERE {
  ?s sante:idStructure ?id ;
     sante:nomStructure ?nom ;
     sante:categorieOfficielle ?categorie ;
     sante:horaires ?horaires ;
     sante:estSitueeDans ?com .
  ?com rdfs:label ?commune ;
       sante:faitPartieDeDepartement ?dep .
  ?dep rdfs:label ?departement ;
       sante:faitPartieDeRegion ?reg .
  ?reg rdfs:label ?region .

  OPTIONAL { ?s sante:telephone ?tel . }
  OPTIONAL { ?s sante:latitude ?lat ; sante:longitude ?lon . }
  OPTIONAL { ?s sante:offreService ?srv . ?srv rdfs:label ?srvLabel . }
  OPTIONAL { ?s sante:participeA ?prog . ?prog rdfs:label ?progLabel . }
}
GROUP BY ?id ?nom ?categorie ?horaires ?tel ?lat ?lon ?commune ?departement ?region
"""

print("Interrogation de GraphDB via SPARQL...")
sparql.setQuery(query)
results = sparql.query().convert()["results"]["bindings"]
print(f"{len(results)} structures récupérées depuis GraphDB.")

# 2. Construire les fiches textuelles
records = []
documents = []

for row in results:
    sid = row["id"]["value"]
    nom = row["nom"]["value"]
    cat = row["categorie"]["value"]
    horaires = row["horaires"]["value"]
    tel = row.get("tel", {}).get("value", "Non disponible")
    commune = row["commune"]["value"]
    departement = row["departement"]["value"]
    region = row["region"]["value"]
    services = row.get("services", {}).get("value", "") or "Soins de base"
    programmes = row.get("programmes", {}).get("value", "") or "Aucun programme spécifié"
    lat = row.get("lat", {}).get("value", "")
    lon = row.get("lon", {}).get("value", "")

    fiche = (
        f"Établissement : {nom} ({cat}). "
        f"Localisation : Commune de {commune}, Département de {departement}, Région de {region}. "
        f"Horaires : {horaires}. Téléphone : {tel}. "
        f"Services proposés : {services}. "
        f"Programmes de santé : {programmes}."
    )
    documents.append(fiche)
    records.append({
        "id": sid,
        "nom": nom,
        "categorie": cat,
        "region": region,
        "departement": departement,
        "commune": commune,
        "telephone": tel,
        "horaires": horaires,
        "latitude": lat,
        "longitude": lon,
        "fiche": fiche
    })

# 3. Calculer les embeddings multilingues et sauvegarder l'index local
print("Chargement du modèle d'embeddings multilingue...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
embeddings = model.encode(documents, normalize_embeddings=True, show_progress_bar=True)

np.save("sante_embeddings.npy", embeddings)
with open("sante_records.json", "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

print("Indexation terminée avec succès : 'sante_embeddings.npy' et 'sante_records.json' créés !")