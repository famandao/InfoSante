import json
import os
import re
import threading
import uuid
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

_BASE_DIR = Path(__file__).resolve().parent
RECORDS_PATH = _BASE_DIR / "sante_records.json"
EMBEDDINGS_PATH = _BASE_DIR / "sante_embeddings.npy"
_INDEX_LOCK = threading.RLock()

_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
_embeddings = np.load(EMBEDDINGS_PATH)
with open(RECORDS_PATH, "r", encoding="utf-8") as f:
    _records = json.load(f)

LEXIQUE_WOLOF = {
    "ñakk": "vaccination PEV immunisation",
    "wësin": "maternité accouchement grossesse",
    "xale": "pédiatrie enfant",
    "doom": "pédiatrie enfant",
    "lopitaan": "hôpital",
    "sëriñ": "médecin consultation",
    "sibbiru": "paludisme PNLP PECADOM",
    "tëx": "tuberculose PNT",
    "mag": "personnes âgées Plan Sésame",
    "gaaw": "urgences 24h/24",
    "feebar": "consultation soins médecine générale",
    "faju": "consultation soins",
    "fadio": "consultation soins",
    "bëgg": "besoin cherche",
    "fan": "où localisation",
}

STOPWORDS_FR = {
    "dans", "pour", "avec", "sans", "chez", "vers", "plus", "tout", "tous",
    "cette", "quel", "quelle", "quels", "quelles", "faire", "avoir", "etre",
    "centre", "centres", "poste", "postes", "sante", "santé", "hopital",
    "hôpital", "departement", "département", "region", "région", "commune",
    "senegal", "sénégal", "besoin", "cherche", "trouver", "ou", "où",
    "proche", "proches", "moi", "structures", "structure",
}

SYNONYMES_SERVICES = {
    "echographie": ["images", "imagerie", "radiologie", "echographie"],
    "échographie": ["images", "imagerie", "radiologie", "echographie"],
    "radio": ["images", "imagerie", "radiologie"],
    "scanner": ["images", "imagerie", "radiologie"],
    "accouchement": ["maternite", "maternité", "obstetrique"],
    "enceinte": ["maternite", "maternité", "cpn"],
    "grossesse": ["maternite", "maternité", "cpn"],
    "operation": ["chirurgie", "bloc"],
    "opération": ["chirurgie", "bloc"],
    "analyse": ["laboratoire", "biologie"],
    "sang": ["laboratoire", "transfusion"],
    "urgence": ["urgences", "24h/24"],
    "urgences": ["urgences", "24h/24"],
}


def _sauvegarder_index():
    tmp_records = RECORDS_PATH.with_suffix(".json.tmp")
    tmp_embeddings = EMBEDDINGS_PATH.with_suffix(".tmp.npy")
    with open(tmp_records, "w", encoding="utf-8") as f:
        json.dump(_records, f, ensure_ascii=False, indent=2)
    np.save(tmp_embeddings, _embeddings)
    os.replace(tmp_records, RECORDS_PATH)
    os.replace(tmp_embeddings, EMBEDDINGS_PATH)


def _decouper_texte(texte: str, taille: int = 600, chevauchement: int = 80) -> list[str]:
    propre = " ".join(str(texte).split()).strip()
    if not propre:
        return []
    if len(propre) <= taille:
        return [propre]

    morceaux = []
    pas = max(1, taille - chevauchement)
    debut = 0
    while debut < len(propre):
        morceau = propre[debut : debut + taille].strip()
        if morceau:
            morceaux.append(morceau)
        debut += pas
    return morceaux


def enrichir_requete_wolof(question: str) -> str:
    q_lower = question.lower()
    ajouts = [fr for wo, fr in LEXIQUE_WOLOF.items() if wo in q_lower]
    return f"{question} ({', '.join(ajouts)})" if ajouts else question


def rechercher_chromadb(
    question: str,
    n_results: int = 5,
    type_cible: str | None = None,
    score_min: float = 0.35,
):
    q_enrichie = enrichir_requete_wolof(question)
    q_vec = _model.encode([q_enrichie], normalize_embeddings=True)[0]
    with _INDEX_LOCK:
        records_snapshot = list(_records)
        scores = np.dot(_embeddings, q_vec).copy()

    mots_bruts = set(re.findall(r"[a-zàâäéèêëîïôöùûüç]{4,}", q_enrichie.lower()))
    mots = {m for m in mots_bruts if m not in STOPWORDS_FR}

    mots_services = set(mots)
    for m in mots:
        if m in SYNONYMES_SERVICES:
            mots_services.update(SYNONYMES_SERVICES[m])

    a_un_lieu_explicite = False

    for idx, rec in enumerate(records_snapshot):
        entite = rec.get("type_entite", "structure")
        if type_cible and entite != type_cible:
            scores[idx] = -1.0
            continue

        commune = str(rec.get("commune", "")).lower()
        departement = str(rec.get("departement", "")).lower()
        region = str(rec.get("region", "")).lower()
        nom = str(rec.get("nom", "")).lower()
        categorie = str(rec.get("categorie", "")).lower()
        fiche = str(rec.get("fiche", "")).lower()

        match_geo = False
        for mot in mots:
            pattern_mot = rf"(^|[^a-zà-ÿ]){re.escape(mot)}($|[^a-zà-ÿ])"
            if re.search(pattern_mot, commune) or re.search(pattern_mot, departement):
                scores[idx] += 0.30
                match_geo = True
                a_un_lieu_explicite = True
            elif re.search(pattern_mot, region):
                scores[idx] += 0.18
                match_geo = True
                a_un_lieu_explicite = True
            elif re.search(pattern_mot, nom):
                scores[idx] += 0.15

        for srv in mots_services:
            if srv in fiche or srv in categorie:
                scores[idx] += 0.22
                if match_geo and ("hôpital" in categorie or "hopital" in categorie or "eps" in categorie):
                    scores[idx] += 0.15

    if a_un_lieu_explicite:
        for idx, rec in enumerate(records_snapshot):
            if rec.get("type_entite", "structure") != "structure":
                continue
            loc_text = " ".join([
                str(rec.get("commune", "")),
                str(rec.get("departement", "")),
                str(rec.get("region", "")),
                str(rec.get("nom", "")),
            ]).lower()
            if not any(
                re.search(rf"(^|[^a-zà-ÿ]){re.escape(mot)}($|[^a-zà-ÿ])", loc_text)
                for mot in mots
            ):
                scores[idx] -= 0.45

    sorted_indices = np.argsort(scores)[::-1]
    docs, metas, dists = [], [], []
    cles_vues = set()

    for i in sorted_indices:
        if scores[i] < score_min:
            break

        rec = records_snapshot[i]
        nom_norm = re.sub(r"\s+", " ", str(rec.get("nom", "")).strip().lower())
        if nom_norm in cles_vues:
            continue
        cles_vues.add(nom_norm)

        docs.append(rec.get("fiche", ""))
        metas.append({
            "id": rec.get("id", ""),
            "doc_parent_id": rec.get("doc_parent_id", ""),
            "type_entite": rec.get("type_entite", "structure"),
            "nom": rec.get("nom", ""),
            "categorie": rec.get("categorie", ""),
            "source": rec.get("source", ""),
            "langue": rec.get("langue", "fr"),
            "region": rec.get("region", ""),
            "departement": rec.get("departement", ""),
            "commune": rec.get("commune", ""),
            "telephone": rec.get("telephone", ""),
            "horaires": rec.get("horaires", ""),
            "latitude": rec.get("latitude"),
            "longitude": rec.get("longitude"),
        })
        dists.append(round(float(1.0 - scores[i]), 4))

        if len(docs) == n_results:
            break

    return {
        "documents": [docs],
        "metadatas": [metas],
        "distances": [dists],
    }


def lister_documents_rag() -> list[dict]:
    with _INDEX_LOCK:
        records_snapshot = list(_records)
    docs = []
    for idx, rec in enumerate(records_snapshot):
        if rec.get("type_entite") == "document_rag" or str(rec.get("id", "")).startswith("Doc_"):
            titre_doc = rec.get("titre_document") or rec.get("nom", "Document sans titre")
            parent_id = rec.get("doc_parent_id") or titre_doc
            docs.append({
                "id": rec.get("id", f"doc_{idx}"),
                "doc_parent_id": parent_id,
                "titre_document": titre_doc,
                "titre": rec.get("nom", "Document sans titre"),
                "categorie": rec.get("categorie", "Guide sanitaire"),
                "source": rec.get("source", "MSAS Sénégal"),
                "langue": rec.get("langue", "fr"),
                "contenu": rec.get("fiche", ""),
                "chunks": int(rec.get("chunks", 1) or 1),
            })
    return docs


def compter_documents_uniques_rag() -> int:
    docs = lister_documents_rag()
    cles = {
        str(d.get("doc_parent_id") or d.get("titre_document") or d.get("id"))
        for d in docs
    }
    return len(cles)


def ajouter_document_rag(
    titre: str,
    contenu: str,
    categorie: str = "Guide sanitaire",
    source: str = "Ministère de la Santé (MSAS)",
    langue: str = "fr",
) -> dict:
    global _embeddings

    titre_original = titre.strip()
    contenu = contenu.strip()

    if not titre_original or not contenu:
        raise ValueError("Le titre et le contenu sont obligatoires.")

    segments = _decouper_texte(contenu, taille=600, chevauchement=80)
    if not segments:
        raise ValueError("Le contenu ne contient aucun texte exploitable.")

    groupe_id = uuid.uuid4().hex[:8]
    doc_parent_id = f"Parent_{groupe_id}"
    nouveaux_records = []
    textes_a_encoder = []
    premier_id = None

    for idx, seg in enumerate(segments):
        doc_id = f"Doc_{groupe_id}_{idx + 1}" if len(segments) > 1 else f"Doc_{groupe_id}"
        if premier_id is None:
            premier_id = doc_id

        titre_segment = (
            f"{titre_original} ({idx + 1}/{len(segments)})"
            if len(segments) > 1
            else titre_original
        )
        textes_a_encoder.append(f"{titre_segment}. {categorie}. {source}. {seg}")

        nouveaux_records.append({
            "id": doc_id,
            "doc_parent_id": doc_parent_id,
            "titre_document": titre_original,
            "type_entite": "document_rag",
            "nom": titre_segment,
            "categorie": categorie,
            "source": source,
            "langue": langue,
            "region": "",
            "departement": "",
            "commune": "",
            "telephone": "",
            "horaires": "",
            "fiche": seg,
            "contenu": seg,
            "chunks": 1,
        })

    vecs = _model.encode(textes_a_encoder, normalize_embeddings=True)
    with _INDEX_LOCK:
        vecs = vecs.astype(_embeddings.dtype)
        _records.extend(nouveaux_records)
        if _embeddings.size == 0:
            _embeddings = vecs
        else:
            if _embeddings.ndim == 1:
                _embeddings = _embeddings.reshape(1, -1)
            _embeddings = np.vstack([_embeddings, vecs])

        _sauvegarder_index()

    return {
        "id": premier_id,
        "doc_parent_id": doc_parent_id,
        "chunks": len(nouveaux_records),
    }


def supprimer_document_rag(doc_id: str) -> bool:
    global _records, _embeddings

    with _INDEX_LOCK:
        cible = next(
            (
                rec for rec in _records
                if str(rec.get("id")) == str(doc_id)
                and (
                    rec.get("type_entite") == "document_rag"
                    or str(rec.get("id", "")).startswith("Doc_")
                )
            ),
            None,
        )

        if cible is None:
            return False

        parent_id = cible.get("doc_parent_id")
        if parent_id:
            indices_a_garder = [
                i for i, rec in enumerate(_records)
                if rec.get("doc_parent_id") != parent_id
            ]
            _records = [_records[i] for i in indices_a_garder]
            if _embeddings.size > 0 and _embeddings.ndim == 2:
                _embeddings = _embeddings[indices_a_garder]
        else:
            index_to_remove = next(
                i for i, rec in enumerate(_records) if str(rec.get("id")) == str(doc_id)
            )
            _records.pop(index_to_remove)
            if _embeddings.size > 0 and _embeddings.ndim == 2:
                _embeddings = np.delete(_embeddings, index_to_remove, axis=0)

        _sauvegarder_index()
        return True


def vider_documents_rag() -> int:
    global _records, _embeddings

    indices_a_garder = [
        i for i, rec in enumerate(_records)
        if not (
            rec.get("type_entite") == "document_rag"
            or str(rec.get("id", "")).startswith("Doc_")
        )
    ]

    nb_supprimes = len(_records) - len(indices_a_garder)
    if nb_supprimes == 0:
        return 0

    _records = [_records[i] for i in indices_a_garder]
    if _embeddings.size > 0 and _embeddings.ndim == 2:
        _embeddings = _embeddings[indices_a_garder]

    _sauvegarder_index()
    return nb_supprimes