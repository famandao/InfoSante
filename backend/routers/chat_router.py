from datetime import datetime, timezone
import difflib
import math
import os
import re
import time

from fastapi import APIRouter

from config import ONTOLOGY

from nlp_utils import (
    normalize,
    clean_text,
    detect_language,
    is_greeting,
    greeting_response,
    is_emergency,
    is_diagnosis_request,
    emergency_response,
    diagnosis_guardrail_response,
    detect_service,
    detect_programme,
    detect_location,
    detect_structure_type,
    matches_structure_type,
)

from graph_rag import (
    execute_sparql,
    search_graphdb,
    sparql_to_structures,
    enrich_structures_details,
    get_chroma_context,
    build_rag_context,
    generate_ollama_response,
    list_graphdb_services,
    service_matches_text,
)


router = APIRouter(tags=["Chat & Stats"])

MAX_RADIUS_KM = float(os.getenv("MAX_RADIUS_KM") or "30.0")
REAL_GPS_MAX_ACCURACY_M = float(os.getenv("REAL_GPS_MAX_ACCURACY_M") or "300.0")
NATIONAL_TYPES = {"HopitalEPS2", "HopitalEPS3", "HopitalMilitaire"}

# Aucun plafond fixe de 6 par défaut (configurable via variable d'environnement).
_raw_max_returned = (os.getenv("MAX_RETURNED_STRUCTURES") or "").strip()
MAX_RETURNED_STRUCTURES = (
    int(_raw_max_returned)
    if _raw_max_returned.isdigit() and int(_raw_max_returned) > 0
    else None
)

# Limite de sécurité pour la requête "toutes les structures du Sénégal" sans filtre.
UNFILTERED_NATIONAL_FETCH_LIMIT = 50

# Drapeau opt-in (false par défaut sur CPU sans GPU pour préserver la latence).
USE_LLM_FOR_STRUCTURED = (
    (os.getenv("USE_LLM_FOR_STRUCTURED") or "false").strip().lower()
    in ("1", "true", "yes", "oui")
)

_GRAPHDB_LOCATIONS_CACHE = None
_GRAPHDB_SERVICES_CACHE = None  # tuple (timestamp_monotonic, list_of_dicts)
_SERVICES_CACHE_TTL_SEC = 120.0


def invalidate_services_cache():
    global _GRAPHDB_SERVICES_CACHE
    _GRAPHDB_SERVICES_CACHE = None


# ============================================================
# MOTS À NE PAS INTERPRÉTER COMME DES LOCALITÉS / SERVICES
# ============================================================

_LOCATION_STOPWORDS = {
    "a", "actif", "active", "activee", "actuellement", "au", "aux",
    "avec", "besoin", "ca", "centre", "centres", "cherche", "chercher",
    "chez", "cite", "clinique", "coin", "combien", "comment", "commune",
    "communes", "cote", "d", "dans", "de", "departement", "des",
    "docteur", "du", "en", "est", "et", "gare", "hopital", "hopitaux",
    "ici", "il", "je", "l", "la", "le", "les", "localisation",
    "localite", "localiter", "ma", "maison", "mais", "maternite",
    "medecin", "mes", "moi", "mon", "nord", "ou", "ouest", "par",
    "pediatrie", "pharmacie", "plus", "port", "position", "poste",
    "postes", "pour", "pourquoi", "pres", "proche", "proches",
    "proximite", "quand", "quartier", "que", "quel", "quelle",
    "quelles", "quels", "qui", "recherche", "region", "regions",
    "sans", "sante", "savoir", "secteur", "senegal", "service", "services",
    "sont", "structure", "structures", "structre", "sud", "sui",
    "suis", "sur", "tous", "toutes", "trouver", "tu", "un", "une",
    "urgence", "urgences", "vers", "veux", "ville", "voir", "voudrais",
    "zone",
}

_DEDUP_STOPWORDS = {"de", "du", "des", "d", "la", "le", "les", "l"}

_GENERIC_SERVICE_LABELS = {
    "orientation", "soins", "consultation", "consultations",
    "sante", "medical", "medicale", "service", "services",
}

_INTERNAL_CONNECTORS = {"de", "d", "du", "des", "la", "le", "l", "en"}

_EXPLICIT_SERVICE_STOPWORDS = {
    "public", "publique", "publiques", "publics", "sante", "medical", "medicale",
    "medicaux", "disponible", "disponibles", "existant", "existants", "existe",
    "existent", "suivant", "suivants", "propose", "proposent", "proposes",
    "proposee", "proposees", "offre", "offrent", "poste", "postes", "centre",
    "centres", "case", "cases", "hopital", "hopitaux", "chn", "chnu", "chu",
    "chr", "structure", "structures", "etablissement", "etablissements", "garde",
    "nuit", "jour", "proximite", "adapte", "adaptee", "precis", "precise",
    "specialise", "specialisee", "specialises", "ouvert", "ouverte", "ouverts",
    "est", "sont", "ont", "font", "dans", "pour", "avec", "que", "qui", "quoi",
    "quel", "quelle", "quels", "quelles", "une", "ici", "pres", "proche",
    "proches", "autour", "chez", "sur", "par", "vers", "senegal", "dakar",
    "region", "departement", "commune", "quartier", "zone", "trouver", "voir",
    "liste", "tous", "toutes", "autre", "autres",
}

_FUZZY_SKIP_WORDS = _EXPLICIT_SERVICE_STOPWORDS | _LOCATION_STOPWORDS | {
    "bonjour", "bonsoir", "salut", "salam", "salamalekum",
    "medecin", "medecins", "docteur", "patient", "distance", "adresse",
    "horaires", "telephone", "contact", "numero", "fermee", "fermees",
    "ouvertes", "alentours", "position", "localisation", "detail", "details",
    "information", "informations", "urgence", "urgences", "enfant", "enfants",
    "malade", "douleur", "fievre", "recette", "football", "demain", "aujourd",
    "donne", "donnez", "listant", "classe", "classes", "plusieurs",
    "aidez", "coder", "coding", "script", "python", "algorithme", "logiciel",
    "application", "informatique", "probleme", "question", "reponse",
    "travail", "memoire", "projet", "rapport",
}

_SERVICE_SYNONYMS = (
    ("imagerie", r"\b(?:echograph\w*|imager\w*|radiolog\w*|scanner|irm|radio)\b"),
    ("maternite", r"\b(?:accouchement|grossesse|enceinte|cpn|prenatal\w*|wesin)\b"),
    ("chirurgie", r"\b(?:operation|bloc\s+operatoire|chirurg\w*)\b"),
    ("laboratoire", r"\b(?:analyse\w*|prise\s+de\s+sang|laboratoire\w*|labo)\b"),
    ("dentaire", r"\b(?:dent(?:aire|iste|s)?|odontolog\w*|stomatolog\w*)\b"),
    ("psychiatrie", r"\b(?:psychiatr\w*|sante\s+mentale)\b"),
    ("cardiologie", r"\b(?:cardiolog\w*|hypertension)\b"),
    ("ophtalmologie", r"\b(?:ophtalm\w*|yeux)\b"),
    ("pediatrie", r"\bpediatr\w*\b"),
    ("vaccination", r"\b(?:vaccin\w*|nakk\w*)\b"),
    ("banque de sang", r"\b(?:banque\s+de\s+sang|transfusion)\b"),
    ("dialyse", r"\b(?:dialys\w*|nephrolog\w*)\b"),
    ("gynecologie", r"\bgynecolog\w*\b"),
    ("dermatologie", r"\bdermatolog\w*\b"),
    ("neurologie", r"\bneurolog\w*\b"),
    ("kinesitherapie", r"\b(?:kinesitherap\w*|reeducation)\b"),
    ("orl", r"\borl\b"),
)

_CLOSING_EXACT = {
    "merci", "merci beaucoup", "ok merci", "super merci", "parfait merci",
    "jerejef", "jerejef waay", "d accord", "daccord", "ok", "okay",
    "super", "parfait", "genial", "compris", "c est compris", "bien note",
    "au revoir", "a bientot", "bye", "ba beneen",
}

_HELP_PATTERNS = (
    r"^(?:aide|aidez|aide\s+moi|aidez\s+moi|help|ndimbali)$",
    r"\b(?:comment\s+(?:ca|tu|vous)\s+(?:marche\w*|fonctionne\w*)|comment\s+utiliser|"
    r"que\s+peux\s+tu\s+faire|tu\s+fais\s+quoi|a\s+quoi\s+sers\s+tu|"
    r"qui\s+es\s+tu|c\s+est\s+quoi\s+(?:infosante|sunusante))\b",
)

_PERSONAL_LOC_PATTERN = (
    r"\b(?:je\s+suis|j\s*habite|je\s+me\s+trouve|je\s+reste|"
    r"ma\s+localite|ma\s+localiter|ma\s+commune|mon\s+quartier|"
    r"ci\s+[a-z0-9\-]+\s+laa\s+nekk)"
)

_APOSTROPHES = str.maketrans({
    "\u2019": "'",
    "\u2018": "'",
    "\u02bc": "'",
    "`": "'",
    "\u2032": "'",
})

_TYPE_LABELS = {
    "CaseSante": ("une case de santé", "cases de santé"),
    "PosteSante": ("un poste de santé", "postes de santé"),
    "CentreSante": ("un centre de santé", "centres de santé"),
    "HopitalEPS1": ("un hôpital départemental (EPS1)", "hôpitaux départementaux (EPS1)"),
    "HopitalEPS2": ("un hôpital régional (CHR / EPS2)", "hôpitaux régionaux (CHR / EPS2)"),
    "HopitalEPS3": ("un hôpital national (CHN / CHU / EPS3)", "hôpitaux nationaux (CHN / CHU / EPS3)"),
    "HopitalMilitaire": ("un hôpital militaire", "hôpitaux militaires"),
    "Hopital": ("un hôpital public", "hôpitaux publics"),
}

_DISPLAY_LABELS = {
    "maternite": "Maternité",
    "pediatrie": "Pédiatrie",
    "medecine generale": "Médecine générale",
    "medecine interne": "Médecine interne",
    "consultations generales": "Consultations générales",
    "suivi maternite": "Suivi maternité",
    "suivi maternelle": "Suivi maternité",
    "suivi nutrition": "Suivi nutrition",
    "soins primaires": "Soins primaires",
    "soins infirmiers": "Soins infirmiers",
    "echographie": "Échographie",
    "radiologie": "Radiologie",
    "imagerie": "Imagerie médicale",
    "ophtalmologie": "Ophtalmologie",
    "cardiologie": "Cardiologie",
    "neurologie": "Neurologie",
    "chirurgie": "Chirurgie",
    "laboratoire": "Laboratoire",
    "urgences": "Urgences",
    "urgences psychiatriques": "Urgences psychiatriques",
    "psychiatrie": "Psychiatrie",
    "sante mentale": "Santé mentale",
    "banque de sang": "Banque de sang",
    "odontologie": "Odontologie",
    "dentaire": "Soins dentaires",
    "dialyse": "Dialyse",
    "dermatologie": "Dermatologie",
    "gynecologie": "Gynécologie",
    "orl": "ORL",
    "kinesitherapie": "Kinésithérapie",
    "vaccination": "Vaccination",
    "orientation": "Orientation",
    "plan sesame": "Plan Sésame",
    "plan sesames": "Plan Sésame",
    "pnlp paludisme": "PNLP (Paludisme)",
    "pnt tuberculose": "PNT (Tuberculose)",
    "pecadom": "PECADOM",
    "pev": "PEV",
    "cmu": "CMU",
}

_KEEP_CASE_TOKENS = {
    "PEV", "PNLP", "PNT", "CMU", "PECADOM", "ORL", "VIH", "IST",
    "CPN", "EPS", "SAMU", "IRM",
}

_FR_SERVICE_ARTICLES = {
    "maternite": "la maternité",
    "pediatrie": "la pédiatrie",
    "vaccination": "la vaccination",
    "chirurgie": "la chirurgie",
    "cardiologie": "la cardiologie",
    "neurologie": "la neurologie",
    "ophtalmologie": "l'ophtalmologie",
    "imagerie": "l'imagerie médicale",
    "imagerie medicale": "l'imagerie médicale",
    "echographie": "l'échographie",
    "radiologie": "la radiologie",
    "medecine generale": "la médecine générale",
    "medecine interne": "la médecine interne",
    "orientation": "l'orientation",
    "laboratoire": "le laboratoire",
    "urgences": "les urgences",
    "urgences psychiatriques": "les urgences psychiatriques",
    "psychiatrie": "la psychiatrie",
    "sante mentale": "la santé mentale",
    "banque de sang": "la banque de sang",
    "odontologie": "l'odontologie",
    "dentaire": "les soins dentaires",
    "dialyse": "la dialyse",
    "dermatologie": "la dermatologie",
    "gynecologie": "la gynécologie",
    "orl": "l'ORL",
    "kinesitherapie": "la kinésithérapie",
    "consultations generales": "les consultations générales",
    "soins primaires": "les soins primaires",
    "soins infirmiers": "les soins infirmiers",
    "suivi maternite": "le suivi maternité",
    "suivi maternelle": "le suivi maternité",
    "suivi nutrition": "le suivi nutrition",
}

_SPECIALIZED_SERVICES = {
    "imagerie", "echographie", "radiologie", "chirurgie", "laboratoire",
    "psychiatrie", "cardiologie", "ophtalmologie", "neurologie", "dialyse",
    "banque de sang",
}


# ============================================================
# OUTILS GÉNÉRAUX, HORS PÉRIMÈTRE, POLITESSE & AIDE
# ============================================================

def _normalize_apostrophes(text):
    return (text or "").translate(_APOSTROPHES)


def _compact_norm(text):
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        normalize(_normalize_apostrophes(text)),
    ).strip()


def _is_out_of_scope_non_medical(text):
    q = _compact_norm(text)
    if not q:
        return False

    # Protège toujours les vrais symptômes / urgences (ex. "bug dans ma respiration").
    clinical_guard = (
        r"\b(?:respir\w*|noyyi\w*|etouff\w*|suffoq\w*|inconscient\w*|effondr\w*|"
        r"convuls\w*|saigne\w*|hemorrag\w*|avc|poitrine|detergent|javel|poison|"
        r"toxique|acide|urgence\w*|j\s*ai\s+mal|douleur\w*|fievre)\b"
    )
    if re.search(clinical_guard, q):
        return False

    # NB : ne pas mettre "programm\w*" seul (il bloquerait "programme CMU").
    out_of_scope_patterns = (
        r"\b(?:code|coder|codage|coding|script|algorithme|debug\w*|bug|"
        r"programm(?:er|ation|eur|euse)|"
        r"programme\s+(?:informatique|python|java|web|sql|javascript)|"
        r"python|javascript|typescript|java|react|html|css|sql|php|"
        r"fastapi|uvicorn|github|excel|powerpoint|cv|lettre\s+de\s+motivation)\b",
        r"\b(?:aidez?|aide|ecris|creer|corrige|fais)\b.*\b(?:appli\w*|site\s+web|logiciel|chatbot|api)\b",
        r"\b(?:recette|cuisine\w*|ingredients?|thieboudienne|tieboudienne|thiebou|ceebu\s+jen|mafe|yassa|bissap)\b",
        r"\b(?:meteo|quel\s+temps\s+fait|pluie\s+demain)\b",
        r"\b(?:football|match\s+de\s+foot|ligue\s+des\s+champions|coupe\s+du\s+monde|basketball)\b",
        r"\b(?:blague|poeme|chanson|film|serie|horoscope|politique|election|president|"
        r"crypto|bitcoin|devoir|exercice\s+de\s+math|equation|tradui\w*|capitale\s+(?:du|de))\b",
    )
    return any(re.search(pattern, q) for pattern in out_of_scope_patterns)


def _is_gratitude_or_closing(text):
    return _compact_norm(text) in _CLOSING_EXACT


def _is_help_or_capabilities(text):
    q = _compact_norm(text)
    if not q or _is_out_of_scope_non_medical(text):
        return False
    return any(re.search(p, q) for p in _HELP_PATTERNS)


def _is_generic_health_intent(question_fr):
    q = _compact_norm(question_fr)
    if not q or _is_out_of_scope_non_medical(question_fr):
        return False
    patterns = (
        r"^(?:structures?|etablissements?|sante|medecin|docteur|doktoor|hopital|hopitaux)$",
        r"\b(?:structures?|etablissements?)\s+(?:de\s+sante|publiques?|sanitaires?)\b",
        r"\b(?:ou|fan)\s+(?:me\s+|se\s+)?(?:soigner|consulter|faire\s+soigner)\b",
        r"\b(?:voir|consulter|trouver|cherch\w*|wut|gis)\s+(?:un|une|des|les)?\s*"
        r"(?:medecin|docteur|doktoor|infirmier|structure|etablissement)\b",
        r"\b(?:besoin|soxla)\s+(?:d\s*)?(?:un|une)\s*(?:medecin|docteur|doktoor|structure|consultation)\b",
    )
    return any(re.search(p, q) for p in patterns)


def _is_national_request(question_fr):
    q = _compact_norm(question_fr)
    if not q:
        return False

    patterns = (
        r"\b(?:tous|toutes)\s+(?:les\s+)?(?:structures?|etablissements?)\b",
        r"\b(?:liste|ensemble)\s+des\s+(?:structures?|etablissements?)\b",
        r"\bcarte\s+sanitaire\b",
        r"\b(?:du|au|dans\s+le|tout\s+le|a\s+travers\s+le)\s+senegal\b",
        r"^senegal$",
    )
    return any(re.search(pattern, q) for pattern in patterns)


def _to_float(val):
    if val is None or val == "":
        return None
    try:
        num = float(str(val).replace(",", ".").strip().split()[0])
        return num if math.isfinite(num) else None
    except (ValueError, TypeError, IndexError):
        return None


def _is_valid_senegal_coords(lat, lon):
    if lat is None or lon is None:
        return False
    return 12.0 <= lat <= 17.0 and -18.0 <= lon <= -11.0


def _normalize_senegal_coords(raw_lat, raw_lon):
    lat = _to_float(raw_lat)
    lon = _to_float(raw_lon)
    if lat is None or lon is None:
        return None, None
    if _is_valid_senegal_coords(lat, lon):
        return lat, lon
    if _is_valid_senegal_coords(lon, lat):
        return lon, lat
    return None, None


def _canonicalize_location(location):
    if not location:
        return None
    normalized = normalize(location)
    aliases = {}
    return aliases.get(normalized, clean_text(location))


def _dedup_name_key(nom):
    tokens = re.sub(r"[^a-z0-9]+", " ", normalize(nom)).split()
    return " ".join(t for t in tokens if t not in _DEDUP_STOPWORDS)


def _is_closed_entry(structure):
    status_norm = normalize(structure.get("statut", ""))
    hours_norm = normalize(structure.get("horaires", ""))
    if status_norm in ("ferme", "fermee", "closed"):
        return True
    return (
        bool(re.match(r"^\s*ferme\b", hours_norm))
        or "reconstruction" in hours_norm
        or "hors service" in hours_norm
    )


# ============================================================
# LOCALITÉS, SERVICES & COMPTAGE GLOBAL GRAPHDB
# ============================================================

def _get_graphdb_locations():
    global _GRAPHDB_LOCATIONS_CACHE

    if _GRAPHDB_LOCATIONS_CACHE is not None:
        return _GRAPHDB_LOCATIONS_CACHE

    query = f"""
    PREFIX sante: <{ONTOLOGY}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT DISTINCT ?loc
    WHERE {{
        {{ ?s sante:estSitueeDans ?c . ?c rdfs:label ?loc . }}
        UNION
        {{ ?c sante:faitPartieDeDepartement ?d . ?d rdfs:label ?loc . }}
        UNION
        {{ ?d sante:faitPartieDeRegion ?r . ?r rdfs:label ?loc . }}
    }}
    """

    try:
        result = execute_sparql(query)
        locations = {
            clean_text(row.get("loc", {}).get("value"))
            for row in result.get("results", {}).get("bindings", [])
        }
        _GRAPHDB_LOCATIONS_CACHE = sorted(
            (
                loc
                for loc in locations
                if loc
                and len(normalize(loc)) >= 4
                and normalize(loc) not in _LOCATION_STOPWORDS
            ),
            key=lambda value: len(normalize(value)),
            reverse=True,
        )
    except Exception as error:
        print("Erreur chargement localités GraphDB :", error)
        _GRAPHDB_LOCATIONS_CACHE = []

    return _GRAPHDB_LOCATIONS_CACHE


def _get_graphdb_services():
    global _GRAPHDB_SERVICES_CACHE

    now = time.monotonic()
    if (
        _GRAPHDB_SERVICES_CACHE is not None
        and (now - _GRAPHDB_SERVICES_CACHE[0]) < _SERVICES_CACHE_TTL_SEC
    ):
        return _GRAPHDB_SERVICES_CACHE[1]

    raw_items = list_graphdb_services()
    enriched = []
    for item in raw_items:
        label = clean_text(item.get("label"))
        norm = _compact_norm(label)
        if not label or len(norm) < 3:
            continue
        enriched.append({
            "label": label,
            "norm": norm,
            "count": int(item.get("count", 0)),
        })

    enriched.sort(key=lambda x: len(x["norm"]), reverse=True)
    _GRAPHDB_SERVICES_CACHE = (now, enriched)
    return enriched


def _count_all_structures():
    query = f"""
    PREFIX sante: <{ONTOLOGY}>
    SELECT (COUNT(DISTINCT ?structure) AS ?nb)
    WHERE {{
        ?structure sante:nomStructure ?nom .
    }}
    """
    try:
        result = execute_sparql(query)
        bindings = result.get("results", {}).get("bindings", [])
        if bindings:
            return int(bindings[0].get("nb", {}).get("value", 0))
    except Exception as error:
        print("Erreur comptage national GraphDB :", error)
    return 0


# ============================================================
# DÉTECTION DYNAMIQUE DES SERVICES (EXACT + SYNONYMES + FUZZY)
# ============================================================

def _find_graphdb_service_label(candidate_norm):
    if not candidate_norm:
        return None
    for item in _get_graphdb_services():
        if item["norm"] == candidate_norm:
            return item["label"]
        if service_matches_text(item["label"], candidate_norm):
            if len(candidate_norm.split()) == len(item["norm"].split()):
                return item["label"]
    return None


def _find_fuzzy_graphdb_service_label(candidate_norm, cutoff=0.80):
    if not candidate_norm or len(candidate_norm) < 5:
        return None
    by_norm = {
        item["norm"]: item["label"]
        for item in _get_graphdb_services()
        if len(item["norm"]) >= 6 and item["norm"] not in _GENERIC_SERVICE_LABELS
    }
    if not by_norm:
        return None
    matches = difflib.get_close_matches(
        candidate_norm, list(by_norm.keys()), n=1, cutoff=cutoff
    )
    return by_norm[matches[0]] if matches else None


def _extract_explicit_service_phrase(question_fr):
    q = _compact_norm(question_fr)
    match = re.search(
        r"\bservice\s+(?:de\s+la\s+|de\s+l\s+|de\s+|du\s+|des\s+|d\s+)?"
        r"([a-z0-9]+(?:\s+[a-z0-9]+){0,3})\b",
        q,
    )
    if not match:
        return None

    raw_tokens = match.group(1).split()
    kept = []
    for tok in raw_tokens:
        if tok in _INTERNAL_CONNECTORS and kept:
            kept.append(tok)
            continue
        if tok in _EXPLICIT_SERVICE_STOPWORDS or len(tok) <= 2:
            break
        kept.append(tok)

    while kept and kept[-1] in _INTERNAL_CONNECTORS:
        kept.pop()

    candidate = " ".join(kept).strip()
    return candidate if len(candidate) >= 3 else None


def _detect_service_dynamic(question_fr, programme=None):
    q_norm = _compact_norm(question_fr)
    if not q_norm:
        return None

    # 1. Demande explicite "service <X>"
    explicit_phrase = _extract_explicit_service_phrase(question_fr)
    if explicit_phrase:
        exact_label = _find_graphdb_service_label(explicit_phrase)
        if exact_label:
            return exact_label

        for syn_key, syn_pattern in _SERVICE_SYNONYMS:
            if re.fullmatch(syn_pattern, explicit_phrase):
                return _find_graphdb_service_label(syn_key) or syn_key

        fuzzy_label = _find_fuzzy_graphdb_service_label(explicit_phrase, cutoff=0.78)
        if fuzzy_label:
            return fuzzy_label

        return explicit_phrase

    # 2. Correspondance directe avec tous les services réels de GraphDB (plus long d'abord)
    for item in _get_graphdb_services():
        srv_norm = item["norm"]
        if srv_norm in _GENERIC_SERVICE_LABELS:
            continue
        if service_matches_text(q_norm, srv_norm):
            return item["label"]

    # 3. Mot wolof sans collision ("bëñ" = dent)
    if re.search(r"\bbëñ\b", (question_fr or "").lower()):
        return _find_graphdb_service_label("odontologie") or "dentaire"

    # 4. Synonymes médicaux / formulations indirectes
    for syn_key, syn_pattern in _SERVICE_SYNONYMS:
        if syn_key == "vaccination" and programme and normalize(programme) == "pev":
            continue
        if re.search(syn_pattern, q_norm):
            return _find_graphdb_service_label(syn_key) or syn_key

    # 5. Repli sur SERVICE_KEYWORDS de config.py
    cfg_srv = detect_service(question_fr)
    if cfg_srv and _compact_norm(cfg_srv) not in _GENERIC_SERVICE_LABELS:
        return _find_graphdb_service_label(_compact_norm(cfg_srv)) or cfg_srv

    # 6. Tolérance aux fautes de frappe sur les mots isolés (ex. "neulogie" -> "Neurologie")
    known_locs = {_compact_norm(loc) for loc in _get_graphdb_locations()}
    for tok in q_norm.split():
        if len(tok) < 6 or tok in _FUZZY_SKIP_WORDS or tok in known_locs:
            continue
        fuzzy_label = _find_fuzzy_graphdb_service_label(tok, cutoff=0.80)
        if fuzzy_label:
            return fuzzy_label

    return None


def _is_list_all_services_request(question_fr):
    q = _compact_norm(question_fr)
    if not q:
        return False
    if re.search(r"\b(?:quelles?|quels?)\s+(?:structures?|etablissements?|hopitaux|centres?|postes?)\b", q):
        return False

    patterns = (
        r"\b(?:quels?|quelles?)\s+(?:sont\s+)?(?:les\s+)?services\b",
        r"\b(?:liste|ensemble|catalogue)\s+(?:de\s+tous\s+)?(?:les\s+|des\s+)?services\b",
        r"\btous\s+(?:les\s+)?services\b",
        r"\bservices?\s+(?:qui\s+existent|existants?|disponibles?|proposes?|offerts?|publics?)\b",
        r"\b(?:ban|yan|yu)\s+services\b",
    )
    return any(re.search(p, q) for p in patterns)


def _render_services_catalog(services_list, lang="fr", location=None):
    if not services_list:
        zone = f" ci **{location}**" if (location and lang == "wo") else (
            f" dans la zone de **{location}**" if location else ""
        )
        if lang == "wo":
            return f"Amaguma liste services yi{zone} léegi."
        return f"Je n'ai trouvé aucun service enregistré{zone} pour le moment."

    count_total = len(services_list)
    if lang == "wo":
        head = (
            f"Am na **{count_total} services** ci structures publiques yi nekk ci **{location}** :"
            if location
            else f"Yii ñooy **{count_total} services** yi am ci réseau de santé publique ci Sénégal :"
        )
        lines = []
        for item in services_list:
            lbl = _beautify_label(item["label"])
            nb = item["count"]
            unit = "structure" if nb == 1 else "structures"
            lines.append(f"- **{lbl}** ({nb} {unit})")
        closing = "Bindal turu service bi ak sa gox ngir ma wone la structures yi ko am."
        return head + "\n\n" + "\n".join(lines) + "\n\n" + closing

    head = (
        f"Voici les **{count_total} services** proposés dans les structures publiques de la zone de **{location}** :"
        if location
        else f"Voici les **{count_total} services** actuellement recensés dans le réseau de santé public au Sénégal :"
    )
    lines = []
    for item in services_list:
        lbl = _beautify_label(item["label"])
        nb = item["count"]
        unit = "structure" if nb == 1 else "structures"
        lines.append(f"- **{lbl}** ({_format_int_fr(nb)} {unit})")
    closing = (
        "Indiquez simplement un service (et éventuellement une commune ou région) "
        "pour afficher les établissements concernés."
    )
    return head + "\n\n" + "\n".join(lines) + "\n\n" + closing


# ============================================================
# DÉTECTION DE LA LOCALISATION (GRAPHDB DYNAMIQUE UNIQUEMENT)
# ============================================================

def _detect_location_enhanced(question, question_fr):
    location = detect_location(question_fr) or detect_location(question)
    if location and normalize(location) not in _LOCATION_STOPWORDS:
        return _canonicalize_location(location)

    q_norm = normalize(question_fr)

    # Liste triée du libellé le plus long au plus court :
    # "Médina Gounass" est testé avant "Médina".
    for known_location in _get_graphdb_locations():
        known_norm = normalize(known_location)
        if re.search(rf"(^|[^a-z0-9]){re.escape(known_norm)}($|[^a-z0-9])", q_norm):
            return _canonicalize_location(known_location)

    explicit_pattern = (
        r"\b(?:suis|sui|habite|trouve|reste|actuellement|nekk)"
        r"\s+(?:a|au|aux|dans|en|ci)\s+"
        r"([a-z0-9\-]+(?:\s+[a-z0-9\-]+){0,2})"
    )
    match = re.search(explicit_pattern, q_norm)

    if match:
        tokens = match.group(1).split()
        kept = []
        for token in tokens:
            if token in _LOCATION_STOPWORDS:
                break
            kept.append(token)
        candidate = " ".join(kept).strip()
        if len(candidate) >= 4 and candidate not in {"grand", "petit"}:
            return _canonicalize_location(candidate.title())

    return None


def _is_personal_location_statement(text):
    return bool(re.search(_PERSONAL_LOC_PATTERN, normalize(text)))


def _extract_personal_location_from_history(history):
    if not history:
        return None
    for turn in reversed(history[-6:]):
        if turn.get("role") != "user":
            continue
        previous_text = clean_text(turn.get("content"))
        if previous_text and _is_personal_location_statement(previous_text):
            previous_location = _detect_location_enhanced(previous_text, previous_text)
            if previous_location:
                return previous_location
    return None


def _extract_followup_hint(history):
    if not history:
        return ""
    for turn in reversed(history[-3:]):
        if turn.get("role") == "assistant":
            content = clean_text(turn.get("content"))
            if content:
                return content[:220]
    return ""


def _history_asks_for_location(hint):
    h = _compact_norm(hint)
    if not h:
        return False
    return any(
        marker in h
        for marker in (
            "quelle commune",
            "quel quartier",
            "quelle region",
            "ban commune",
            "ban quartier",
            "ban region",
            "ou vous trouvez",
            "indiquez simplement votre commune",
            "indiquez votre commune",
        )
    )


def _is_gps_activation_reply(question_fr, history):
    q_norm = normalize(question_fr)
    if len(q_norm.split()) > 6:
        return False
    markers = (
        "actif", "active", "activee", "activer",
        "geolocalisation", "localisation", "position", "gps",
    )
    if not any(marker in q_norm for marker in markers):
        return False
    hint = normalize(_extract_followup_hint(history))
    return any(
        word in hint for word in ("geolocalisation", "commune", "quartier", "proches")
    )


# ============================================================
# DISTANCES GPS (HAVERSINE)
# ============================================================

def _haversine_km(lat1, lon1, lat2, lon2):
    earth_radius = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = (
        math.sin(dp / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    )
    a = min(1.0, max(0.0, a))
    return earth_radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _format_distance_label(value):
    if value is None or value == "":
        return ""
    number = _to_float(value)
    if number is None:
        return ""
    if number < 1:
        return f"{round(number * 1000)} m"
    return f"{number:.1f}".replace(".", ",") + " km"


def _attach_distances(structures, ref_lat=None, ref_lon=None, sort_by_dist=True):
    user_lat, user_lon = _normalize_senegal_coords(ref_lat, ref_lon)
    has_reference = user_lat is not None and user_lon is not None
    enriched = []

    for structure in structures or []:
        item = dict(structure)
        structure_lat, structure_lon = _normalize_senegal_coords(
            item.get("latitude") or item.get("lat"),
            item.get("longitude") or item.get("lng") or item.get("lon"),
        )
        distance = None
        if has_reference and structure_lat is not None and structure_lon is not None:
            distance = _haversine_km(user_lat, user_lon, structure_lat, structure_lon)

        if distance is not None:
            item["distance_km"] = round(distance, 2)
            item["distance"] = _format_distance_label(distance)
            item["_sort_dist"] = distance
        else:
            item.pop("distance_km", None)
            item["distance"] = ""
            item["_sort_dist"] = float("inf")

        enriched.append(item)

    if has_reference and sort_by_dist:
        enriched.sort(key=lambda item: item["_sort_dist"])

    for item in enriched:
        item.pop("_sort_dist", None)

    return enriched


# ============================================================
# NETTOYAGE ET FILTRAGE DES STRUCTURES
# ============================================================

def _deduplicate_structures(structures):
    deduped = []
    index_by_key = {}

    for structure in structures:
        nom_norm = _dedup_name_key(structure.get("nom", ""))
        commune_norm = normalize(structure.get("commune", ""))
        key = (nom_norm, commune_norm) if nom_norm else (structure.get("id", ""),)

        if key in index_by_key:
            existing = deduped[index_by_key[key]]
            existing_tel = clean_text(existing.get("contact"))
            new_tel = clean_text(structure.get("contact"))
            if (not existing_tel or normalize(existing_tel) == "non disponible") and (
                new_tel and normalize(new_tel) != "non disponible"
            ):
                existing["contact"] = new_tel
            if not clean_text(existing.get("horaires")) and clean_text(structure.get("horaires")):
                existing["horaires"] = structure["horaires"]
            if (existing.get("latitude") is None or existing.get("longitude") is None) and (
                structure.get("latitude") is not None and structure.get("longitude") is not None
            ):
                existing["latitude"] = structure["latitude"]
                existing["longitude"] = structure["longitude"]
            if not clean_text(existing.get("type")) and clean_text(structure.get("type")):
                existing["type"] = structure["type"]
            for field in ("services", "programmes"):
                cur_list = list(existing.get(field) or [])
                for val in structure.get(field) or []:
                    if val and val not in cur_list:
                        cur_list.append(val)
                existing[field] = cur_list
            continue

        index_by_key[key] = len(deduped)
        deduped.append(dict(structure))

    return deduped


def _filter_location_homonyms(structures, location, question_fr):
    if not location:
        return structures
    loc_norm = normalize(location)
    q_norm = normalize(question_fr)
    if (
        loc_norm == "pikine"
        and "saint-louis" not in q_norm
        and "saint louis" not in q_norm
    ):
        filtered = [
            s for s in structures
            if "saint-louis" not in normalize(s.get("region", ""))
        ]
        if filtered:
            return filtered
    return structures


def _filter_reasonable_radius(structures, has_gps, has_explicit_location):
    if not has_gps or has_explicit_location:
        return structures
    filtered = []
    for structure in structures:
        distance = _to_float(structure.get("distance_km"))
        if distance is not None and distance <= MAX_RADIUS_KM:
            filtered.append(structure)
    return filtered


def _filter_closed_and_far_outliers(structures, keep_closed=False):
    if keep_closed:
        return structures
    return [s for s in structures if not _is_closed_entry(s)]


# ============================================================
# DÉTECTION DES INTENTIONS
# ============================================================

def _is_proximity_request(question_fr):
    q_norm = normalize(question_fr)
    markers = (
        "proche", "proches", "pres de moi", "autour de moi", "autour",
        "alentours", "a proximite", "a cote", "ma position", "ma localite",
        "ma localiter", "ma commune", "ma zone", "mon quartier",
        "localisation", "ou je suis", "dans le coin", "ici", "jege",
    )
    return any(
        re.search(rf"(^|[^a-z0-9]){re.escape(marker)}($|[^a-z0-9])", q_norm)
        for marker in markers
    )


def _extract_structure_name_query(question_fr):
    cleaned = re.sub(r"\bdalal\s+diam\b", "dalal jamm", question_fr, flags=re.IGNORECASE)
    q_norm = normalize(cleaned)

    if re.search(
        r"\b(?:quelles?|quels?)\s+(?:structures?|etablissements?|hopitaux|centres?|postes?)\b",
        q_norm,
    ):
        return None

    known_aliases = [
        "dalal jamm",
        "le dantec",
        "aristide le dantec",
        "fann",
        "principal",
        "abass ndao",
        "barthime",
    ]
    for alias in known_aliases:
        if re.search(rf"(^|[^a-z0-9]){re.escape(alias)}($|[^a-z0-9])", q_norm):
            return alias

    known_services = {item["norm"] for item in _get_graphdb_services()}

    patterns = [
        r"(?:services?|horaires?|telephone|contact|adresse|infos?)"
        r"\s+(?:de|du|des|d)\s+([a-z0-9\s\-]{4,40})",
        r"(?:hopital|centre de sante|poste de sante|chnu|chr|chu)"
        r"\s+([a-z0-9\s\-]{4,40})",
    ]
    for pattern in patterns:
        match = re.search(pattern, q_norm)
        if match:
            candidate = match.group(1).strip()
            cand_norm = _compact_norm(candidate)
            if (
                len(candidate) >= 4
                and "moi" not in candidate
                and cand_norm not in known_services
                and cand_norm not in _EXPLICIT_SERVICE_STOPWORDS
                and not any(re.fullmatch(pat, cand_norm) for _k, pat in _SERVICE_SYNONYMS)
                and not _find_fuzzy_graphdb_service_label(cand_norm, cutoff=0.82)
            ):
                return candidate
    return None


def _structure_has_service(structure, service):
    if not service:
        return True
    return any(
        service_matches_text(srv, service)
        for srv in (structure.get("services") or [])
    )


def _structure_has_exact_service(structure, service):
    if not service:
        return False
    target = _compact_norm(service)
    return any(
        _compact_norm(srv) == target
        for srv in (structure.get("services") or [])
    )


def _prioritize_for_service(structures, service, location=None):
    if not service and not location:
        return structures

    loc_norm = normalize(location) if location else ""
    has_distances = any(_to_float(s.get("distance_km")) is not None for s in structures)
    hospital_keywords = ("hopital", "chr", "chu", "eps", "centre de sante")

    def priority_key(structure):
        cat_str = normalize(
            f"{structure.get('type', '')} {structure.get('categorie', '')} {structure.get('nom', '')}"
        )
        commune_str = normalize(structure.get("commune", ""))
        has_service = 1 if service and _structure_has_service(structure, service) else 0
        is_exact_service = 1 if service and _structure_has_exact_service(structure, service) else 0
        is_higher_level = 1 if service and any(k in cat_str for k in hospital_keywords) else 0
        is_exact_commune = 1 if loc_norm and loc_norm in commune_str else 0
        distance = _to_float(structure.get("distance_km"))
        distance = distance if distance is not None else float("inf")

        if has_distances:
            return (-has_service, distance, normalize(structure.get("nom", "")))
        return (
            -has_service,
            -is_exact_service,
            -is_higher_level,
            -is_exact_commune,
            normalize(structure.get("nom", "")),
        )

    return sorted(structures, key=priority_key)


def _matches_explicit_location(structure, location):
    if not location:
        return True
    target = normalize(location)
    fields = (
        structure.get("commune", ""),
        structure.get("departement", ""),
        structure.get("region", ""),
        structure.get("nom", ""),
    )
    pattern = rf"(^|[^a-z0-9]){re.escape(target)}($|[^a-z0-9])"
    for value in fields:
        value_norm = normalize(value)
        if value_norm and re.search(pattern, value_norm):
            return True
    return False


def _slots_from_user_history(history):
    service = None
    stype = None
    near = False
    for turn in reversed((history or [])[-6:]):
        if turn.get("role") != "user":
            continue
        text = clean_text(turn.get("content"))
        if not text:
            continue
        prog = detect_programme(text)
        service = service or _detect_service_dynamic(text, programme=prog)
        stype = stype or detect_structure_type(text)
        near = near or _is_proximity_request(text)
        if service or stype:
            break
    return service, stype, near


# ============================================================
# FORMATAGE NATUREL DES RÉPONSES (SANS RÉÉNUMÉRATION)
# ============================================================

def _format_int_fr(n):
    return f"{int(n):,}".replace(",", " ")


def _beautify_label(value):
    cleaned = clean_text(value)
    if not cleaned:
        return ""
    return _DISPLAY_LABELS.get(normalize(cleaned), cleaned)


def _dedupe_labels(values):
    out = []
    seen = set()
    for x in values or []:
        lbl = _beautify_label(x)
        key = _compact_norm(lbl)
        if not lbl or not key or key in seen:
            continue
        seen.add(key)
        out.append(lbl)
    return out


def _beautify_structures_labels(structures):
    for s in structures or []:
        s["services"] = _dedupe_labels(s.get("services"))
        s["programmes"] = _dedupe_labels(s.get("programmes"))
    return structures


def _service_in_sentence(label):
    cleaned = _beautify_label(label)
    if not cleaned:
        return ""
    if "(" in cleaned:
        return cleaned
    words = []
    for w in cleaned.split():
        if w.upper() in _KEEP_CASE_TOKENS or (w.isupper() and len(w) <= 5):
            words.append(w)
        else:
            words.append(w.lower())
    return " ".join(words)


def _service_with_article(label):
    cleaned = _beautify_label(label)
    if not cleaned:
        return ""
    return _FR_SERVICE_ARTICLES.get(normalize(cleaned), _service_in_sentence(cleaned))


def _join_natural(items, lang="fr"):
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    conj = " ak " if lang == "wo" else " et "
    return ", ".join(items[:-1]) + conj + items[-1]


def _de_service_phrase(label):
    low = (label or "").strip().lower()
    if not low:
        return ""
    if normalize(low[0]) in ("a", "e", "i", "o", "u", "y", "h"):
        return f"d'**{low}**"
    return f"de **{low}**"


def _format_location_short(s):
    commune = clean_text(s.get("commune"))
    departement = clean_text(s.get("departement"))
    if commune and departement and normalize(commune) != normalize(departement):
        return f"{commune}, {departement}"
    return commune or departement or clean_text(s.get("region"))


def _format_location_full(s):
    parts = []
    for field in ("commune", "departement", "region"):
        val = clean_text(s.get(field))
        if val and normalize(val) not in [normalize(p) for p in parts]:
            parts.append(val)
    return ", ".join(parts)


def _name_with_article_fr(nom, stype_norm=""):
    n_low = normalize(nom)
    is_fem = (
        any(n_low.startswith(p) for p in ("case", "clinique", "maternite", "antenne", "infirmerie", "extension"))
        or ("case" in stype_norm and not n_low.startswith(("centre", "poste", "hopital")))
    )
    if n_low.startswith(("hopital", "extension", "etablissement", "antenne", "infirmerie", "ancienne")):
        art = "L'"
    elif n_low[:1] in ("a", "e", "i", "o", "u", "y"):
        art = "L'"
    elif is_fem:
        art = "La "
    else:
        art = "Le "
    return f"{art}**{nom}**", is_fem


def _is_likely_closed_now(raw_hours):
    h = normalize(raw_hours)
    if not h or "24h" in h:
        return False
    if h.startswith("ferme") or "reconstruction" in h or "hors service" in h:
        return True
    match = re.search(
        r"lun\s*-\s*ven\s*(\d{1,2})h(?:\s*(\d{2}))?\s*-\s*(\d{1,2})h(?:\s*(\d{2}))?",
        h,
    )
    if not match:
        return False
    now = datetime.now(timezone.utc)  # Dakar (GMT+0)
    if now.weekday() >= 5:
        return True
    start_h, start_m = int(match.group(1)), int(match.group(2) or 0)
    end_h, end_m = int(match.group(3)), int(match.group(4) or 0)
    current_min = now.hour * 60 + now.minute
    return current_min < (start_h * 60 + start_m) or current_min >= (end_h * 60 + end_m)


def _order_services_with_match_first(services_raw, service_filter):
    all_services = _dedupe_labels(services_raw)
    if not service_filter:
        return all_services, []
    matched = [srv for srv in all_services if service_matches_text(srv, service_filter)]
    others = [srv for srv in all_services if srv not in matched]
    return matched + others, matched


def _build_intro(
    shown,
    lang,
    place=None,
    is_national=False,
    is_service_national=False,
    total_count=None,
    has_distances=False,
    has_explicit_location=False,
    min_dist_km=None,
    structure_type=None,
    service=None,
    programme=None,
    used_radius=False,
    radius_km=30,
):
    total = total_count if total_count else shown
    type_pair = _TYPE_LABELS.get(structure_type)
    service_lbl = _beautify_label(service) if service else ""
    service_art = _service_with_article(service_lbl) if service_lbl else ""
    prog_lbl = _beautify_label(programme) if programme else ""

    is_fem_list = (structure_type is None) or (structure_type == "CaseSante")
    cls_word = "classées" if is_fem_list else "classés"
    rec_word = "recensées" if is_fem_list else "recensés"
    proche_phrase = (
        "de la plus proche à la plus éloignée"
        if is_fem_list
        else "du plus proche au plus éloigné"
    )

    if lang == "wo":
        extra_wo = ""
        if service_lbl and prog_lbl:
            extra_wo = f" yi am **{service_lbl}** te bokk ci **{prog_lbl}**"
        elif service_lbl:
            extra_wo = f" yi am service **{service_lbl}**"
        elif prog_lbl:
            extra_wo = f" yi bokk ci programme **{prog_lbl}**"
        order_wo = ", toftale ci yi la gën a jege" if has_distances else ""
        label = type_pair[1] if type_pair else "structures publiques"

        if is_national:
            if total > shown:
                return (
                    f"Ci Sénégal, am na **{_format_int_fr(total)}** structures publiques ci total. "
                    f"Yii ñooy **{shown}** yi njëkk{order_wo}, ci fiches yi ci suuf."
                )
            return f"Gis naa **{_format_int_fr(total)} {label}**{extra_wo} ci Sénégal{order_wo}."
        if is_service_national and service_lbl:
            return f"Gis naa **{shown} {label}** ci Sénégal{extra_wo}{order_wo}."
        if used_radius and not place and has_distances:
            return f"Gis naa **{shown} {label}**{extra_wo} ci **{radius_km} km** ci sa wët{order_wo}."
        zone = f" ci **{place}**" if place else ""
        if has_distances and not (has_explicit_location and min_dist_km is not None and min_dist_km > 15):
            return f"Gis naa **{shown} {label}**{extra_wo} yi la gën a jege{zone}."
        return f"Gis naa **{shown} {label}**{extra_wo}{zone}{order_wo}."

    details = []
    if service_lbl:
        details.append(f"avec un service {_de_service_phrase(service_lbl)}")
    if prog_lbl:
        details.append(f"participant au programme **{prog_lbl}**")
    details_txt = (" " + " et ".join(details)) if details else ""

    if is_national:
        order_txt = f", {cls_word} {proche_phrase} de votre position" if has_distances else ""
        if total > shown:
            return (
                f"Le réseau public sénégalais compte **{_format_int_fr(total)}** structures au total. "
                f"Un premier aperçu de **{shown}** établissements est affiché dans les fiches ci-dessous{order_txt}."
            )
        if type_pair:
            if total == 1:
                return f"J'ai trouvé {type_pair[0]}{details_txt} dans le secteur public au Sénégal."
            return (
                f"J'ai trouvé **{_format_int_fr(total)} {type_pair[1]}**{details_txt} "
                f"{rec_word} dans le secteur public au Sénégal{order_txt}."
            )
        return (
            f"J'ai trouvé **{_format_int_fr(total)} structures publiques**{details_txt} "
            f"{rec_word} au Sénégal{order_txt}."
        )

    base = f"**{shown} {type_pair[1]}**" if type_pair else f"**{shown} structures publiques**"
    if is_service_national and service_lbl:
        order_txt = f", {cls_word} {proche_phrase} de votre position" if has_distances else ""
        return f"J'ai trouvé {base} {rec_word} au Sénégal proposant **{service_art}**{order_txt}."

    if has_distances and place and has_explicit_location and min_dist_km is not None and min_dist_km > 15:
        return (
            f"J'ai trouvé {base}{details_txt} dans la zone de **{place}**, "
            f"{cls_word} {proche_phrase} de votre position."
        )
    if used_radius and not place and has_distances:
        return (
            f"Voici les {base}{details_txt} dans un rayon de **{radius_km} km** "
            f"autour de votre position, {cls_word} {proche_phrase}."
        )
    if has_distances and place:
        return f"J'ai trouvé {base}{details_txt} autour de **{place}**, {cls_word} {proche_phrase}."
    if has_distances:
        return f"J'ai trouvé {base}{details_txt}, {cls_word} {proche_phrase} de votre position."
    if place:
        return f"J'ai trouvé {base}{details_txt} dans la zone de **{place}**."
    return f"J'ai trouvé {base}{details_txt}."


def _render_single_structure(
    s,
    lang="fr",
    service=None,
    is_service_national=False,
    question="",
):
    nom = clean_text(s.get("nom")) or "Structure publique"
    stype = clean_text(s.get("type")) or "Structure publique"
    stype_norm = normalize(stype)
    loc_txt = _format_location_full(s)

    raw_hours = clean_text(s.get("horaires"))
    is_closed = _is_closed_entry(s)
    is_24h = (not is_closed) and ("24h" in normalize(raw_hours))
    closed_now = is_closed or _is_likely_closed_now(raw_hours)

    contact = clean_text(s.get("contact"))
    has_tel = bool(contact and normalize(contact) != "non disponible")

    ordered_services, matched_services = _order_services_with_match_first(
        s.get("services"), service
    )
    other_services = [srv for srv in ordered_services if srv not in matched_services]
    displayed_services = ordered_services[:12]

    services_fr = [_service_with_article(x) for x in displayed_services]
    services_raw = displayed_services
    programmes = _dedupe_labels(s.get("programmes"))[:6]

    dist = s.get("distance")
    q_norm = normalize(question)

    asks_services = any(k in q_norm for k in ("service", "soin", "offre", "propose", "specialite"))
    asks_hours = any(k in q_norm for k in ("horaire", "ouvert", "ferme", "heure", "nuit", "dimanche", "samedi", "24h"))
    asks_contact = any(k in q_norm for k in ("telephone", "numero", "tel", "contact", "appeler", "joindre"))
    asks_programmes = any(k in q_norm for k in ("programme", "pev", "pnlp", "cmu", "pnt", "sesame", "pecadom"))
    asks_location = any(k in q_norm for k in ("ou se trouve", "adresse", "localis", "distance", "loin", "quartier", "commune"))

    if lang == "wo":
        loc_part = f" (ci {loc_txt})" if loc_txt else ""
        dist_part = f", ci {dist}" if dist else ""
        if is_closed:
            status_txt = f" ({raw_hours})" if raw_hours else ""
            msg = f"Ràññeel ne **{nom}**{loc_part}{dist_part} dafa tëj léegi{status_txt}."
            if has_tel:
                msg += f" Mën nga leen woo ci **{contact}** ngir am yeneen xam-xam."
            return msg + "\n\nNdax bëgg nga ma wone beneen hôpital public bu ubbiku ci sa gox ?"

        parts = []
        if matched_services:
            matched_wo = _join_natural([f"**{m}**" for m in matched_services], "wo")
            if is_service_national:
                parts.append(
                    f"Ngir {matched_wo}, benn structure publique rekk lañu bind ci Sénégal léegi : "
                    f"**{nom}**{loc_part}{dist_part}."
                )
            else:
                parts.append(
                    f"Gis naa benn structure publique bu am {matched_wo} : "
                    f"**{nom}**{loc_part}{dist_part}."
                )
            if other_services:
                parts.append(f"Dafay joxe tamit {_join_natural(other_services[:11], 'wo')}.")
        elif services_raw:
            parts.append(f"**{nom}**{loc_part}{dist_part} dafay joxe {_join_natural(services_raw, 'wo')}.")
        else:
            parts.append(f"**{nom}** ({stype}) nekk na{loc_part}{dist_part}.")
        if programmes:
            parts.append(f"Bokk na tamit ci programmes {', '.join(f'**{p}**' for p in programmes)}.")

        practical = []
        if raw_hours:
            if is_24h:
                practical.append(f"ubbiku na **{raw_hours}**")
            elif closed_now:
                practical.append(f"horaires yi ñu bind mooy **{raw_hours}** (xeyna tëj na léegi)")
            else:
                practical.append(f"horaires yi mooy **{raw_hours}**")
        else:
            practical.append("horaires yi kenn tëralu leen ci liste bi")

        if has_tel:
            practical.append(f"mën nga leen woo ci **{contact}**")
        else:
            practical.append("amul numéro téléphone ci liste bi")

        p2_body = ", te ".join(practical)
        p2 = p2_body[:1].upper() + p2_body[1:] + "."

        closing = (
            "Ndax bëgg nga ma seet structure bu ubbiku 24h/24 bu la gën a jege, walla yeneen informations ?"
            if closed_now
            else "Ndax bëgg nga ma seet beneen structure walla beneen service ci sa gox ?"
        )
        return " ".join(parts) + "\n\n" + p2 + "\n\n" + closing

    # Français naturel
    name_phrase, is_fem = _name_with_article_fr(nom, stype_norm)
    name_phrase_mid = name_phrase[0].lower() + name_phrase[1:]
    subj = "elle" if is_fem else "il"
    subj_cap = "Elle" if is_fem else "Il"
    pron = "la" if is_fem else "le"
    situe = "située" if is_fem else "situé"
    ferme_adj = "fermée" if is_fem else "fermé"
    ouvert_adj = "ouverte" if is_fem else "ouvert"

    where_bits = []
    if loc_txt:
        where_bits.append(f"{situe} à {loc_txt}")
    if dist:
        where_bits.append(f"à environ {dist}")
    where_txt = f" ({', '.join(where_bits)})" if where_bits else ""

    if is_closed:
        status_label = raw_hours if raw_hours else "Fermé"
        tel_clause = (
            f" Vous pouvez tenter de {pron} joindre au **{contact}** pour toute information pratique."
            if has_tel
            else " Son numéro de téléphone n'est pas encore renseigné."
        )
        return (
            f"Attention : {name_phrase}{where_txt} est actuellement indiqué comme **{status_label}**."
            f"{tel_clause}\n\n"
            "Souhaitez-vous que je vous oriente vers un autre hôpital ou centre de santé ouvert à proximité ?"
        )

    paragraphs = []
    hours_done = False
    tel_done = False
    services_done = False
    progs_done = False
    progs_bold = _join_natural([f"**{p}**" for p in programmes])

    if matched_services and not asks_contact and not asks_hours and not asks_programmes:
        matched_bold = _join_natural([f"**{_service_with_article(x)}**" for x in matched_services])
        if is_service_national:
            first_para = (
                f"Pour {matched_bold}, **une seule** structure publique est actuellement recensée "
                f"au Sénégal : {name_phrase_mid}{where_txt}."
            )
        else:
            first_para = (
                f"J'ai trouvé une structure publique proposant {matched_bold} : "
                f"{name_phrase_mid}{where_txt}."
            )
        if other_services:
            other_fr = [_service_with_article(x) for x in other_services[:11]]
            first_para += f" {subj_cap} propose également {_join_natural(other_fr)}."
        paragraphs.append(first_para)
        services_done = True
    elif asks_contact:
        if has_tel:
            paragraphs.append(f"{name_phrase}{where_txt} est joignable au **{contact}**.")
        else:
            paragraphs.append(
                f"Je n'ai malheureusement pas encore de numéro de téléphone renseigné pour {name_phrase_mid}{where_txt}."
            )
        tel_done = True
    elif asks_hours:
        if raw_hours:
            if is_24h:
                paragraphs.append(f"{name_phrase}{where_txt} est {ouvert_adj} **{raw_hours}**.")
            elif closed_now:
                paragraphs.append(
                    f"{name_phrase}{where_txt} affiche les horaires **{raw_hours}** — "
                    f"{subj} risque donc d'être {ferme_adj} à cette heure-ci."
                )
            else:
                paragraphs.append(f"{name_phrase}{where_txt} affiche les horaires **{raw_hours}**.")
        else:
            paragraphs.append(f"Les horaires de {name_phrase_mid}{where_txt} ne sont pas encore précisés.")
        hours_done = True
    elif asks_location and loc_txt:
        dist_clause = f", à environ **{dist}** de votre position" if dist else ""
        paragraphs.append(f"{name_phrase} se trouve à **{loc_txt}**{dist_clause}.")
    elif asks_programmes and programmes:
        paragraphs.append(f"{name_phrase}{where_txt} participe aux programmes {progs_bold}.")
        progs_done = True
    elif asks_services and services_fr:
        first_para = f"{name_phrase}{where_txt} propose {_join_natural(services_fr)}."
        if programmes:
            first_para += f" {subj_cap} participe aussi aux programmes {progs_bold}."
            progs_done = True
        paragraphs.append(first_para)
        services_done = True
    else:
        kind_txt = "une structure publique" if is_fem else "un établissement public"
        first_para = f"{name_phrase} est {kind_txt}"
        if loc_txt:
            first_para += f" {situe} à {loc_txt}"
        if dist:
            first_para += f" (à environ {dist})"
        first_para += "."
        if services_fr:
            first_para += f" On y retrouve {_join_natural(services_fr)}."
            services_done = True
        paragraphs.append(first_para)

    practical_bits = []
    if not services_done and services_fr and not asks_location:
        practical_bits.append(f"{subj_cap} propose notamment {_join_natural(services_fr)}.")
    if not progs_done and programmes and not asks_contact:
        practical_bits.append(f"{subj_cap} participe aussi aux programmes {progs_bold}.")

    missing_hours = (not hours_done) and (not raw_hours)
    missing_tel = (not tel_done) and (not has_tel)

    if missing_hours and missing_tel:
        practical_bits.append(
            "Côté pratique, ses horaires et son numéro de téléphone ne sont pas encore renseignés."
        )
    else:
        info_clauses = []
        if not hours_done and raw_hours:
            if is_24h:
                info_clauses.append(f"{subj} est {ouvert_adj} **{raw_hours}**")
            elif closed_now:
                info_clauses.append(
                    f"ses horaires indiqués sont **{raw_hours}** — {subj} risque donc d'être {ferme_adj} à cette heure-ci"
                )
            else:
                info_clauses.append(f"ses horaires indiqués sont **{raw_hours}**")
        if not tel_done and has_tel:
            info_clauses.append(f"vous pouvez {pron} joindre au **{contact}**")

        if info_clauses:
            joined = " et ".join(info_clauses) if len(info_clauses) == 2 else info_clauses[0]
            sentence = f"Côté pratique, {joined}."
            if missing_tel:
                sentence += " En revanche, je n'ai pas son numéro de téléphone."
            elif missing_hours:
                sentence += " En revanche, ses horaires ne sont pas encore précisés."
            practical_bits.append(sentence)
        elif missing_tel:
            msg = (
                "À noter que je n'ai pas non plus son numéro de téléphone."
                if asks_hours and not raw_hours
                else "À noter que je n'ai pas son numéro de téléphone."
            )
            practical_bits.append(msg)
        elif missing_hours:
            msg = (
                "À noter que ses horaires ne sont pas encore précisés non plus."
                if asks_contact and not has_tel
                else "À noter que ses horaires ne sont pas encore précisés."
            )
            practical_bits.append(msg)

    if practical_bits:
        paragraphs.append(" ".join(practical_bits))

    if (
        service
        and normalize(service) in _SPECIALIZED_SERVICES
        and any(k in stype_norm for k in ("case", "poste"))
    ):
        paragraphs.append(
            "Pour ce type d'examen spécialisé, mieux vaut vous orienter vers un **Centre de santé** ou un **Hôpital public (EPS)**."
        )

    closing = (
        "Souhaitez-vous que je cherche une structure ouverte 24h/24 à proximité, ou des informations sur un autre établissement ?"
        if closed_now
        else "Souhaitez-vous rechercher un autre service ou un établissement à proximité ?"
    )
    paragraphs.append(closing)

    return "\n\n".join(paragraphs)


def _render_answer(
    structures,
    lang,
    place=None,
    is_national=False,
    is_service_national=False,
    total_count=None,
    has_distances=False,
    has_explicit_location=False,
    structure_type=None,
    service=None,
    programme=None,
    question="",
    used_radius=False,
    radius_km=30,
):
    if not structures:
        return (
            "Amaguma structure bu méngook sa laaj léegi."
            if lang == "wo"
            else "Je n'ai trouvé aucune structure publique qui corresponde à cette recherche pour le moment."
        )

    shown = len(structures)
    if shown == 1 and not is_national:
        return _render_single_structure(
            structures[0],
            lang=lang,
            service=service,
            is_service_national=is_service_national,
            question=question,
        )

    min_dist = None
    missing_distance_count = 0
    missing_tel_count = 0
    missing_hours_count = 0
    open_24h_count = 0
    only_basic_tier = True

    for s in structures:
        d = _to_float(s.get("distance_km"))
        if d is not None:
            if min_dist is None or d < min_dist:
                min_dist = d
        elif has_distances:
            missing_distance_count += 1

        stype_norm = normalize(s.get("type", ""))
        if not any(k in stype_norm for k in ("case", "poste")):
            only_basic_tier = False

        horaires_clean = clean_text(s.get("horaires"))
        if not horaires_clean:
            missing_hours_count += 1
        elif "24h" in normalize(horaires_clean) and not _is_closed_entry(s):
            open_24h_count += 1

        contact = clean_text(s.get("contact"))
        if not contact or normalize(contact) == "non disponible":
            missing_tel_count += 1

    head = _build_intro(
        shown=shown,
        lang=lang,
        place=place,
        is_national=is_national,
        is_service_national=is_service_national,
        total_count=total_count,
        has_distances=has_distances,
        has_explicit_location=has_explicit_location,
        min_dist_km=min_dist,
        structure_type=structure_type,
        service=service,
        programme=programme,
        used_radius=used_radius,
        radius_km=radius_km,
    )

    is_fem_list = (structure_type is None) or (structure_type == "CaseSante")
    notes = []

    if not (is_national and (total_count or shown) > shown):
        notes.append(
            "Fiches yi ñoo ngi ci suuf."
            if lang == "wo"
            else "Les fiches détaillées sont affichées ci-dessous."
        )

    if open_24h_count == shown:
        notes.append(
            "Yépp dañu ubbiku **24h/24**."
            if lang == "wo"
            else ("Elles sont toutes ouvertes **24h/24**." if is_fem_list else "Ils sont tous ouverts **24h/24**.")
        )
    elif open_24h_count == 1:
        notes.append(
            "**1** ci ñoom dafa ubbiku **24h/24**."
            if lang == "wo"
            else (
                "1 d'entre elles est ouverte **24h/24**."
                if is_fem_list
                else "1 d'entre eux est ouvert **24h/24**."
            )
        )
    elif open_24h_count > 1:
        notes.append(
            f"**{open_24h_count}** ci ñoom dañu ubbiku **24h/24**."
            if lang == "wo"
            else (
                f"**{open_24h_count}** d'entre elles sont ouvertes **24h/24**."
                if is_fem_list
                else f"**{open_24h_count}** d'entre eux sont ouverts **24h/24**."
            )
        )

    if service and normalize(service) in _SPECIALIZED_SERVICES and only_basic_tier:
        notes.append(
            "Ngir examens spécialisés, demal ci **Centre de santé** walla **Hôpital public (EPS)**."
            if lang == "wo"
            else "Pour ce type d'examen spécialisé, mieux vaut vous orienter vers un **Centre de santé** ou un **Hôpital public (EPS)**."
        )

    if has_distances and missing_distance_count:
        notes.append(
            "Yenn structures yi amuñu coordonnées GPS, tax ñu nekk ci mujj bi."
            if lang == "wo"
            else "Les établissements sans coordonnées GPS renseignées apparaissent à la fin."
        )

    if missing_tel_count or missing_hours_count:
        if lang == "wo":
            missing_bits = []
            if missing_hours_count:
                missing_bits.append("horaires")
            if missing_tel_count:
                missing_bits.append("numéro téléphone")
            notes.append(f"Ci yenn structures yi, {' ak '.join(missing_bits)} amagul ci liste bi.")
        else:
            all_tel_missing = missing_tel_count == shown
            all_hours_missing = missing_hours_count == shown
            pron_some = "Pour certaines d'entre elles" if is_fem_list else "Pour certains d'entre eux"
            if missing_hours_count and missing_tel_count:
                prefix = (
                    "Pour ces établissements"
                    if (all_tel_missing and all_hours_missing)
                    else "Pour certains établissements"
                )
                notes.append(
                    f"{prefix}, les horaires et le numéro de téléphone ne sont pas encore renseignés."
                )
            elif missing_tel_count:
                prefix = "Pour ces établissements" if all_tel_missing else pron_some
                notes.append(f"{prefix}, le numéro de téléphone n'est pas encore renseigné.")
            else:
                prefix = "Pour ces établissements" if all_hours_missing else pron_some
                notes.append(f"{prefix}, les horaires ne sont pas encore renseignés.")

    if is_service_national and not has_distances:
        closing = (
            "Actival sa géolocalisation walla bind sa commune ngir ma toftale leen ci yi la gën a jege."
            if lang == "wo"
            else "Activez la géolocalisation ou indiquez votre commune pour les classer de la plus proche à la plus éloignée."
        )
    elif used_radius and not place and programme:
        closing = (
            "Bindal « ci Sénégal » walla beneen région ngir gis structures yi ci réew mi yépp."
            if lang == "wo"
            else "Précisez une région, une commune ou ajoutez « au Sénégal » pour afficher les résultats sur tout le pays."
        )
    else:
        closing = (
            "Ndax bëgg nga xam détail bu benn structure walla wut beneen service ci sa gox ?"
            if lang == "wo"
            else (
                "Précisez une région, une commune ou un service si vous voulez affiner cette recherche."
                if (is_national and (total_count or shown) > shown) or shown > 10
                else "Voulez-vous regarder un établissement en particulier ou chercher un service précis ?"
            )
        )
    notes.append(closing)

    return head + "\n\n" + " ".join(notes)


# ============================================================
# STATISTIQUES
# ============================================================

@router.get("/stats")
def get_stats():
    query_counts = f"""
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    PREFIX sante: <{ONTOLOGY}>

    SELECT ?labelCat (COUNT(DISTINCT ?s) AS ?nb)
    WHERE {{
        ?s sante:nomStructure ?nom .
        OPTIONAL {{ ?s sante:categorieOfficielle ?cat . }}
        OPTIONAL {{
            ?s rdf:type ?rdfType .
            FILTER(?rdfType != sante:StructureSante)
        }}
        BIND(COALESCE(
            STR(?cat),
            STRAFTER(STR(?rdfType), "#"),
            "Non classé"
        ) AS ?labelCat)
    }}
    GROUP BY ?labelCat
    ORDER BY DESC(?nb)
    """

    query_services = f"""
    PREFIX sante: <{ONTOLOGY}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT DISTINCT ?srvLabel
    WHERE {{
        ?s sante:nomStructure ?nom ;
           sante:offreService ?srv .
        OPTIONAL {{ ?srv rdfs:label ?lbl . }}
        BIND(COALESCE(
            STR(?lbl),
            IF(CONTAINS(STR(?srv), "#"), STRAFTER(STR(?srv), "#"), STR(?srv))
        ) AS ?srvLabel)
        FILTER(?srvLabel != "")
    }}
    ORDER BY ?srvLabel
    """

    query_programmes = f"""
    PREFIX sante: <{ONTOLOGY}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT DISTINCT ?progLabel
    WHERE {{
        ?s sante:nomStructure ?nom ;
           sante:participeA ?prog .
        OPTIONAL {{ ?prog rdfs:label ?lbl . }}
        BIND(COALESCE(
            STR(?lbl),
            IF(CONTAINS(STR(?prog), "#"), STRAFTER(STR(?prog), "#"), STR(?prog))
        ) AS ?progLabel)
        FILTER(?progLabel != "")
    }}
    ORDER BY ?progLabel
    """

    counts_by_key = {}
    services = []
    programmes = []

    try:
        res_counts = execute_sparql(query_counts)
        for row in res_counts.get("results", {}).get("bindings", []):
            raw_cat = clean_text(row.get("labelCat", {}).get("value"))
            nb = int(row.get("nb", {}).get("value", 0))
            norm_key = normalize(raw_cat)
            if norm_key:
                counts_by_key[norm_key] = counts_by_key.get(norm_key, 0) + nb

        res_srv = execute_sparql(query_services)
        for row in res_srv.get("results", {}).get("bindings", []):
            value = clean_text(row.get("srvLabel", {}).get("value"))
            if value and value not in services:
                services.append(value)

        res_prog = execute_sparql(query_programmes)
        for row in res_prog.get("results", {}).get("bindings", []):
            value = clean_text(row.get("progLabel", {}).get("value"))
            if value and value not in programmes:
                programmes.append(value)

        cases_count = sum(
            v for k, v in counts_by_key.items()
            if "case de sante" in k or k == "casesante"
        )
        postes_count = sum(
            v for k, v in counts_by_key.items()
            if "poste de sante" in k or k == "postesante"
        )
        centres_count = sum(
            v for k, v in counts_by_key.items()
            if "centre de sante" in k or "centresante" in k
        )
        hopitaux_count = sum(
            v for k, v in counts_by_key.items()
            if "hopital" in k or k.startswith("eps") or k == "chu"
        )

        return {
            "success": True,
            "summary": {
                "cases_de_sante": cases_count,
                "postes_de_sante": postes_count,
                "centres_de_sante": centres_count,
                "hopitaux": hopitaux_count,
            },
            "counts": counts_by_key,
            "services": services,
            "programmes": programmes,
        }
    except Exception as error:
        print("Erreur /stats GraphDB :", error)
        return {
            "success": False,
            "summary": {},
            "counts": {},
            "services": [],
            "programmes": [],
            "error": str(error),
        }


# ============================================================
# RÉPONSE STANDARD
# ============================================================

def _chat_response(
    answer,
    lang="fr",
    scenario="orientation",
    structures=None,
    contexte="",
    has_reliable_gps=False,
    rag=None,
):
    structures = structures or []
    response = {
        "success": True,
        "lang": lang,
        "scenario": scenario,
        "answer": answer,
        "reponse": answer,
        "response": answer,
        "message": answer,
        "contexte": contexte,
        "structures": structures,
        "has_reliable_gps": has_reliable_gps,
    }
    if rag is not None:
        response["rag"] = rag
    return response


# ============================================================
# ENDPOINT CHAT
# ============================================================

@router.post("/chat")
def chat(data: dict):
    question = (data.get("question") or data.get("message") or "").strip()
    mode = (data.get("mode") or "hybride").strip().lower()
    raw_lat = data.get("user_lat")
    raw_lon = data.get("user_lon")
    user_accuracy = _to_float(data.get("user_accuracy"))
    user_lat, user_lon = _normalize_senegal_coords(raw_lat, raw_lon)
    history = data.get("history") or []

    has_real_gps = (
        user_lat is not None
        and user_lon is not None
        and user_accuracy is not None
        and 0 <= user_accuracy <= REAL_GPS_MAX_ACCURACY_M
    )
    if not has_real_gps:
        user_lat = None
        user_lon = None

    if not question:
        return _chat_response("Veuillez saisir une question.", scenario="erreur") | {
            "success": False
        }

    question_ap = _normalize_apostrophes(question)
    lang = detect_language(question, data.get("lang"))

    # 1. SALUTATIONS
    if is_greeting(question):
        return _chat_response(
            greeting_response(question, lang=lang),
            lang=lang,
            scenario="salutation",
            has_reliable_gps=has_real_gps,
        )

    question_fr = re.sub(
        r"\bdalal\s+diam\b", "dalal jamm", question_ap, flags=re.IGNORECASE
    )

    # 2. URGENCES (source unique dans nlp_utils.py)
    if (
        is_emergency(question)
        or is_emergency(question_ap)
        or is_emergency(question_fr)
    ):
        return _chat_response(
            emergency_response(lang=lang),
            lang=lang,
            scenario="urgence",
            has_reliable_gps=has_real_gps,
        )

    # 2b. HORS PÉRIMÈTRE NON MÉDICAL (code, cuisine, météo, sport, etc.)
    if _is_out_of_scope_non_medical(question_fr):
        if lang == "wo":
            oos_answer = (
                "InfoSanté dafay dimbali nit ñi ngir gis structures de santé publiques ci Sénégal rekk. "
                "Mënuluma tontu ci laaj bii."
            )
        else:
            oos_answer = (
                "InfoSanté est dédié uniquement à l'orientation vers les structures et services "
                "du système de santé public sénégalais. Je ne peux pas répondre à cette demande."
            )
        return _chat_response(
            oos_answer,
            lang=lang,
            scenario="hors_perimetre",
            has_reliable_gps=has_real_gps,
        )

    # 2c. POLITESSE / REMERCIEMENTS
    if _is_gratitude_or_closing(question_fr):
        reply = (
            "Ñoo ko bokk ! Su fekkee soxla nga beneen structure walla service ci Sénégal, bindal rekk."
            if lang == "wo"
            else "Avec plaisir ! Si vous avez besoin d'une autre structure publique ou d'un service au Sénégal, n'hésitez pas."
        )
        return _chat_response(
            reply,
            lang=lang,
            scenario="politesse",
            has_reliable_gps=has_real_gps,
        )

    # 2d. AIDE / PRÉSENTATION D'INFOSANTÉ
    if _is_help_or_capabilities(question_fr):
        reply = (
            "Maa ngi tudd **InfoSanté** : mën naa la wone cases, postes, centres de santé ak hôpitaux publics "
            "ci Sénégal selon sa **service** (maternité, pédiatrie, échographie, psychiatrie…), "
            "sa **programme** (CMU, PEV, Plan Sésame) walla sa **commune**. Duma def diagnostic médical."
            if lang == "wo"
            else (
                "**InfoSanté** vous aide à trouver des cases, postes, centres de santé et hôpitaux publics au Sénégal "
                "selon un **service** (maternité, pédiatrie, échographie, neurologie…), un **programme** "
                "(CMU, PEV, Plan Sésame) ou une **commune**. Je ne fournis ni diagnostic ni avis médical."
            )
        )
        return _chat_response(
            reply,
            lang=lang,
            scenario="aide",
            has_reliable_gps=has_real_gps,
        )

    # 3. RÉPONSE À UNE DEMANDE D'ACTIVATION GPS
    if _is_gps_activation_reply(question_fr, history):
        history_location = _extract_personal_location_from_history(history)
        if not has_real_gps and not history_location:
            if lang == "wo":
                answer = (
                    "Sa navigateur mënuwul joxe sa position GPS léegi. "
                    "Bindal rekk sa **commune** walla sa **quartier** "
                    "(melni : Thiaroye, Petit Mbao, Pikine...) "
                    "ngir ma wone la structures yi la gën a jege."
                )
            else:
                answer = (
                    "Votre navigateur n'a pas encore pu transmettre "
                    "une position GPS suffisamment précise. "
                    "Indiquez simplement votre **commune** ou votre "
                    "**quartier** (ex. : Thiaroye, Petit Mbao, "
                    "Pikine, Médina...) et je vous orienterai."
                )
            return _chat_response(answer, lang=lang, scenario="clarification")
        question_fr = "structures les plus proches de moi"

    # 4. EXTRACTION DES INTENTIONS
    is_near_me = _is_proximity_request(question_fr)
    named_structure = None if is_near_me else _extract_structure_name_query(question_fr)
    programme = None if named_structure else detect_programme(question_fr)
    service = (
        None
        if named_structure
        else _detect_service_dynamic(question_fr, programme=programme)
    )
    location = _detect_location_enhanced(question_ap, question_fr)
    structure_type = None if named_structure else detect_structure_type(question_fr)

    if lang == "wo" and location and normalize(location) == "fann":
        if not re.search(r"\bfann\b", normalize(question_ap)):
            location = "Dakar" if "dakar" in normalize(question_ap) else None

    # 4b. LISTAGE DYNAMIQUE DES SERVICES EXISTANTS
    if (
        not named_structure
        and not service
        and not programme
        and not structure_type
        and mode != "llm_seul"
        and _is_list_all_services_request(question_fr)
    ):
        services_catalog = list_graphdb_services(location=location)
        answer = _render_services_catalog(
            services_catalog,
            lang=lang,
            location=location,
        )
        return _chat_response(
            answer,
            lang=lang,
            scenario="liste_services",
            has_reliable_gps=has_real_gps,
            rag={"graphdb_count": len(services_catalog), "semantic_count": 0},
        )

    is_national = (
        not location
        and not named_structure
        and (
            _is_national_request(question_fr)
            or (structure_type in NATIONAL_TYPES and not is_near_me)
        )
    )

    is_service_list_query = bool(service and not location and not named_structure)
    is_generic_health = _is_generic_health_intent(question_fr)

    # 5. RÉUTILISATION DE LA LOCALITÉ / DES CRITÈRES DE L'HISTORIQUE
    if (
        not location
        and not has_real_gps
        and not named_structure
        and not is_national
        and not is_service_list_query
    ):
        history_location = _extract_personal_location_from_history(history)
        if history_location and (is_near_me or service or structure_type or programme):
            location = history_location

    last_bot_hint = _extract_followup_hint(history) if history else ""
    asks_for_location = _history_asks_for_location(last_bot_hint)

    if (
        location
        and not any([service, programme, structure_type, named_structure])
        and len(question_fr.split()) <= 4
        and asks_for_location
    ):
        programme = programme or detect_programme(last_bot_hint)
        service = service or _detect_service_dynamic(last_bot_hint, programme=programme)
        structure_type = structure_type or detect_structure_type(last_bot_hint)
        h_service, h_type, _h_near = _slots_from_user_history(history)
        service = service or h_service
        structure_type = structure_type or h_type
        is_service_list_query = bool(service and not location and not named_structure)

    use_radius = (
        not is_national
        and not is_service_list_query
        and has_real_gps
        and not location
    )
    near_ref = (user_lat, user_lon, MAX_RADIUS_KM) if use_radius else None

    # 6. GARDE-FOU MÉDICAL (source unique dans nlp_utils.py)
    if (
        is_diagnosis_request(question)
        or is_diagnosis_request(question_ap)
        or is_diagnosis_request(question_fr)
    ):
        answer = diagnosis_guardrail_response(
            location=location,
            lang=lang,
            has_gps=has_real_gps,
        )
        if "1515" not in answer and "15 15" not in answer:
            if lang == "wo":
                answer += (
                    "\n\nSu metti bi réyee walla su fekkee am na signes yu grave "
                    "(yéex a noyyi, deret ju bari, xel mu réer), woo ci saa si "
                    "**15 15 (SAMU)** walla **18 (Sapeurs-Pompiers)**."
                )
            else:
                answer += (
                    "\n\nEn cas de douleur intense ou de signe grave (difficulté à respirer, "
                    "saignement abondant, douleur à la poitrine, perte de connaissance), "
                    "appelez immédiatement le **15 15 (SAMU)** ou le **18 (Sapeurs-Pompiers)**."
                )

        if (not location and not has_real_gps) or mode == "llm_seul":
            return _chat_response(
                answer,
                lang=lang,
                scenario="garde_fou_medical",
                has_reliable_gps=has_real_gps,
            )

        graphdb_result = search_graphdb(
            location=location,
            limit=None,
            near=(near_ref if has_real_gps and not location else None),
        )
        raw_diag = sparql_to_structures(graphdb_result)

        if not raw_diag and location:
            raw_diag = sparql_to_structures(
                search_graphdb(
                    name_query=location,
                    limit=None,
                )
            )

        structures = enrich_structures_details(raw_diag)
        structures = _attach_distances(
            structures,
            ref_lat=user_lat if has_real_gps else None,
            ref_lon=user_lon if has_real_gps else None,
            sort_by_dist=has_real_gps,
        )
        structures = _filter_location_homonyms(structures, location, question_fr)
        structures = _deduplicate_structures(structures)
        structures = _filter_closed_and_far_outliers(structures, keep_closed=False)
        structures = _filter_reasonable_radius(
            structures,
            has_gps=has_real_gps,
            has_explicit_location=bool(location),
        )
        structures.sort(
            key=lambda s: (
                1 if _is_likely_closed_now(s.get("horaires")) else 0,
                _to_float(s.get("distance_km"))
                if _to_float(s.get("distance_km")) is not None
                else float("inf"),
            )
        )
        structures = structures[:3]

        if structures:
            nb_s = len(structures)
            if lang == "wo":
                suffix = (
                    "Wone naa ci suuf benn structure bu la gën a jege ngir nga gis doktoor."
                    if nb_s == 1
                    else f"Wone naa ci suuf **{nb_s} structures** yu la gën a jege ngir nga gis doktoor."
                )
            else:
                suffix = (
                    "La fiche d'une structure proche où consulter un professionnel s'affiche juste en dessous."
                    if nb_s == 1
                    else f"Les fiches de **{nb_s} structures** proches où consulter un professionnel s'affichent juste en dessous."
                )
            answer += "\n\n" + suffix

        _beautify_structures_labels(structures)

        return _chat_response(
            answer,
            lang=lang,
            scenario="garde_fou_medical",
            structures=structures,
            has_reliable_gps=has_real_gps,
        )

    # 7. MODE MODÈLE SEUL
    if mode == "llm_seul":
        answer = generate_ollama_response(
            question_fr,
            "Aucune information externe fournie (configuration modèle seul).",
            lang=lang,
            history=history,
        )
        return _chat_response(
            answer,
            lang=lang,
            scenario="llm_seul",
            has_reliable_gps=has_real_gps,
        )

    # 8. DEMANDE DE PROXIMITÉ OU D'ORIENTATION GÉNÉRIQUE SANS GPS NI LOCALITÉ
    if (
        (is_near_me or is_generic_health)
        and not service
        and not location
        and not programme
        and not structure_type
        and not has_real_gps
        and not is_national
    ):
        if lang == "wo":
            answer = (
                "Ban **commune** walla **quartier** nga nekk "
                "(melni : Thiaroye, Petit Mbao, Pikine, Médina...) "
                "ngir ma wone la structures publiques yi la gën a jege ?"
            )
        else:
            answer = (
                "Dans quelle **commune** ou quel **quartier** vous trouvez-vous "
                "(ex. : Thiaroye, Petit Mbao, Pikine, Médina) afin que je vous indique "
                "les structures publiques les plus proches ?"
            )
        return _chat_response(answer, lang=lang, scenario="clarification")

    # 9. TYPE DE STRUCTURE SANS LOCALISATION (les requêtes par service ne sont pas bloquées)
    if (
        not named_structure
        and not is_national
        and not service
        and structure_type
        and not location
        and not has_real_gps
    ):
        if lang == "wo":
            answer = (
                "Ak mbégte. Ngir ma wone la établissement bu la gën a jege, "
                "ban **commune** walla **région** nga nekk ?"
            )
        else:
            answer = (
                "Avec plaisir. Pour que je vous indique les établissements les plus adaptés, "
                "dans quelle **commune** ou **région** vous trouvez-vous ?"
            )
        return _chat_response(answer, lang=lang, scenario="clarification")

    # 10. RECHERCHE GRAPHDB (ne déclenche plus de recherche GPS sans intention santé)
    structures = []
    graphdb_count = 0
    is_unfiltered_national = is_national and not any([service, programme, structure_type])

    has_orientation_intent = any([
        service,
        programme,
        location,
        structure_type,
        named_structure,
        is_national,
        is_near_me,
        is_generic_health,
    ])

    if not has_orientation_intent and mode != "llm_seul":
        if lang == "wo":
            oos_answer = (
                "InfoSanté dafay dimbali nit ñi ngir gis structures de santé publiques ci Sénégal rekk. "
                "Bindal ab service, programme, commune walla quartier."
            )
        else:
            oos_answer = (
                "InfoSanté est dédié uniquement à l'orientation vers les structures et services "
                "du système de santé public sénégalais. Je ne peux pas répondre à cette demande — "
                "indiquez plutôt un service, un programme, un type d'établissement ou une commune."
            )
        return _chat_response(
            oos_answer,
            lang=lang,
            scenario="hors_perimetre",
            has_reliable_gps=has_real_gps,
        )

    should_search = has_orientation_intent

    if should_search:
        query_limit = UNFILTERED_NATIONAL_FETCH_LIMIT if is_unfiltered_national else None

        graphdb_result = search_graphdb(
            service_name=service,
            programme_name=programme,
            location=(None if (named_structure or is_national or is_service_list_query) else location),
            structure_type=structure_type,
            name_query=named_structure,
            limit=query_limit,
            near=(None if (named_structure or is_service_list_query) else near_ref),
        )
        raw_structures = sparql_to_structures(graphdb_result)

        if (
            not raw_structures
            and service in ("imagerie", "chirurgie", "laboratoire", "urgences")
            and location
        ):
            raw_structures = sparql_to_structures(
                search_graphdb(
                    programme_name=programme,
                    location=location,
                    structure_type=structure_type,
                    limit=None,
                )
            )

        if location and not named_structure and len(raw_structures) < 5:
            extra_structures = sparql_to_structures(
                search_graphdb(
                    service_name=service,
                    programme_name=programme,
                    structure_type=structure_type,
                    name_query=location,
                    limit=None,
                )
            )
            if (
                not extra_structures
                and not raw_structures
                and service in ("imagerie", "chirurgie", "laboratoire", "urgences")
            ):
                extra_structures = sparql_to_structures(
                    search_graphdb(
                        programme_name=programme,
                        structure_type=structure_type,
                        name_query=location,
                        limit=None,
                    )
                )
            if extra_structures:
                existing_ids = {s.get("id") for s in raw_structures}
                raw_structures.extend(
                    s for s in extra_structures if s.get("id") not in existing_ids
                )

        filtered_structures = [
            s for s in raw_structures if matches_structure_type(s, structure_type)
        ]
        structures = enrich_structures_details(filtered_structures)

        if location and not named_structure:
            structures = [s for s in structures if _matches_explicit_location(s, location)]

        if is_unfiltered_national:
            total_nat = _count_all_structures()
            graphdb_count = total_nat if total_nat > 0 else len(structures)
        else:
            graphdb_count = len(structures)

        if (
            service in ("imagerie", "chirurgie", "laboratoire", "urgences")
            and location
            and structures
            and not any(_structure_has_service(s, service) for s in structures)
        ):
            parent_dept = clean_text(structures[0].get("departement"))
            parent_reg = clean_text(structures[0].get("region"))
            for parent_location in (parent_dept, parent_reg):
                if not parent_location:
                    continue
                ref_res = search_graphdb(service_name=service, location=parent_location, limit=None)
                ref_structs = enrich_structures_details(sparql_to_structures(ref_res))
                if ref_structs:
                    existing_ids = {s.get("id") for s in structures}
                    structures.extend(
                        s for s in ref_structs if s.get("id") not in existing_ids
                    )
                    break

    # 11. CONTEXTE SÉMANTIQUE DE REPLI
    effective_question = (
        f"{question_fr} ({last_bot_hint})" if (last_bot_hint and asks_for_location) else question_fr
    )
    chroma_results = (
        get_chroma_context(effective_question)
        if mode == "hybride" and not structures
        else []
    )

    # 12. CONVERSION DES RÉSULTATS SÉMANTIQUES
    if not structures and chroma_results:
        semantic_structures = []
        for item in chroma_results:
            metadata = item.get("metadata", {}) or {}
            if metadata.get("type_entite") == "document_rag":
                continue
            meta_srv = metadata.get("services") or []
            if isinstance(meta_srv, str):
                meta_srv = [x.strip() for x in meta_srv.split(",") if x.strip()]
            doc_text = clean_text(item.get("document"))
            candidate = {
                "id": metadata.get("id", ""),
                "nom": metadata.get("nom", ""),
                "type": metadata.get("categorie", ""),
                "region": metadata.get("region", ""),
                "departement": metadata.get("departement", ""),
                "commune": metadata.get("commune", ""),
                "contact": metadata.get("telephone", "Non disponible"),
                "horaires": metadata.get("horaires", ""),
                "latitude": metadata.get("latitude"),
                "longitude": metadata.get("longitude"),
                "services": meta_srv,
                "programmes": [],
            }
            if not matches_structure_type(candidate, structure_type):
                continue
            if location and not _matches_explicit_location(candidate, location):
                continue
            if service and not (
                _structure_has_service(candidate, service)
                or service_matches_text(doc_text, service)
            ):
                continue
            semantic_structures.append(candidate)
        structures = semantic_structures

    # 13. AUCUNE STRUCTURE TROUVÉE
    if not structures and (not chroma_results or service):
        if service:
            srv_lbl = _beautify_label(service)
            zone_txt = f" dans la zone de **{location}**" if location else ""
            if lang == "wo":
                zone_wo = f" ci **{location}**" if location else ""
                answer = (
                    f"Gisuma structure publique bu am service **{srv_lbl}**{zone_wo} ci sama liste léegi. "
                    "Mën nga jéema wut beneen gox walla laaj centre de santé walla hôpital public (EPS)."
                )
            else:
                answer = (
                    f"Je n'ai trouvé aucune structure publique proposant le service "
                    f"**{srv_lbl}**{zone_txt} pour le moment. Vous pouvez préciser une autre "
                    "région ou vous renseigner auprès d'un centre de santé ou d'un hôpital public (EPS)."
                )
            scenario = "donnee_absente"
        elif has_real_gps and not location and not is_national:
            answer = (
                f"Je n'ai trouvé aucune structure de santé avec des coordonnées fiables "
                f"dans un rayon de {int(MAX_RADIUS_KM)} km autour de votre position GPS. "
                "Vous pouvez élargir votre recherche en indiquant votre commune ou votre quartier."
            )
            scenario = "aucune_structure_proche"
        elif lang == "wo":
            answer = (
                "Amaguma structure bu méngook loolu ci sama liste léegi. "
                "Mën nga dem seet district sanitaire bi la gën a jege walla waxal beneen commune."
            )
            scenario = "donnee_absente"
        else:
            answer = (
                "Je n'ai trouvé aucune structure correspondante pour cette recherche. "
                "Vous pouvez préciser une autre commune ou un autre quartier."
            )
            scenario = "donnee_absente"

        return _chat_response(
            answer,
            lang=lang,
            scenario=scenario,
            has_reliable_gps=has_real_gps,
            rag={"graphdb_count": 0, "semantic_count": 0},
        )

    # 14. CALCUL DES DISTANCES GPS (position actuelle réelle uniquement)
    ref_lat = user_lat if has_real_gps else None
    ref_lon = user_lon if has_real_gps else None
    structures = _attach_distances(
        structures,
        ref_lat=ref_lat,
        ref_lon=ref_lon,
        sort_by_dist=has_real_gps,
    )

    # 15. FILTRAGE FINAL & TRI PAR PROXIMITÉ
    if named_structure:
        structures = structures[:1]
    else:
        structures = _filter_location_homonyms(structures, location, question_fr)
        structures = _deduplicate_structures(structures)
        structures = _filter_closed_and_far_outliers(structures, keep_closed=False)
        structures = _filter_reasonable_radius(
            structures,
            has_gps=has_real_gps and use_radius,
            has_explicit_location=(
                bool(location) or is_national or is_service_list_query
            ),
        )
        structures = _prioritize_for_service(structures, service=service, location=location)
        if MAX_RETURNED_STRUCTURES is not None and not is_service_list_query:
            structures = structures[:MAX_RETURNED_STRUCTURES]

    # 16. AUCUNE STRUCTURE DANS LE RAYON GPS
    if use_radius and not structures:
        return _chat_response(
            (
                f"Je n'ai trouvé aucune structure de santé avec des coordonnées fiables "
                f"dans un rayon de {int(MAX_RADIUS_KM)} km autour de votre position GPS. "
                "Vous pouvez élargir votre recherche en indiquant une commune."
            ),
            lang=lang,
            scenario="aucune_structure_proche",
            has_reliable_gps=True,
            rag={"graphdb_count": graphdb_count, "semantic_count": len(chroma_results)},
        )

    # 17. LOCALITÉ DE RÉFÉRENCE
    if is_national or is_service_list_query or (use_radius and not location):
        detected_locality = None
    else:
        detected_locality = location

    # 18. CONSTRUCTION DU CONTEXTE RAG
    rag_context = build_rag_context(structures, chroma_results)
    if is_national:
        rag_context = (
            f"Périmètre : Sénégal entier ({_format_int_fr(graphdb_count)} structure(s) au total)\n"
            f"{rag_context}"
        )
    elif is_service_list_query:
        rag_context = (
            f"Service recherché : {_beautify_label(service)} (Sénégal entier, trié par proximité)\n"
            f"{rag_context}"
        )
    elif detected_locality:
        rag_context = f"Localisation de référence : {detected_locality}\n{rag_context}"

    if has_real_gps:
        rag_context += (
            "\nIMPORTANT : les distances éventuelles sont calculées à partir de coordonnées "
            f"GPS personnelles dont la précision est inférieure ou égale à {int(REAL_GPS_MAX_ACCURACY_M)} mètres. "
            "Ne modifie pas ces distances."
        )
    else:
        rag_context += (
            "\nIMPORTANT : aucune position GPS personnelle fiable n'est utilisée pour cette "
            "recherche. Ne donne aucune distance personnelle et ne prétends pas connaître "
            "la position exacte de l'utilisateur."
        )

    # 19. GÉNÉRATION DE LA RÉPONSE
    has_any_distance = any(bool(s.get("distance")) for s in structures)
    total_for_intro = graphdb_count if is_unfiltered_national else len(structures)
    if structures:
        fallback_answer = _render_answer(
            structures,
            lang,
            place=detected_locality,
            is_national=is_national,
            is_service_national=is_service_list_query,
            total_count=total_for_intro,
            has_distances=has_any_distance,
            has_explicit_location=bool(location),
            structure_type=structure_type,
            service=service,
            programme=programme,
            question=question_fr,
            used_radius=use_radius,
            radius_km=int(MAX_RADIUS_KM),
        )
        if USE_LLM_FOR_STRUCTURED:
            llm_answer = generate_ollama_response(
                effective_question, rag_context, lang=lang, history=history
            )
            if llm_answer and not llm_answer.startswith(
                ("⚠️", "Le service de formulation", "Je n'ai pas pu formuler")
            ):
                answer = llm_answer
            else:
                answer = fallback_answer
        else:
            answer = fallback_answer
    else:
        answer = generate_ollama_response(
            effective_question, rag_context, lang=lang, history=history
        )

    # Harmonisation et dédoublonnage des libellés sur les cartes renvoyées au frontend.
    _beautify_structures_labels(structures)

    # 20. RÉPONSE FINALE
    return _chat_response(
        answer,
        lang=lang,
        scenario="orientation",
        structures=structures,
        contexte=rag_context,
        has_reliable_gps=has_real_gps,
        rag={
            "graphdb_count": graphdb_count,
            "semantic_count": len(chroma_results),
            "translated": False,
        },
    )