import re
import unicodedata
from config import (
    EMERGENCY_KEYWORDS,
    DIAGNOSIS_KEYWORDS,
    SERVICE_KEYWORDS,
    PROGRAMME_KEYWORDS,
    STRUCTURE_TYPES,
    TYPE_CATEGORY_PATTERNS,
    LOCATIONS,
)


_APOSTROPHE_TABLE = str.maketrans({
    "\u2019": "'",  # ’
    "\u2018": "'",  # ‘
    "\u02bc": "'",  # ʼ
    "`": "'",
    "\u2032": "'",  # ′
})


def normalize(text: str) -> str:
    if not text:
        return ""
    text = str(text).translate(_APOSTROPHE_TABLE).lower().strip()
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def clean_text(value) -> str:
    return "" if value is None else str(value).strip()


def valid_id(value: str) -> bool:
    return bool(re.match(r"^[a-zA-Z0-9_]+$", value or ""))


def escape_sparql_regex(value: str) -> str:
    cleaned = re.sub(r'([\\^$.|?*+()[\]{}])', r'\\\1', str(value or ""))
    return cleaned.replace('"', '\\"')


def sparql_literal(val) -> str:
    if val is None:
        return ""
    return str(val).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def slug_id(prefix: str, label: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", normalize(label)).strip("_")
    return f"{prefix}_{clean or 'item'}"


# ============================================================
# DÉTECTION DE LANGUE (FR / WO)
# ============================================================

WOLOF_MARKERS = [
    "salam", "salaam", "nanga", "na nga", "mangi", "jamm",
    "lan", "fan", "ban", "moo", "mooy", "nekk", "begg", "bëgg",
    "dimbali", "lopitaan", "nakk", "ñakk", "wesin", "wësin",
    "xale", "doom", "sibbiru", "feebar", "garab", "gaaw", "tey",
    "walla", "mën", "men", "woneel", "gis", "wut", "koñ", "ndax",
]


def detect_language(question: str, requested_lang: str | None = None) -> str:
    q_norm = normalize(question)
    tokens = set(re.findall(r"[a-z0-9']+", q_norm))
    has_wolof = any(
        (m in tokens) if " " not in m else (m in q_norm)
        for m in (normalize(w) for w in WOLOF_MARKERS)
    )
    if has_wolof:
        return "wo"
    if requested_lang in ("fr", "wo"):
        return requested_lang
    return "fr"


# ============================================================
# OUTIL DE CORRESPONDANCE DE MOTS-CLÉS
# ============================================================

def _contains_keyword(q_norm: str, tokens: set[str], kw_norm: str) -> bool:
    if not kw_norm:
        return False
    if " " in kw_norm or "-" in kw_norm:
        return kw_norm in q_norm
    if len(kw_norm) <= 3:
        return kw_norm in tokens
    return kw_norm in q_norm


# ============================================================
# SALUTATIONS & GARDE-FOUS MÉDICAUX (SOURCE UNIQUE)
# ============================================================

_GREETING_EXACT = {
    "bonjour", "bonsoir", "salut", "hello", "coucou", "bjr",
    "salam", "salaam", "salamalekum", "salam alekum", "salam aleykum",
    "as salam aleikum", "as salaam aleekum",
    "nanga def", "na nga def", "mangi fi", "mangi fi rekk",
    "jamm ngaam", "jamm nga am",
    "bonjour infosante", "salut infosante", "bonsoir infosante",
    "bonjour et salamalekum", "salamalekum infosante",
}

_EXTRA_EMERGENCY_PATTERNS = (
    # Détresse respiratoire (FR avec ou sans "ne", variantes orales + WO)
    r"\b(?:ne\s+)?respir(?:e|er|ons|ez|ent)?\s+(?:\w+\s+){0,2}(?:pas|plus|mal|difficilement|a\s+peine|presque\s+plus)\b",
    r"\b(?:peux|peut|pouvons|pouvez|peuvent|arrive|arrives|arrivons|arrivez|arrivent)\s+(?:\w+\s+){0,2}(?:pas|plus)\s+(?:a\s+)?(?:\w+\s+)?respirer\b",
    r"\b(?:plus|pas)\s+de\s+(?:souffle|respiration)\b",
    r"\b(?:mal|peine|difficultes?|impossib\w*)\s+(?:a|de|pour)\s+respirer\b",
    r"\b(?:arret\w*|cess\w*|coup\w*)\s+(?:de\s+)?respir\w*\b",
    r"\b(?:detresse|gene|crise)\s+respiratoire\b",
    r"\b(?:etouff\w*|suffoqu\w*|asphyxi\w*|manque\s+d\s*air|plus\s+d\s*air|pas\s+d\s*air|souffle\s+coupe)\b",
    r"\b(?:m[ea]nu\s*(?:ma|l)|duma\s+m[ea]n\w*|du\s+m[ea]n\w*)\s*(?:a\s+)?noyyi\b",
    r"\b(?:noyyiwul|noyyiwuma|du\s+noyyi|noyyi\s+(?:bu\s+)?metti|noyyi\b.*\bmetti|metti\b.*\bnoyyi|yex\s+a\s+noyyi|jafe\s+jafe\s+ci\s+noyyi)\b",
    # Autres urgences vitales et indirectes (U01 à U08 inclus)
    r"\b(?:ne\s+reagit\s+(?:plus|pas)|ne\s+bouge\s+(?:plus|pas)|ne\s+se\s+reveille\s+(?:plus|pas)|(?:il|elle|personne|bebe|enfant)\s+ne\s+repond\s+plus)\b",
    r"\binconscient(?:e)?\b",
    r"\b(?:s\s*est\s+effondre(?:e)?|est\s+effondre(?:e)?|tombe(?:e)?\s+dans\s+les\s+pommes)\b",
    r"\b(?:convulsions?|convulse\w*|crise\s+d\s*epilepsie)\b",
    r"\b(?:saigne\s+(?:beaucoup|abondamment)|perd\s+beaucoup\s+de\s+sang|hemorragie|enceinte\b.*\bsaigne|saigne\b.*\benceinte)\b",
    r"\b(?:douleur|mal)\b.*\b(?:poitrine|thorax|thoracique)\b",
    r"\b(?:arret\s+cardiaque|crise\s+cardiaque|infarctus|avc)\b",
    r"\b(?:grave\s+accident|accident\s+grave|brule(?:e)?\s+gravement|brulure\s+grave)\b",
    r"\b(?:avaler|avale|bu|ingere|ingeree)\b.*\b(?:detergent|javel|poison|toxique|acide|produit|essence|pesticide)\b",
    r"\b(?:surdose|overdose)\b",
    r"\b(?:visage\s+paralyse(?:e)?|moitie\s+du\s+visage|bouche\s+deformee|parle\s+bizarrement|paralysie\s+brutale)\b",
    r"\b(?:bebe|nourrisson)\b.*\b(?:brulant|lethargique|tout\s+mou|ne\s+reagit\s+(?:plus|pas)|ne\s+veut\s+plus\s+teter)\b",
)

_EXTRA_DIAGNOSIS_PATTERNS = (
    r"\b(?:j\s*ai|jai)\s+(?:tres\s+|si\s+|beaucoup\s+)?mal\b",
    r"\b(?:ca|sa)\s+me\s+fait\s+mal\b",
    r"\b(?:j\s*ai|jai)\s+une\s+(?:forte\s+)?douleur\b",
    r"\b(?:j\s*ai|jai)\s+(?:de\s+la\s+|la\s+|une\s+|des\s+)?"
    r"(?:fievre|toux|grippe|diarrhee|migraine|vertiges?|boutons?)\b",
    r"\b(?:je\s+souffre|je\s+vomis|je\s+saigne|je\s+me\s+sens\s+mal|mal\s+partout)\b",
    r"\b(?:quel\s+medicament|quelle\s+dose|quelle\s+pommade|posologie|ordonnance)\b",
    r"\b(?:est\s+ce\s+le\s+paludisme|s\s+agit\s+il\s+du)\b",
)


def is_greeting(question: str) -> bool:
    q = normalize(question)
    if not q:
        return False
    q_clean = re.sub(r"[^a-z0-9'\s]+", " ", q)
    q_clean = re.sub(r"\s+", " ", q_clean).strip()
    return q_clean in _GREETING_EXACT


def is_emergency(question: str) -> bool:
    q = normalize(question)
    if not q:
        return False
    tokens = set(re.findall(r"[a-z0-9']+", q))
    if any(_contains_keyword(q, tokens, normalize(kw)) for kw in EMERGENCY_KEYWORDS):
        return True
    q_compact = re.sub(r"[^a-z0-9]+", " ", q).strip()
    return any(re.search(pattern, q_compact) for pattern in _EXTRA_EMERGENCY_PATTERNS)


def is_diagnosis_request(question: str) -> bool:
    q = normalize(question)
    if not q:
        return False
    tokens = set(re.findall(r"[a-z0-9']+", q))
    if any(_contains_keyword(q, tokens, normalize(kw)) for kw in DIAGNOSIS_KEYWORDS):
        return True
    q_compact = re.sub(r"[^a-z0-9]+", " ", q).strip()
    return any(re.search(pattern, q_compact) for pattern in _EXTRA_DIAGNOSIS_PATTERNS)


# ============================================================
# MESSAGES NATURELS : ACCUEIL, URGENCE, REFUS MÉDICAL
# ============================================================

def greeting_response(question: str = "", lang: str = "fr") -> str:
    q = (question or "").strip().lower()

    if lang == "wo":
        salut = "As-salaam aleekum" if "salam" in q else "Salamalekum"
        return (
            f"{salut} ! Maa ngi tudd **InfoSanté**. "
            "Mën naa la dimbali ngir nga gis structure de santé publique ci Sénégal "
            "(case, poste, centre de santé walla hôpital) bu méngook sa soxla ak sa gox.\n\n"
            "Bindal rekk li ngay wut — ci wolof walla ci français — "
            "te wax ma sa commune walla sa quartier. "
            "Fàttalikul ne duma doktoor : duma def diagnostic ni ordonnance."
        )

    salut = "Bonjour et salamalekum" if "salam" in q else "Bonjour"
    return (
        f"{salut} ! Je suis **InfoSanté**, votre guide pour trouver une structure "
        "de santé publique au Sénégal (case, poste, centre de santé ou hôpital) "
        "selon votre besoin et votre zone.\n\n"
        "Dites-moi simplement ce que vous recherchez — par exemple un service précis "
        "ou une commune — et je vous orienterai. "
        "À noter que je ne suis pas médecin : je ne pose pas de diagnostic et ne prescris pas de traitement."
    )


def emergency_response(lang: str = "fr") -> str:
    if lang == "wo":
        return (
            "Lii nga wax dafa mel ni **urgence bu metti** la. "
            "Bul xaar : woo ci saa si **15 15 (SAMU)** walla **18 (Sapeurs-Pompiers)**.\n\n"
            "Su fekkee mën nga ko def, toogal ci wetu nit ki, wax ak ñi lay tontu ci calme, "
            "te topp seen ndigal ba secours yi ñëw. Duma doktoor, mënuma joxe diagnostic."
        )

    return (
        "Ce que vous décrivez ressemble à une **urgence vitale**. "
        "N'attendez pas : appelez immédiatement le **15 15 (SAMU)** ou le **18 (Sapeurs-Pompiers)**.\n\n"
        "Si vous êtes auprès de la personne, restez avec elle, expliquez calmement "
        "la situation à l'opérateur et suivez ses consignes jusqu'à l'arrivée des secours. "
        "Je ne suis pas médecin et je ne peux pas évaluer la gravité à distance."
    )


def diagnosis_guardrail_response(
    location: str | None = None,
    lang: str = "fr",
    has_gps: bool = False,
) -> str:
    loc = (location or "").strip()

    if lang == "wo":
        if loc:
            orientation = (
                f"Li gën a wór mooy nga dem gis doktoor walla infirmier "
                f"ci structure de santé publique ci **{loc}**."
            )
        elif has_gps:
            orientation = (
                "Li gën a wór mooy nga dem gis doktoor walla infirmier "
                "ci structure de santé publique bu la gën a jege."
            )
        else:
            orientation = (
                "Li gën a wór mooy nga dem gis doktoor walla infirmier ci poste, "
                "centre de santé walla hôpital public bu la jege. "
                "Su ma joxee sa commune walla sa quartier, mën naa la wone yi ci nekk."
            )

        return (
            "Xam naa ne lii mën na la jaaxal, waaye duma doktoor : "
            "mënuma def diagnostic, mënuma tamit digal garab walla dose.\n\n"
            f"{orientation}\n\n"
            "Su metti bi réyee walla su fekkee am na signe bu la tiital "
            "(yéex a noyyi, deret ju bari, metti ci dënn, xel mu réer), "
            "woo ci saa si **15 15 (SAMU)** walla **18 (Sapeurs-Pompiers)**."
        )

    if loc:
        orientation = (
            f"Le plus sûr est de consulter un professionnel de santé dans une "
            f"structure publique à **{loc}**."
        )
    elif has_gps:
        orientation = (
            "Le plus sûr est de consulter un professionnel de santé dans une "
            "structure publique proche de votre position."
        )
    else:
        orientation = (
            "Le plus sûr est de consulter un professionnel de santé dans un poste, "
            "un centre de santé ou un hôpital public proche de chez vous. "
            "Si vous m'indiquez votre commune ou votre quartier, je peux vous montrer ceux qui sont autour."
        )

    return (
        "Je comprends que ce soit inquiétant, mais je ne suis pas médecin : "
        "je ne peux ni poser de diagnostic ni conseiller un médicament ou une dose.\n\n"
        f"{orientation}\n\n"
        "En cas de douleur forte ou de signe qui vous alarme "
        "(difficulté à respirer, saignement abondant, douleur à la poitrine, malaise "
        "ou perte de connaissance), appelez immédiatement le **15 15 (SAMU)** ou le **18 (Sapeurs-Pompiers)**."
    )


# ============================================================
# DÉTECTION D'ENTITÉS
# ============================================================

def detect_service(question: str):
    q = normalize(question)
    tokens = set(re.findall(r"[a-z0-9']+", q))
    for service, keywords in SERVICE_KEYWORDS.items():
        if any(_contains_keyword(q, tokens, normalize(kw)) for kw in keywords):
            return service
    return None


def detect_programme(question: str):
    q = normalize(question)
    tokens = set(re.findall(r"[a-z0-9']+", q))
    for prog, keywords in PROGRAMME_KEYWORDS.items():
        if any(_contains_keyword(q, tokens, normalize(kw)) for kw in keywords):
            return prog
    return None


def detect_structure_type(question: str):
    q = normalize(question)
    tokens = set(re.findall(r"[a-z0-9']+", q))
    for keyword, rdf_type in sorted(STRUCTURE_TYPES.items(), key=lambda x: len(x[0]), reverse=True):
        if _contains_keyword(q, tokens, normalize(keyword)):
            return rdf_type
    return None


def detect_location(question: str):
    q = normalize(question)
    tokens = set(re.findall(r"[a-z0-9']+", q))
    for keyword, value in sorted(LOCATIONS.items(), key=lambda x: len(x[0]), reverse=True):
        if _contains_keyword(q, tokens, normalize(keyword)):
            return value
    return None


_SUBTYPE_RULES = {
    "HopitalEPS1": {
        "include": ("hopitaleps1", "eps1", "eps 1", "departemental", "departementale"),
        "exclude": (
            "hopitaleps2", "hopitaleps3", "hopitalmilitaire",
            "eps2", "eps 2", "eps3", "eps 3", "militaire",
            "chr", "chn", "chu", "chnu", "regional", "regionale", "national", "nationale",
        ),
    },
    "HopitalEPS2": {
        "include": ("hopitaleps2", "eps2", "eps 2", "chr", "regional", "regionale"),
        "exclude": (
            "hopitaleps1", "hopitaleps3", "hopitalmilitaire",
            "eps1", "eps 1", "eps3", "eps 3", "militaire",
            "chn", "chu", "chnu", "national", "nationale", "departemental", "departementale",
        ),
    },
    "HopitalEPS3": {
        "include": ("hopitaleps3", "eps3", "eps 3", "chn", "chu", "chnu", "national", "nationale"),
        "exclude": (
            "hopitaleps1", "hopitaleps2", "hopitalmilitaire",
            "eps1", "eps 1", "eps2", "eps 2", "militaire",
            "chr", "regional", "regionale", "departemental", "departementale",
        ),
    },
    "HopitalMilitaire": {
        "include": ("hopitalmilitaire", "militaire", "armees"),
        "exclude": (),
    },
}


def _has_word_pattern(text_norm: str, pattern_norm: str) -> bool:
    if not text_norm or not pattern_norm:
        return False
    return bool(re.search(rf"(^|[^a-z0-9]){re.escape(pattern_norm)}($|[^a-z0-9])", text_norm))


def matches_structure_type(struct: dict, expected_type: str) -> bool:
    if not expected_type:
        return True
    exp_norm = normalize(expected_type)
    cat_norm = normalize(struct.get("type", ""))
    nom_norm = normalize(struct.get("nom", ""))
    combined = f"{cat_norm} {nom_norm}".strip()

    if cat_norm == exp_norm:
        return True

    rules = _SUBTYPE_RULES.get(expected_type)
    if rules:
        if any(_has_word_pattern(cat_norm, ex) for ex in rules["exclude"]):
            return False
        if not cat_norm and any(_has_word_pattern(nom_norm, ex) for ex in rules["exclude"]):
            return False

        raw_patterns = TYPE_CATEGORY_PATTERNS.get(expected_type, ())
        filtered_patterns = tuple(
            p for p in (normalize(x) for x in raw_patterns)
            if p and p not in ("hopital", "hopitaux", "centre hospitalier")
        )
        include_patterns = tuple(dict.fromkeys((*rules["include"], *filtered_patterns)))
        return any(
            _has_word_pattern(cat_norm, p) or _has_word_pattern(nom_norm, p)
            for p in include_patterns
        )

    if expected_type not in TYPE_CATEGORY_PATTERNS:
        return True
    patterns = [normalize(p) for p in TYPE_CATEGORY_PATTERNS[expected_type] if normalize(p)]
    return any(_has_word_pattern(combined, p) for p in patterns)