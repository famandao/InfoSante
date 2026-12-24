import os
from dotenv import load_dotenv

load_dotenv()

GRAPHDB_URL = os.getenv("GRAPHDB_URL", "http://localhost:7200")
GRAPHDB_REPOSITORY = os.getenv("GRAPHDB_REPOSITORY", "SENEGAL_SANTE")

GRAPHDB_ENDPOINT = f"{GRAPHDB_URL}/repositories/{GRAPHDB_REPOSITORY}"
GRAPHDB_UPDATE_ENDPOINT = f"{GRAPHDB_URL}/repositories/{GRAPHDB_REPOSITORY}/statements"
ONTOLOGY = "http://www.sante-info-senegal.sn/ontologie#"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate").strip()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "ministral-3:3b").strip()

EMERGENCY_KEYWORDS = [
    "douleur a la poitrine", "mal a la poitrine", "douleur thoracique",
    "douleur tres forte a la poitrine", "bras gauche",
    "mal a respirer", "difficile a respirer", "ne respire plus", "ne respire presque plus", "etouffe",
    "inconscient", "perte de connaissance", "evanoui", "s'evanouir", "evanouir", "coma",
    "hemorragie", "saigne beaucoup", "saigne abondamment", "perd beaucoup de sang", "perte de sang",
    "avc", "convulsion", "arret cardiaque",
    "accident grave", "grave accident", "accident de moto", "accident de la route",
]

DIAGNOSIS_KEYWORDS = [
    "quel medicament", "quels medicaments", "ordonnance", "prescrire",
    "est-ce que j'ai", "c'est le paludisme", "c est le paludisme",
    "quel traitement", "que dois-je prendre", "posologie", "comprime",
    "quelle pommade", "pommade", "sirop", "antibiotique",
    "j'ai de la fievre", "j ai de la fievre", "frissons", "vomissement",
    "mal au ventre", "maux de tete", "diarrhee", "toux", "boutons rouges",
    "recette", "thieboudienne", "meteo", "football",
]

SERVICE_KEYWORDS = {
    "vaccination": ["vaccination", "vaccin", "vacciner", "pev", "immunisation"],
    "maternite": ["maternite", "accouchement", "grossesse", "prenatal", "cpn"],
    "pediatrie": ["pediatrie", "enfant", "enfants", "nourrisson"],
    "urgences": ["urgence", "urgences", "urgent"],
    "cardiologie": ["cardiologie", "coeur", "tension"],
    "gynecologie": ["gynecologie", "femme"],
    "chirurgie": ["chirurgie", "operation", "bloc"],
    "laboratoire": ["laboratoire", "analyse", "analyses", "examen", "prise de sang"],
    "imagerie": ["imagerie", "radio", "radiologie", "scanner", "irm", "echographie"],
    "pharmacie": ["pharmacie", "medicament"],
    "consultation": ["consultation", "consultations", "medecin", "soins"],
    "nutrition": ["nutrition", "malnutrition", "alimentaire"],
    "dialyse": ["dialyse", "rein", "nephrologie"],
    "ophtalmologie": ["ophtalmologie", "yeux", "vue"],
    "dentaire": ["dentaire", "dent", "dentiste"],
}

SERVICE_GRAPHDB_NAMES = {
    "vaccination": "Vaccination",
    "maternite": "Maternité",
    "pediatrie": "Pédiatrie",
    "urgences": "Urgences",
    "cardiologie": "Cardiologie",
    "gynecologie": "Gynécologie",
    "chirurgie": "Chirurgie",
    "laboratoire": "Laboratoire",
    "imagerie": "Imagerie Médicale",
    "pharmacie": "Pharmacie",
    "consultation": "Consultation",
    "nutrition": "Nutrition",
    "dialyse": "Dialyse",
    "ophtalmologie": "Ophtalmologie",
    "dentaire": "Soins dentaires",
}

PROGRAMME_KEYWORDS = {
    "CMU": ["cmu", "couverture maladie universelle"],
    "PEV": ["pev", "programme elargi de vaccination"],
    "Plan Sésame": ["sesame", "plan sesame", "personnes agees"],
    "PNLP": ["pnlp", "paludisme", "pecadom"],
    "PNT": ["pnt", "tuberculose"],
}

STRUCTURE_TYPES = {
    "hopitaux nationaux": "HopitalEPS3",
    "hopital national": "HopitalEPS3",
    "eps3": "HopitalEPS3",
    "hopitaux regionaux": "HopitalEPS2",
    "hopital regional": "HopitalEPS2",
    "eps2": "HopitalEPS2",
    "hopitaux departementaux": "HopitalEPS1",
    "hopital departemental": "HopitalEPS1",
    "eps1": "HopitalEPS1",
    "hopitaux militaires": "HopitalMilitaire",
    "hopital militaire": "HopitalMilitaire",
    "chu": "HopitalEPS3",
    "hopitaux": "Hopital",
    "hopital": "Hopital",
    "centres de sante": "CentreSante",
    "centre de sante": "CentreSante",
    "postes de sante": "PosteSante",
    "poste de sante": "PosteSante",
    "cases de sante": "CaseSante",
    "case de sante": "CaseSante",
}

TYPE_CATEGORY_PATTERNS = {
    "Hopital": ["hopital", "eps", "chu"],
    "HopitalEPS1": ["eps1", "hopital departemental", "hopital"],
    "HopitalEPS2": ["eps2", "hopital regional", "hopital"],
    "HopitalEPS3": ["eps3", "hopital national", "chu", "hopital"],
    "HopitalMilitaire": ["militaire", "hopital"],
    "CentreSante": ["centre de sante"],
    "PosteSante": ["poste de sante"],
    "CaseSante": ["case de sante"],
}

ALLOWED_STRUCTURE_TYPES = set(TYPE_CATEGORY_PATTERNS.keys())

LOCATIONS = {
    "dakar": "Dakar", "pikine": "Pikine", "guediawaye": "Guédiawaye",
    "rufisque": "Rufisque", "keur massar": "Keur Massar",
    "thies": "Thiès", "mbour": "Mbour", "tivaouane": "Tivaouane",
    "saint louis": "Saint-Louis", "saint-louis": "Saint-Louis", "richard toll": "Richard-Toll",
    "diourbel": "Diourbel", "touba": "Touba", "mbacke": "Mbacké", "bambey": "Bambey",
    "kaolack": "Kaolack", "nioro": "Nioro du Rip", "guinguineo": "Guinguinéo",
    "fatick": "Fatick", "foundiougne": "Foundiougne", "gossas": "Gossas",
    "kolda": "Kolda", "velingara": "Vélingara", "medina yoro foulah": "Médina Yoro Foulah",
    "louga": "Louga", "kebemer": "Kébémer", "linguere": "Linguère",
    "matam": "Matam", "kanel": "Kanel", "ranerou": "Ranérou",
    "sedhiou": "Sédhiou", "bounkiling": "Bounkiling", "goudomp": "Goudomp",
    "tambacounda": "Tambacounda", "bakel": "Bakel", "koumpentoum": "Koumpentoum",
    "kedougou": "Kédougou", "salemata": "Salémata", "saraya": "Saraya",
    "ziguinchor": "Ziguinchor", "bignona": "Bignona", "oussouye": "Oussouye",
    "kaffrine": "Kaffrine", "birkelane": "Birkelane", "koungheul": "Koungheul",
}