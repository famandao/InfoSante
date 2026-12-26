import re
import unicodedata
import pandas as pd
from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, XSD

# 1. Charger le fichier CSV nettoyé (séparateur point-virgule)
CSV_FILE = "structures_sante_publiques_senegal_clean.csv"
df = pd.read_csv(CSV_FILE, sep=";")

def clean_uri(text):
    """Nettoie une chaîne (accents, espaces, caractères spéciaux) pour créer un URI valide."""
    text = str(text).strip()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text)
    return text.strip("_")

# 2. Initialiser le graphe RDF et les préfixes
g = Graph()
SANTE = Namespace("http://www.sante-info-senegal.sn/ontologie#")
g.bind("", SANTE)
g.bind("sante", SANTE)
g.bind("owl", OWL)
g.bind("rdf", RDF)
g.bind("rdfs", RDFS)
g.bind("xsd", XSD)

# Métadonnées de l'ontologie
onto_uri = Namespace("http://www.sante-info-senegal.sn/")[ "ontologie" ]
g.add((onto_uri, RDF.type, OWL.Ontology))
g.add((onto_uri, RDFS.label, Literal("Ontologie Santé Info Sénégal", lang="fr")))
g.add((onto_uri, RDFS.comment, Literal(
    "Ontologie décrivant l'offre de soins du système de santé public sénégalais (structures, services, programmes et découpage administratif).",
    lang="fr"
)))

# 3. Déclarer les Classes principales
classes_base = [
    ("StructureSante", "Structure de Santé"),
    ("ServiceSante", "Service de Santé"),
    ("ProgrammeSante", "Programme de Santé Publique"),
    ("ZoneGeographique", "Zone Géographique"),
]
for cls_id, label in classes_base:
    g.add((SANTE[cls_id], RDF.type, OWL.Class))
    g.add((SANTE[cls_id], RDFS.label, Literal(label, lang="fr")))

# Sous-classes (Structures et Découpage administratif)
sub_classes = [
    ("CaseSante", "StructureSante", "Case de santé"),
    ("PosteSante", "StructureSante", "Poste de santé"),
    ("CentreSante", "StructureSante", "Centre de santé"),
    ("Hopital", "StructureSante", "Hôpital"),
    ("HopitalEPS1", "Hopital", "Hôpital (EPS 1)"),
    ("HopitalEPS2", "Hopital", "Hôpital Régional / EPS 2"),
    ("HopitalEPS3", "Hopital", "CHU / Hôpital National (EPS 3)"),
    ("HopitalMilitaire", "Hopital", "Hôpital Militaire"),
    ("Region", "ZoneGeographique", "Région"),
    ("Departement", "ZoneGeographique", "Département"),
    ("Commune", "ZoneGeographique", "Commune"),
]
for sub_id, parent_id, label in sub_classes:
    g.add((SANTE[sub_id], RDF.type, OWL.Class))
    g.add((SANTE[sub_id], RDFS.subClassOf, SANTE[parent_id]))
    g.add((SANTE[sub_id], RDFS.label, Literal(label, lang="fr")))

# 4. Déclarer les Propriétés d'Objet (Relations)
obj_props = [
    ("estSitueeDans", "StructureSante", "Commune"),
    ("faitPartieDeDepartement", "Commune", "Departement"),
    ("faitPartieDeRegion", "Departement", "Region"),
    ("offreService", "StructureSante", "ServiceSante"),
    ("participeA", "StructureSante", "ProgrammeSante"),
]
for prop_id, dom, rng in obj_props:
    g.add((SANTE[prop_id], RDF.type, OWL.ObjectProperty))
    g.add((SANTE[prop_id], RDFS.domain, SANTE[dom]))
    g.add((SANTE[prop_id], RDFS.range, SANTE[rng]))

# 5. Déclarer les Propriétés de Données (Attributs)
data_props = [
    ("idStructure", "StructureSante", XSD.string),
    ("nomStructure", "StructureSante", XSD.string),
    ("categorieOfficielle", "StructureSante", XSD.string),
    ("telephone", "StructureSante", XSD.string),
    ("horaires", "StructureSante", XSD.string),
    ("latitude", "StructureSante", XSD.float),
    ("longitude", "StructureSante", XSD.float),
    ("descriptionProgramme", "ProgrammeSante", XSD.string),
]
for prop_id, dom, rng in data_props:
    g.add((SANTE[prop_id], RDF.type, OWL.DatatypeProperty))
    g.add((SANTE[prop_id], RDFS.domain, SANTE[dom]))
    g.add((SANTE[prop_id], RDFS.range, rng))

# Dictionnaires de correspondance et descriptions des programmes
type_mapping = {
    "Case de santé": "CaseSante",
    "Poste de santé": "PosteSante",
    "Centre de santé": "CentreSante",
    "Hôpital / EPS1": "HopitalEPS1",
    "Hôpital Régional / EPS2": "HopitalEPS2",
    "Hôpital / EPS2": "HopitalEPS2",
    "CHU / EPS3": "HopitalEPS3",
    "Hôpital National / EPS3": "HopitalEPS3",
    "Hôpital Militaire": "HopitalMilitaire",
}

prog_descriptions = {
    "CMU": "Couverture Maladie Universelle : dispositif national d'assurance maladie visant à faciliter l'accès aux soins de santé pour tous les citoyens.",
    "PECADOM": "Prise en Charge à Domicile du paludisme : programme communautaire de diagnostic et de traitement rapide du paludisme au niveau local.",
    "PEV": "Programme Élargi de Vaccination : programme national de vaccination gratuite des enfants et des femmes enceintes contre les maladies évitables.",
    "PNLP_Paludisme": "Programme National de Lutte contre le Paludisme : prévention, dépistage et traitement gratuit du paludisme dans les structures publiques.",
    "PNT_Tuberculose": "Programme National de Lutte contre la Tuberculose : dépistage et traitement gratuit de la tuberculose.",
    "Plan_Sesame": "Plan Sésame : programme national de prise en charge médicale gratuite pour les personnes âgées de 60 ans et plus.",
}

# 6. Peupler les individus depuis le CSV
for _, row in df.iterrows():
    sid = clean_uri(row["id"])
    struct_uri = SANTE[sid]
    stype_raw = str(row["type_structure"]).strip()
    stype_cls = type_mapping.get(stype_raw, "StructureSante")
    nom = str(row["nom"]).strip()
    horaires = str(row["horaires"]).strip()

    g.add((struct_uri, RDF.type, SANTE[stype_cls]))
    g.add((struct_uri, SANTE.idStructure, Literal(str(row["id"]).strip(), datatype=XSD.string)))
    g.add((struct_uri, SANTE.nomStructure, Literal(nom, lang="fr")))
    g.add((struct_uri, RDFS.label, Literal(nom, lang="fr")))
    g.add((struct_uri, SANTE.categorieOfficielle, Literal(stype_raw, lang="fr")))
    g.add((struct_uri, SANTE.horaires, Literal(horaires, lang="fr")))

    # Téléphone (si disponible)
    if pd.notna(row["telephone"]) and str(row["telephone"]).strip():
        g.add((struct_uri, SANTE.telephone, Literal(str(row["telephone"]).strip(), datatype=XSD.string)))

    # Coordonnées GPS
    if pd.notna(row["latitude"]) and pd.notna(row["longitude"]):
        lat = float(str(row["latitude"]).replace(",", "."))
        lon = float(str(row["longitude"]).replace(",", "."))
        g.add((struct_uri, SANTE.latitude, Literal(lat, datatype=XSD.float)))
        g.add((struct_uri, SANTE.longitude, Literal(lon, datatype=XSD.float)))

    # Hiérarchie géographique : Commune -> Département -> Région
    reg_name = str(row["region"]).strip()
    dep_name = str(row["departement"]).strip()
    com_name = str(row["commune"]).strip()

    reg_uri = SANTE[f"Reg_{clean_uri(reg_name)}"]
    dep_uri = SANTE[f"Dep_{clean_uri(dep_name)}"]
    com_uri = SANTE[f"Com_{clean_uri(com_name)}_{clean_uri(dep_name)}"]

    g.add((reg_uri, RDF.type, SANTE.Region))
    g.add((reg_uri, RDFS.label, Literal(reg_name, lang="fr")))

    g.add((dep_uri, RDF.type, SANTE.Departement))
    g.add((dep_uri, RDFS.label, Literal(dep_name, lang="fr")))
    g.add((dep_uri, SANTE.faitPartieDeRegion, reg_uri))

    g.add((com_uri, RDF.type, SANTE.Commune))
    g.add((com_uri, RDFS.label, Literal(com_name, lang="fr")))
    g.add((com_uri, SANTE.faitPartieDeDepartement, dep_uri))

    g.add((struct_uri, SANTE.estSitueeDans, com_uri))

    # Services de santé (séparés par |)
    if pd.notna(row["services"]) and str(row["services"]).strip():
        for srv in str(row["services"]).split("|"):
            srv_raw = srv.strip()
            if srv_raw:
                srv_uri = SANTE[f"Srv_{clean_uri(srv_raw)}"]
                g.add((srv_uri, RDF.type, SANTE.ServiceSante))
                g.add((srv_uri, RDFS.label, Literal(srv_raw.replace("_", " "), lang="fr")))
                g.add((struct_uri, SANTE.offreService, srv_uri))

    # Programmes de santé publique (séparés par |)
    if pd.notna(row["programmes"]) and str(row["programmes"]).strip():
        for prog in str(row["programmes"]).split("|"):
            prog_raw = prog.strip()
            if prog_raw:
                prog_uri = SANTE[f"Prog_{clean_uri(prog_raw)}"]
                g.add((prog_uri, RDF.type, SANTE.ProgrammeSante))
                g.add((prog_uri, RDFS.label, Literal(prog_raw.replace("_", " "), lang="fr")))
                if prog_raw in prog_descriptions:
                    g.add((prog_uri, SANTE.descriptionProgramme, Literal(prog_descriptions[prog_raw], lang="fr")))
                g.add((struct_uri, SANTE.participeA, prog_uri))

# 7. Sauvegarder le fichier Turtle (.ttl)
OUTPUT_TTL = "ontologie_sante.ttl"
g.serialize(destination=OUTPUT_TTL, format="turtle")
print(f"Succès ! {len(g)} triplets RDF enregistrés dans '{OUTPUT_TTL}'.")