import math
import uuid
import sqlite3
from typing import Optional
from urllib.parse import urlparse

import requests
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from auth import (
    ALL_ROLES,
    ROLE_ADMIN,
    ROLE_ONTOLOGY_MANAGER,
    ROLE_READER,
    ROLE_SUPER_ADMIN,
    connect_database,
    create_user,
    hash_password,
    normalize_email,
    require_roles,
)
from config import ALLOWED_STRUCTURE_TYPES, OLLAMA_URL, ONTOLOGY
from nlp_utils import clean_text, valid_id, sparql_literal, slug_id
from graph_rag import (
    execute_sparql,
    execute_sparql_update,
    search_graphdb,
    sparql_to_structures,
    enrich_structures_details,
)
from rag import (
    lister_documents_rag,
    ajouter_document_rag,
    supprimer_document_rag,
)
from routers.chat_router import get_stats, invalidate_services_cache

router = APIRouter(prefix="/admin", tags=["Administration"])

READ_ROLES = (ROLE_SUPER_ADMIN, ROLE_ADMIN, ROLE_ONTOLOGY_MANAGER, ROLE_READER)
DATA_WRITER_ROLES = (ROLE_SUPER_ADMIN, ROLE_ADMIN)
DOCUMENT_WRITER_ROLES = (ROLE_SUPER_ADMIN, ROLE_ADMIN, ROLE_ONTOLOGY_MANAGER)


class AdminUserCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=12, max_length=128)
    role: str


class AdminUserUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    email: Optional[str] = Field(default=None, min_length=5, max_length=254)
    password: Optional[str] = Field(default=None, min_length=12, max_length=128)
    role: Optional[str] = None
    active: Optional[bool] = None


def _validate_structure_type(raw_type) -> str:
    type_st = clean_text(raw_type) or "PosteSante"
    if type_st not in ALLOWED_STRUCTURE_TYPES:
        raise HTTPException(status_code=400, detail="Type de structure invalide.")
    return type_st


def _parse_coord(value, label: str) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        num = float(str(value).replace(",", ".").strip())
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{label} invalide.") from exc
    if not math.isfinite(num):
        raise HTTPException(status_code=400, detail=f"{label} invalide.")
    return num


def _check_ollama_online() -> bool:
    try:
        parsed = urlparse(OLLAMA_URL)
        base = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else "http://localhost:11434"
        resp = requests.get(f"{base}/api/tags", timeout=1.5)
        return resp.ok
    except Exception:
        return False


def _sparql_count(query: str) -> int:
    try:
        res = execute_sparql(query)
        bindings = res.get("results", {}).get("bindings", [])
        if bindings and "nb" in bindings[0]:
            return int(bindings[0]["nb"]["value"])
    except Exception:
        pass
    return 0


@router.get("/stats", dependencies=[Depends(require_roles(*READ_ROLES))])
def admin_stats():
    stats_data = get_stats()
    services_count = len(stats_data.get("services", []))

    q_struct = f"""
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    PREFIX sante: <{ONTOLOGY}>
    SELECT (COUNT(DISTINCT ?s) AS ?nb)
    WHERE {{
        ?s rdf:type ?type .
        ?type rdfs:subClassOf* sante:StructureSante .
    }}
    """
    total_structures = _sparql_count(q_struct) or sum(stats_data.get("counts", {}).values())

    q_prog = f"""
    PREFIX sante: <{ONTOLOGY}>
    SELECT (COUNT(DISTINCT ?p) AS ?nb) WHERE {{ ?p a sante:ProgrammeSante . }}
    """
    programmes_count = _sparql_count(q_prog)

    q_loc = f"""
    PREFIX sante: <{ONTOLOGY}>
    SELECT (COUNT(DISTINCT ?c) AS ?nb) WHERE {{ ?c a sante:Commune . }}
    """
    loc_count = _sparql_count(q_loc)

    with connect_database() as connection:
        admins_count = int(
            connection.execute("SELECT COUNT(*) FROM users WHERE active = 1").fetchone()[0]
        )

    return {
        "structures": total_structures,
        "programmes": programmes_count,
        "services": services_count,
        "localisations": loc_count,
        "documents_rag": len(lister_documents_rag()),
        "administrateurs": admins_count,
        "ollama_online": _check_ollama_online(),
    }


@router.get("/structures", dependencies=[Depends(require_roles(*READ_ROLES))])
def admin_get_structures():
    res = search_graphdb(limit=None)
    items = enrich_structures_details(sparql_to_structures(res))
    return {"success": True, "structures": items}


@router.post("/structures", dependencies=[Depends(require_roles(*DATA_WRITER_ROLES))])
def admin_add_structure(data: dict):
    nom = clean_text(data.get("nom"))
    if not nom:
        raise HTTPException(status_code=400, detail="Le nom de la structure est obligatoire.")

    sid = f"Struct_{uuid.uuid4().hex[:8]}"
    type_st = _validate_structure_type(data.get("type_structure"))
    reg = clean_text(data.get("region")) or "Dakar"
    dep = clean_text(data.get("departement")) or reg
    com = clean_text(data.get("commune")) or dep
    contact = clean_text(data.get("contact"))
    horaires = clean_text(data.get("horaires"))
    lat = _parse_coord(data.get("latitude"), "Latitude")
    lon = _parse_coord(data.get("longitude"), "Longitude")
    services_list = data.get("services") or []

    reg_id = slug_id("Reg", reg)
    dep_id = slug_id("Dep", dep)
    com_id = slug_id("Com", com)

    extra_triples = []
    if contact:
        extra_triples.append(f'sante:{sid} sante:telephone "{sparql_literal(contact)}" .')
    if horaires:
        extra_triples.append(f'sante:{sid} sante:horaires "{sparql_literal(horaires)}" .')
    if lat is not None:
        extra_triples.append(
            f'sante:{sid} sante:latitude "{lat}"^^<http://www.w3.org/2001/XMLSchema#decimal> .'
        )
    if lon is not None:
        extra_triples.append(
            f'sante:{sid} sante:longitude "{lon}"^^<http://www.w3.org/2001/XMLSchema#decimal> .'
        )

    services_vus = set()
    for srv in services_list:
        srv_clean = clean_text(srv)
        if srv_clean:
            srv_id = slug_id("Srv", srv_clean)
            if srv_id in services_vus:
                continue
            services_vus.add(srv_id)
            extra_triples.append(
                f'sante:{sid} sante:offreService sante:{srv_id} . '
                f'sante:{srv_id} a sante:ServiceSante ; rdfs:label "{sparql_literal(srv_clean)}" .'
            )

    update_query = f"""
    PREFIX sante: <{ONTOLOGY}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    INSERT DATA {{
        sante:{reg_id} a sante:Region ; rdfs:label "{sparql_literal(reg)}" .
        sante:{dep_id} a sante:Departement ; rdfs:label "{sparql_literal(dep)}" ; sante:faitPartieDeRegion sante:{reg_id} .
        sante:{com_id} a sante:Commune ; rdfs:label "{sparql_literal(com)}" ; sante:faitPartieDeDepartement sante:{dep_id} .

        sante:{sid} a sante:StructureSante, sante:{type_st} ;
            sante:nomStructure "{sparql_literal(nom)}" ;
            sante:categorieOfficielle "{sparql_literal(type_st)}" ;
            sante:estSitueeDans sante:{com_id} .
        {" ".join(extra_triples)}
    }}
    """
    execute_sparql_update(update_query)
    invalidate_services_cache()
    return {"success": True, "id": sid}


@router.put(
    "/structures/{sid}",
    dependencies=[Depends(require_roles(*DATA_WRITER_ROLES))],
)
def admin_edit_structure(sid: str, data: dict):
    if not valid_id(sid):
        raise HTTPException(status_code=400, detail="Identifiant invalide.")

    nom = clean_text(data.get("nom"))
    if not nom:
        raise HTTPException(status_code=400, detail="Le nom de la structure est obligatoire.")

    type_st = _validate_structure_type(data.get("type_structure"))
    reg = clean_text(data.get("region")) or "Dakar"
    dep = clean_text(data.get("departement")) or reg
    com = clean_text(data.get("commune")) or dep
    contact = clean_text(data.get("contact"))
    horaires = clean_text(data.get("horaires"))
    lat = _parse_coord(data.get("latitude"), "Latitude")
    lon = _parse_coord(data.get("longitude"), "Longitude")
    services_list = data.get("services") or []

    reg_id = slug_id("Reg", reg)
    dep_id = slug_id("Dep", dep)
    com_id = slug_id("Com", com)

    insert_triples = [
        f'sante:{reg_id} a sante:Region ; rdfs:label "{sparql_literal(reg)}" .',
        f'sante:{dep_id} a sante:Departement ; rdfs:label "{sparql_literal(dep)}" ; sante:faitPartieDeRegion sante:{reg_id} .',
        f'sante:{com_id} a sante:Commune ; rdfs:label "{sparql_literal(com)}" ; sante:faitPartieDeDepartement sante:{dep_id} .',
        f'sante:{sid} a sante:StructureSante, sante:{type_st} ; '
        f'sante:nomStructure "{sparql_literal(nom)}" ; '
        f'sante:categorieOfficielle "{sparql_literal(type_st)}" ; '
        f'sante:estSitueeDans sante:{com_id} .',
    ]

    if contact:
        insert_triples.append(f'sante:{sid} sante:telephone "{sparql_literal(contact)}" .')
    if horaires:
        insert_triples.append(f'sante:{sid} sante:horaires "{sparql_literal(horaires)}" .')
    if lat is not None:
        insert_triples.append(
            f'sante:{sid} sante:latitude "{lat}"^^<http://www.w3.org/2001/XMLSchema#decimal> .'
        )
    if lon is not None:
        insert_triples.append(
            f'sante:{sid} sante:longitude "{lon}"^^<http://www.w3.org/2001/XMLSchema#decimal> .'
        )

    services_vus = set()
    for srv in services_list:
        srv_clean = clean_text(srv)
        if srv_clean:
            srv_id = slug_id("Srv", srv_clean)
            if srv_id in services_vus:
                continue
            services_vus.add(srv_id)
            insert_triples.append(
                f'sante:{sid} sante:offreService sante:{srv_id} . '
                f'sante:{srv_id} a sante:ServiceSante ; rdfs:label "{sparql_literal(srv_clean)}" .'
            )

    atomic_update_query = f"""
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    PREFIX sante: <{ONTOLOGY}>
    DELETE {{
        sante:{sid} rdf:type ?oldType ;
                    sante:nomStructure ?oldNom ;
                    sante:categorieOfficielle ?oldCat ;
                    sante:telephone ?oldTel ;
                    sante:horaires ?oldHor ;
                    sante:estSitueeDans ?oldCom ;
                    sante:latitude ?oldLat ;
                    sante:longitude ?oldLon ;
                    sante:offreService ?oldSrv .
    }}
    INSERT {{
        {" ".join(insert_triples)}
    }}
    WHERE {{
        OPTIONAL {{ sante:{sid} rdf:type ?oldType . }}
        OPTIONAL {{ sante:{sid} sante:nomStructure ?oldNom . }}
        OPTIONAL {{ sante:{sid} sante:categorieOfficielle ?oldCat . }}
        OPTIONAL {{ sante:{sid} sante:telephone ?oldTel . }}
        OPTIONAL {{ sante:{sid} sante:horaires ?oldHor . }}
        OPTIONAL {{ sante:{sid} sante:estSitueeDans ?oldCom . }}
        OPTIONAL {{ sante:{sid} sante:latitude ?oldLat . }}
        OPTIONAL {{ sante:{sid} sante:longitude ?oldLon . }}
        OPTIONAL {{ sante:{sid} sante:offreService ?oldSrv . }}
    }}
    """
    execute_sparql_update(atomic_update_query)
    invalidate_services_cache()
    return {"success": True}


@router.delete(
    "/structures/{sid}",
    dependencies=[Depends(require_roles(*DATA_WRITER_ROLES))],
)
def admin_del_structure(sid: str):
    if not valid_id(sid):
        raise HTTPException(status_code=400, detail="Identifiant invalide.")
    execute_sparql_update(f"PREFIX sante: <{ONTOLOGY}> DELETE WHERE {{ sante:{sid} ?p ?o . }}")
    invalidate_services_cache()
    return {"success": True}


@router.get("/services", dependencies=[Depends(require_roles(*READ_ROLES))])
def admin_get_services():
    q = f"""
    PREFIX sante: <{ONTOLOGY}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT ?srv ?label ?desc (COUNT(DISTINCT ?st) AS ?nb)
    WHERE {{
        {{ ?srv a sante:ServiceSante . }}
        UNION
        {{ ?stRef sante:offreService ?srv . }}
        OPTIONAL {{ ?srv rdfs:label ?label . }}
        OPTIONAL {{ ?srv rdfs:comment ?desc . }}
        OPTIONAL {{ ?st sante:offreService ?srv . }}
    }}
    GROUP BY ?srv ?label ?desc
    ORDER BY ?label
    """
    res = execute_sparql(q)
    by_id = {}
    for r in res.get("results", {}).get("bindings", []):
        uri = r["srv"]["value"]
        srv_id = uri.split("#")[-1]
        if srv_id not in by_id:
            by_id[srv_id] = {
                "id": srv_id,
                "nomService": clean_text(r.get("label", {}).get("value")) or srv_id,
                "description": clean_text(r.get("desc", {}).get("value")),
                "nombreStructures": int(r.get("nb", {}).get("value", 0)),
            }
    return {"success": True, "services": list(by_id.values())}


@router.post("/services", dependencies=[Depends(require_roles(*DATA_WRITER_ROLES))])
def admin_add_service(data: dict):
    nom = clean_text(data.get("nomService"))
    desc = clean_text(data.get("description"))
    if not nom:
        raise HTTPException(status_code=400, detail="Le nom du service est obligatoire.")
    srv_id = slug_id("Srv", nom)
    q = f"""
    PREFIX sante: <{ONTOLOGY}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    INSERT DATA {{
        sante:{srv_id} a sante:ServiceSante ;
            rdfs:label "{sparql_literal(nom)}" ;
            rdfs:comment "{sparql_literal(desc)}" .
    }}
    """
    execute_sparql_update(q)
    invalidate_services_cache()
    return {"success": True, "id": srv_id}


@router.put(
    "/services/{srv_id}",
    dependencies=[Depends(require_roles(*DATA_WRITER_ROLES))],
)
def admin_edit_service(srv_id: str, data: dict):
    if not valid_id(srv_id):
        raise HTTPException(status_code=400, detail="Identifiant invalide.")
    nom = clean_text(data.get("nomService"))
    desc = clean_text(data.get("description"))
    if not nom:
        raise HTTPException(status_code=400, detail="Le nom du service est obligatoire.")
    q = f"""
    PREFIX sante: <{ONTOLOGY}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    DELETE {{
        sante:{srv_id} rdfs:label ?l ;
                       rdfs:comment ?c .
    }}
    INSERT {{
        sante:{srv_id} a sante:ServiceSante ;
                       rdfs:label "{sparql_literal(nom)}" ;
                       rdfs:comment "{sparql_literal(desc)}" .
    }}
    WHERE {{
        OPTIONAL {{ sante:{srv_id} rdfs:label ?l . }}
        OPTIONAL {{ sante:{srv_id} rdfs:comment ?c . }}
    }}
    """
    execute_sparql_update(q)
    invalidate_services_cache()
    return {"success": True, "id": srv_id}


@router.delete(
    "/services/{srv_id}",
    dependencies=[Depends(require_roles(*DATA_WRITER_ROLES))],
)
def admin_del_service(srv_id: str):
    if not valid_id(srv_id):
        raise HTTPException(status_code=400, detail="Identifiant invalide.")
    execute_sparql_update(
        f"PREFIX sante: <{ONTOLOGY}> DELETE WHERE {{ ?st sante:offreService sante:{srv_id} . }}"
    )
    execute_sparql_update(
        f"PREFIX sante: <{ONTOLOGY}> DELETE WHERE {{ sante:{srv_id} ?p ?o . }}"
    )
    invalidate_services_cache()
    return {"success": True, "deleted": srv_id}


@router.get("/programmes", dependencies=[Depends(require_roles(*READ_ROLES))])
def admin_get_programmes():
    q = f"""
    PREFIX sante: <{ONTOLOGY}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    SELECT ?prog ?label ?desc (COUNT(DISTINCT ?st) AS ?nb)
    WHERE {{
        ?prog a sante:ProgrammeSante .
        OPTIONAL {{ ?prog rdfs:label ?label . }}
        OPTIONAL {{ ?prog rdfs:comment ?desc . }}
        OPTIONAL {{ ?st sante:participeA ?prog . }}
    }}
    GROUP BY ?prog ?label ?desc
    ORDER BY ?label
    """
    res = execute_sparql(q)
    items = []
    for r in res.get("results", {}).get("bindings", []):
        uri = r["prog"]["value"]
        items.append({
            "id": uri.split("#")[-1],
            "titre": r.get("label", {}).get("value", uri.split("#")[-1]),
            "description": r.get("desc", {}).get("value", ""),
            "date_debut": "",
            "date_fin": "",
            "nombre_structures": int(r.get("nb", {}).get("value", 0)),
        })
    return items


@router.post("/programmes", dependencies=[Depends(require_roles(*DATA_WRITER_ROLES))])
def admin_add_programme(data: dict):
    titre = clean_text(data.get("titre"))
    desc = clean_text(data.get("description"))
    if not titre:
        raise HTTPException(status_code=400, detail="Le titre est obligatoire.")
    prog_id = slug_id("Prog", titre)
    q = f"""
    PREFIX sante: <{ONTOLOGY}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    INSERT DATA {{
        sante:{prog_id} a sante:ProgrammeSante ;
            rdfs:label "{sparql_literal(titre)}" ;
            rdfs:comment "{sparql_literal(desc)}" .
    }}
    """
    execute_sparql_update(q)
    return {"success": True, "id": prog_id}


@router.put(
    "/programmes/{prog_id}",
    dependencies=[Depends(require_roles(*DATA_WRITER_ROLES))],
)
def admin_edit_programme(prog_id: str, data: dict):
    if not valid_id(prog_id):
        raise HTTPException(status_code=400, detail="Identifiant invalide.")
    titre = clean_text(data.get("titre"))
    desc = clean_text(data.get("description"))
    q = f"""
    PREFIX sante: <{ONTOLOGY}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    DELETE {{ sante:{prog_id} rdfs:label ?l ; rdfs:comment ?c . }}
    INSERT {{ sante:{prog_id} rdfs:label "{sparql_literal(titre)}" ; rdfs:comment "{sparql_literal(desc)}" . }}
    WHERE {{
        OPTIONAL {{ sante:{prog_id} rdfs:label ?l . }}
        OPTIONAL {{ sante:{prog_id} rdfs:comment ?c . }}
    }}
    """
    execute_sparql_update(q)
    return {"success": True}


@router.delete(
    "/programmes/{prog_id}",
    dependencies=[Depends(require_roles(*DATA_WRITER_ROLES))],
)
def admin_del_programme(prog_id: str):
    if not valid_id(prog_id):
        raise HTTPException(status_code=400, detail="Identifiant invalide.")
    execute_sparql_update(
        f"PREFIX sante: <{ONTOLOGY}> DELETE WHERE {{ ?st sante:participeA sante:{prog_id} . }}"
    )
    execute_sparql_update(f"PREFIX sante: <{ONTOLOGY}> DELETE WHERE {{ sante:{prog_id} ?p ?o . }}")
    return {"success": True}


@router.get("/documents", dependencies=[Depends(require_roles(*READ_ROLES))])
def admin_get_documents():
    try:
        return {"success": True, "documents": lister_documents_rag()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/documents",
    dependencies=[Depends(require_roles(*DOCUMENT_WRITER_ROLES))],
)
def admin_add_document(data: dict):
    titre = clean_text(data.get("titre"))
    contenu = clean_text(data.get("contenu"))
    if not titre or not contenu:
        raise HTTPException(
            status_code=400,
            detail="Le titre et le contenu du document sont obligatoires.",
        )

    try:
        res = ajouter_document_rag(
            titre=titre,
            contenu=contenu,
            categorie=clean_text(data.get("categorie")) or "Guide sanitaire",
            source=clean_text(data.get("source")) or "Ministère de la Santé (MSAS)",
            langue=clean_text(data.get("langue")) or "fr",
        )
        return {"success": True, **res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete(
    "/documents/{doc_id}",
    dependencies=[Depends(require_roles(*DOCUMENT_WRITER_ROLES))],
)
def admin_delete_document(doc_id: str):
    try:
        deleted = supprimer_document_rag(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document introuvable.")
        return {"success": True, "deleted": doc_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _public_user(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "email": row["email"],
        "role": row["role"],
        "active": bool(row["active"]),
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
    }


@router.get(
    "/users",
    dependencies=[Depends(require_roles(ROLE_SUPER_ADMIN))],
)
def admin_list_users():
    with connect_database() as connection:
        rows = connection.execute(
            """
            SELECT id, name, email, role, active, created_at, last_login_at
            FROM users ORDER BY email
            """
        ).fetchall()
    return {"success": True, "users": [_public_user(row) for row in rows]}


@router.post(
    "/users",
    status_code=201,
    dependencies=[Depends(require_roles(ROLE_SUPER_ADMIN))],
)
def admin_create_user(data: AdminUserCreate):
    if data.role not in ALL_ROLES:
        raise HTTPException(status_code=400, detail="Rôle inconnu.")
    try:
        email = normalize_email(data.email)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Adresse e-mail invalide.") from exc
    name = data.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Le nom est obligatoire.")
    try:
        user_id = create_user(
            email=email,
            name=name,
            password=data.password,
            role=data.role,
        )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Cette adresse existe déjà.") from exc
    with connect_database() as connection:
        row = connection.execute(
            """
            SELECT id, name, email, role, active, created_at, last_login_at
            FROM users WHERE id = ?
            """,
            (user_id,),
        ).fetchone()
    return {"success": True, "user": _public_user(row)}


@router.patch(
    "/users/{user_id}",
    dependencies=[Depends(require_roles(ROLE_SUPER_ADMIN))],
)
def admin_update_user(user_id: int, data: AdminUserUpdate):
    changes = data.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=400, detail="Aucune modification fournie.")
    if any(value is None for value in changes.values()):
        raise HTTPException(status_code=400, detail="Les champs ne peuvent pas être nuls.")
    if "role" in changes and changes["role"] not in ALL_ROLES:
        raise HTTPException(status_code=400, detail="Rôle inconnu.")
    if "email" in changes:
        try:
            changes["email"] = normalize_email(changes["email"])
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="Adresse e-mail invalide."
            ) from exc
    if "name" in changes:
        changes["name"] = changes["name"].strip()
        if not changes["name"]:
            raise HTTPException(status_code=400, detail="Le nom est obligatoire.")

    password = changes.pop("password", None)
    if password is not None:
        changes["password_hash"] = hash_password(password)

    try:
        with connect_database() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                "SELECT role, active, email FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if current is None:
                raise HTTPException(status_code=404, detail="Utilisateur introuvable.")

            next_role = changes.get("role", current["role"])
            next_active = changes.get("active", bool(current["active"]))
            if (
                current["role"] == ROLE_SUPER_ADMIN
                and current["active"]
                and (next_role != ROLE_SUPER_ADMIN or not next_active)
            ):
                active_super_admins = connection.execute(
                    """
                    SELECT COUNT(*) FROM users
                    WHERE role = ? AND active = 1
                    """,
                    (ROLE_SUPER_ADMIN,),
                ).fetchone()[0]
                if active_super_admins <= 1:
                    raise HTTPException(
                        status_code=409,
                        detail="Le dernier Super Administrateur actif doit être conservé.",
                    )

            if changes:
                assignments = ", ".join(f"{column} = ?" for column in changes)
                connection.execute(
                    f"UPDATE users SET {assignments} WHERE id = ?",
                    (*changes.values(), user_id),
                )
            permissions_changed = (
                changes.get("role", current["role"]) != current["role"]
                or bool(changes.get("active", current["active"]))
                != bool(current["active"])
                or changes.get("email", current["email"]) != current["email"]
                or "password_hash" in changes
            )
            if permissions_changed:
                connection.execute(
                    "DELETE FROM sessions WHERE user_id = ?", (user_id,)
                )
            row = connection.execute(
                """
                SELECT id, name, email, role, active, created_at, last_login_at
                FROM users WHERE id = ?
                """,
                (user_id,),
            ).fetchone()
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Cette adresse existe déjà.") from exc

    return {"success": True, "user": _public_user(row)}


@router.delete(
    "/users/{user_id}",
    dependencies=[Depends(require_roles(ROLE_SUPER_ADMIN))],
)
def admin_delete_user(user_id: int):
    with connect_database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        user = connection.execute(
            "SELECT role, active FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if user is None:
            raise HTTPException(status_code=404, detail="Utilisateur introuvable.")
        if user["role"] == ROLE_SUPER_ADMIN and user["active"]:
            active_super_admins = connection.execute(
                "SELECT COUNT(*) FROM users WHERE role = ? AND active = 1",
                (ROLE_SUPER_ADMIN,),
            ).fetchone()[0]
            if active_super_admins <= 1:
                raise HTTPException(
                    status_code=409,
                    detail="Le dernier Super Administrateur actif doit être conservé.",
                )
        connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
    return {"success": True, "deleted": user_id}