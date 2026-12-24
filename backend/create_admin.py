from __future__ import annotations

import getpass
import sys

from auth import (
    connect_database,
    create_first_super_admin,
    init_auth_db,
    normalize_email,
)


def _prompt_email() -> str:
    email = input("Adresse e-mail du Super Administrateur : ").strip().lower()
    try:
        return normalize_email(email)
    except ValueError as exc:
        raise ValueError("Adresse e-mail invalide.") from exc


def main() -> int:
    init_auth_db()
    with connect_database() as connection:
        existing = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if existing:
        print("Des comptes existent déjà. Aucun compte n'a été créé.", file=sys.stderr)
        return 1
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        print("Exécutez cette commande depuis un terminal interactif.", file=sys.stderr)
        return 1

    try:
        name = input("Nom complet : ").strip()
        email = _prompt_email()
        password = getpass.getpass("Mot de passe (12 caractères minimum) : ")
        confirmation = getpass.getpass("Confirmez le mot de passe : ")
        if password != confirmation:
            raise ValueError("Les mots de passe ne correspondent pas.")
        create_first_super_admin(
            email=email,
            name=name,
            password=password,
        )
    except (EOFError, KeyboardInterrupt):
        print("\nCréation annulée.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print("Compte Super Administrateur créé.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
