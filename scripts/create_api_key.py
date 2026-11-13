"""
CLI tool to create API keys and insert them into the database.

Usage:
    python scripts/create_api_key.py --role admin
    python scripts/create_api_key.py --role user

The raw token is printed once and never stored — save it immediately.
"""
import argparse
import hashlib
import secrets
import sys
from pathlib import Path

# Allow running from project root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db.session import SessionLocal, create_tables
from db.repository import create_api_key


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and register a VeritasRAG API key.")
    parser.add_argument(
        "--role",
        choices=["admin", "user"],
        required=True,
        help="Token role: 'admin' has full access; 'user' can query and manage conversations.",
    )
    args = parser.parse_args()

    # Ensure tables exist (safe to call multiple times).
    create_tables()

    raw_token = "vr_" + secrets.token_hex(16)
    hashed = _hash_token(raw_token)

    db = SessionLocal()
    try:
        create_api_key(db, hashed_token=hashed, role=args.role)
    finally:
        db.close()

    print(f"\nAPI key created successfully.")
    print(f"  Role  : {args.role}")
    print(f"\n  Token : {raw_token}")
    print("\nSave this token now — it cannot be retrieved later.\n")


if __name__ == "__main__":
    main()
