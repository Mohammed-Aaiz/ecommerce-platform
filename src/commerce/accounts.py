"""Opt-in shopper profiles, sessions, and community seller reviews."""

import hashlib
import hmac
import secrets
import sqlite3
import time

from src.commerce.catalog import Community, in_community
from src.commerce.store import Store, StoreConflict

SESSION_AGE = 30 * 24 * 60 * 60


def password_digest(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600_000)


class Accounts:
    def __init__(self, store: Store):
        self.store = store

    def initialize(self):
        with self.store.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS account (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    salt BLOB NOT NULL,
                    digest BLOB NOT NULL,
                    community TEXT NOT NULL,
                    language TEXT NOT NULL,
                    seller_name TEXT,
                    cart_id TEXT NOT NULL UNIQUE REFERENCES shopper(session_id)
                );
                CREATE TABLE IF NOT EXISTS account_session (
                    digest BLOB PRIMARY KEY,
                    account_id INTEGER NOT NULL REFERENCES account(id),
                    expires_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS seller_review (
                    id INTEGER PRIMARY KEY,
                    account_id INTEGER NOT NULL REFERENCES account(id),
                    community TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'approved', 'rejected')),
                    UNIQUE (account_id, community, product_id)
                );
            """)

    @staticmethod
    def public(row: sqlite3.Row) -> dict:
        return {key: row[key] for key in ("name", "email", "community", "language", "seller_name")}

    def register(self, name, email, password, community, language, seller_name):
        salt = secrets.token_bytes(16)
        digest = password_digest(password, salt)
        cart_id = secrets.token_urlsafe(32)
        with self.store.connect() as db:
            db.execute("INSERT INTO shopper VALUES (?)", (cart_id,))
            try:
                account_id = db.execute("""
                    INSERT INTO account (name, email, salt, digest, community, language, seller_name, cart_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (name, email.casefold(), salt, digest, community, language, seller_name, cart_id)).lastrowid
            except sqlite3.IntegrityError as exc:
                raise StoreConflict("An account already uses that email.") from exc
            return self._issue(db, account_id)

    def login(self, email: str, password: str):
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM account WHERE email = ?", (email.casefold(),)).fetchone()
            digest = password_digest(password, row["salt"] if row else bytes(16))
            if row is None or not hmac.compare_digest(digest, row["digest"]):
                return None
            return self._issue(db, row["id"])

    def _issue(self, db, account_id):
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        db.execute("DELETE FROM account_session WHERE expires_at <= ?", (now,))
        db.execute("INSERT INTO account_session VALUES (?, ?, ?)",
                   (hashlib.sha256(token.encode()).digest(), account_id, now + SESSION_AGE))
        row = db.execute("SELECT * FROM account WHERE id = ?", (account_id,)).fetchone()
        return self.public(row), token

    def resolve(self, token: str | None):
        if token and len(token) == 43:
            with self.store.connect() as db:
                return db.execute("""
                    SELECT account.* FROM account
                    JOIN account_session ON account.id = account_session.account_id
                    WHERE account_session.digest = ? AND expires_at > ?
                """, (hashlib.sha256(token.encode()).digest(), int(time.time()))).fetchone()
        return None

    def sign_out(self, token: str | None):
        if token and len(token) == 43:
            with self.store.connect() as db:
                db.execute("DELETE FROM account_session WHERE digest = ?", (hashlib.sha256(token.encode()).digest(),))

    def preferences(self, account_id: int, community: Community, language: str):
        with self.store.connect() as db:
            db.execute("UPDATE account SET community = ?, language = ? WHERE id = ?",
                       (community, language, account_id))
            return self.public(db.execute("SELECT * FROM account WHERE id = ?", (account_id,)).fetchone())

    def submit(self, owner, community, product_id, evidence):
        product = self.store.products.get(product_id)
        if community == "All" or not product or not in_community(product.community, community):
            raise StoreConflict("Choose an existing product in the requested community.")
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("""
                SELECT status FROM seller_review WHERE account_id = ? AND community = ? AND product_id = ?
            """, (owner, community, product_id)).fetchone()
            if existing and existing["status"] != "rejected":
                raise StoreConflict("This product already has a pending or approved request for this community.")
            db.execute("""
                INSERT INTO seller_review (account_id, community, product_id, evidence) VALUES (?, ?, ?, ?)
                ON CONFLICT (account_id, community, product_id)
                DO UPDATE SET evidence = excluded.evidence, status = 'pending'
            """, (owner, community, product_id, evidence))

    def reviews(self, owner=None):
        with self.store.connect() as db:
            query = """
                SELECT seller_review.id, seller_name, seller_review.community, product_id, evidence, status
                FROM seller_review JOIN account ON account.id = account_id
            """
            if owner is None:
                return [dict(row) for row in db.execute(query + " ORDER BY seller_review.id")]
            return [dict(row) for row in db.execute(
                query + " WHERE account_id = ? ORDER BY seller_review.id", (owner,)
            )]

    def review(self, review_id: int, status: str):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM seller_review WHERE id = ?", (review_id,)).fetchone()
            if not row or row["status"] != "pending":
                raise StoreConflict("This verification request is no longer pending.")
            if status == "approved" and db.execute("""
                SELECT 1 FROM seller_review WHERE product_id = ? AND account_id != ? AND status = 'approved'
            """, (row["product_id"], row["account_id"])).fetchone():
                raise StoreConflict("This product already belongs to another verified seller.")
            db.execute("UPDATE seller_review SET status = ? WHERE id = ?", (status, review_id))

    def verified_sellers(self):
        with self.store.connect() as db:
            sellers = {}
            for row in db.execute("""
                SELECT product_id, seller_name, seller_review.community
                FROM seller_review JOIN account ON account.id = account_id
                WHERE status = 'approved' ORDER BY seller_review.community
            """):
                seller = sellers.setdefault(row["product_id"], {"name": row["seller_name"], "communities": []})
                seller["communities"].append(row["community"])
            return sellers
