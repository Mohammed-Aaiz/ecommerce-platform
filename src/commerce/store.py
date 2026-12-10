"""Transactional cart, inventory and guest orders backed by SQLite."""

import json
import secrets
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from src.commerce.catalog import Product, seed_stock
from src.commerce.festivals import sale_price, today_in_store


class StoreConflict(ValueError):
    pass


class Store:
    def __init__(self, path: Path, products: dict[str, Product]):
        self.path = path
        self.products = products

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS inventory (
                    product_id TEXT NOT NULL, size TEXT NOT NULL,
                    stock INTEGER NOT NULL CHECK(stock >= 0),
                    PRIMARY KEY (product_id, size)
                );
                CREATE TABLE IF NOT EXISTS shopper (
                    session_id TEXT PRIMARY KEY
                );
                CREATE TABLE IF NOT EXISTS cart (
                    session_id TEXT NOT NULL REFERENCES shopper(session_id),
                    product_id TEXT NOT NULL, size TEXT NOT NULL,
                    quantity INTEGER NOT NULL CHECK(quantity BETWEEN 1 AND 5),
                    PRIMARY KEY (session_id, product_id, size),
                    FOREIGN KEY (product_id, size) REFERENCES inventory (product_id, size)
                );
                CREATE TABLE IF NOT EXISTS orders (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES shopper(session_id),
                    request_id TEXT NOT NULL,
                    delivery_json TEXT NOT NULL, receipt_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (session_id, request_id)
                );
            """)
            db.executemany(
                "INSERT OR IGNORE INTO inventory (product_id, size, stock) VALUES (?, ?, ?)",
                seed_stock(self.products),
            )

    def session(self, token: str | None) -> tuple[str, bool]:
        with self.connect() as db:
            if token and len(token) == 43 and db.execute(
                "SELECT 1 FROM shopper WHERE session_id = ?", (token,)
            ).fetchone():
                return token, False
            token = secrets.token_urlsafe(32)
            db.execute("INSERT INTO shopper (session_id) VALUES (?)", (token,))
            return token, True

    def inventory(self) -> dict[tuple[str, str], int]:
        with self.connect() as db:
            return {
                (row["product_id"], row["size"]): row["stock"]
                for row in db.execute("SELECT product_id, size, stock FROM inventory")
            }

    def _cart(self, db: sqlite3.Connection, session_id: str) -> dict:
        items = []
        today = today_in_store()
        for row in db.execute("""
            SELECT cart.product_id, cart.size, cart.quantity, inventory.stock
            FROM cart JOIN inventory USING (product_id, size)
            WHERE session_id = ? ORDER BY cart.product_id, cart.size
        """, (session_id,)):
            product = self.products.get(row["product_id"])
            if product is None:
                continue
            items.append({
                **dict(row), "name": product.name, "price": sale_price(product, today),
                "image": f"/garments/{Path(product.image).name}" if product.image else None,
            })
        return {
            "items": items,
            "count": sum(item["quantity"] for item in items),
            "total": sum(item["price"] * item["quantity"] for item in items),
        }

    def cart(self, session_id: str) -> dict:
        with self.connect() as db:
            return self._cart(db, session_id)

    def set_cart(self, session_id: str, product_id: str, size: str, quantity: int, add: bool = False) -> dict:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if quantity == 0:
                if add:
                    raise StoreConflict("Choose at least one item to add.")
                db.execute("DELETE FROM cart WHERE session_id = ? AND product_id = ? AND size = ?",
                           (session_id, product_id, size))
                return self._cart(db, session_id)
            row = db.execute("SELECT stock FROM inventory WHERE product_id = ? AND size = ?",
                             (product_id, size)).fetchone()
            if not row:
                raise StoreConflict("This size is unavailable.")
            if add:
                existing = db.execute(
                    "SELECT quantity FROM cart WHERE session_id = ? AND product_id = ? AND size = ?",
                    (session_id, product_id, size),
                ).fetchone()
                quantity += existing["quantity"] if existing else 0
            if quantity > min(5, row["stock"]):
                raise StoreConflict("That quantity is unavailable. Choose fewer items.")
            db.execute("""
                INSERT INTO cart (session_id, product_id, size, quantity) VALUES (?, ?, ?, ?)
                ON CONFLICT (session_id, product_id, size) DO UPDATE SET quantity = excluded.quantity
            """, (session_id, product_id, size, quantity))
            return self._cart(db, session_id)

    def checkout(self, session_id: str, request_id: str, delivery: dict) -> dict:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT receipt_json FROM orders WHERE session_id = ? AND request_id = ?",
                (session_id, request_id),
            ).fetchone()
            if existing:
                return json.loads(existing["receipt_json"])
            cart = self._cart(db, session_id)
            if not cart["items"]:
                raise StoreConflict("Your bag is empty.")
            for item in cart["items"]:
                update = db.execute("""
                    UPDATE inventory SET stock = stock - ?
                    WHERE product_id = ? AND size = ? AND stock >= ?
                """, (item["quantity"], item["product_id"], item["size"], item["quantity"]))
                if update.rowcount != 1:
                    raise StoreConflict(f"{item['name']} in size {item['size']} has insufficient stock.")
            receipt = {"id": "VW-" + secrets.token_hex(6).upper(), "status": "demo_order",
                       "total": cart["total"], "count": cart["count"], "currency": "INR",
                       "items": [{key: item[key] for key in ("product_id", "name", "size", "price", "quantity")}
                                 for item in cart["items"]]}
            db.execute("""
                INSERT INTO orders (id, session_id, request_id, delivery_json, receipt_json)
                VALUES (?, ?, ?, ?, ?)
            """, (receipt["id"], session_id, request_id, json.dumps(delivery), json.dumps(receipt)))
            db.execute("DELETE FROM cart WHERE session_id = ?", (session_id,))
            return receipt
