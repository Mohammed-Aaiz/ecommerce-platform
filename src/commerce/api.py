"""HTTP entry point for the storefront and its commerce services."""

import hmac
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Cookie, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from src.commerce.accounts import Accounts, SESSION_AGE
from src.commerce.catalog import ROOT, Community, in_community, load_products, recommend_size
from src.commerce.festivals import festival_edits, offer, sale_price, today_in_store
from src.commerce.ranking import Preferences, Ranker
from src.commerce.store import Store, StoreConflict
from src.commerce.try_on import render
from src.measurement.body_measure import PhotoPoseError
from src.tryon.photos import InvalidPhoto


Fit = Literal["close", "regular", "relaxed"]
Size = Literal["S", "M", "L", "XL", "One size"]
MAX_PHOTO_BYTES = 8 * 1024 * 1024
SESSION_COOKIE = "virtualwear_shop"
ACCOUNT_COOKIE = "virtualwear_account"
PRODUCT_ID = r"^P[0-9]{3}$"


class Profile(BaseModel):
    community: Community
    language: Literal["en", "hi"]


class Credentials(BaseModel):
    email: str = Field(max_length=150, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    password: str = Field(min_length=10, max_length=128)


class Registration(Profile, Credentials):
    name: str = Field(min_length=2, max_length=100, pattern=r"\S")
    seller_name: str | None = Field(default=None, min_length=2, max_length=100, pattern=r"\S")


class SellerSubmission(BaseModel):
    community: Community
    product_id: str = Field(pattern=PRODUCT_ID)
    evidence: HttpUrl


class SellerDecision(BaseModel):
    status: Literal["approved", "rejected"]


class CartChange(BaseModel):
    product_id: str = Field(pattern=r"^P[0-9]{3}$")
    size: Size
    quantity: int = Field(ge=0, le=5)
    mode: Literal["add", "set"] = "set"


class FitRequest(BaseModel):
    shoulder_cm: float = Field(gt=0, le=100)
    hip_cm: float = Field(gt=0, le=150)
    fit: Fit = "regular"


class CheckoutRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    request_id: UUID
    name: str = Field(min_length=2, max_length=100)
    email: str = Field(max_length=150, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    address: str = Field(min_length=8, max_length=250)
    city: str = Field(min_length=2, max_length=80)
    postal_code: str = Field(pattern=r"^[1-9][0-9]{5}$")


def create_app(database: Path | None = None) -> FastAPI:
    catalog = load_products()
    store = Store(database or Path(os.getenv("VIRTUALWEAR_DB", ROOT / "instance" / "store.sqlite3")), catalog)
    accounts = Accounts(store)
    ranker = Ranker()
    model_slots = BoundedSemaphore(2)
    secure_cookies = os.getenv("VIRTUALWEAR_SECURE_COOKIES") == "1"

    @asynccontextmanager
    async def lifespan(_app):
        store.initialize()
        accounts.initialize()
        yield

    app = FastAPI(title="VirtualWear Storefront", lifespan=lifespan)

    if os.getenv("VIRTUALWEAR_NATIVE_CLIENT") == "1":
        app.add_middleware(
            CORSMiddleware, allow_origins=["capacitor://localhost", "https://localhost"],
            allow_methods=["GET", "POST", "PUT", "PATCH"],
            allow_headers=["Authorization", "Content-Type", "X-VirtualWear-Client",
                           "X-Shopper-Session", "X-Admin-Token"],
            expose_headers=["X-Shopper-Session"],
        )

    def account_token(request: Request):
        authorization = request.headers.get("Authorization", "")
        return authorization[7:] if authorization.startswith("Bearer ") else request.cookies.get(ACCOUNT_COOKIE)

    def identity(request: Request, response: Response):
        response.headers["Cache-Control"] = "private, no-store"
        return accounts.resolve(account_token(request))

    def require_account(request: Request, response: Response):
        row = identity(request, response)
        if row is None:
            raise HTTPException(401, "Sign in to continue.")
        return row

    def require_seller(request: Request, response: Response):
        row = require_account(request, response)
        if not row["seller_name"]:
            raise HTTPException(403, "A seller account is required.")
        return row

    def require_reviewer(request: Request, response: Response):
        response.headers["Cache-Control"] = "private, no-store"
        expected = os.getenv("VIRTUALWEAR_ADMIN_TOKEN")
        candidate = request.headers.get("X-Admin-Token", "")
        if not expected or not hmac.compare_digest(expected.encode(), candidate.encode()):
            raise HTTPException(403, "Reviewer access is required.")

    def session_payload(request: Request, response: Response, account, token):
        response.headers["Cache-Control"] = "private, no-store"
        if request.headers.get("X-VirtualWear-Client") == "native":
            return {"account": account, "token": token}
        response.set_cookie(ACCOUNT_COOKIE, token, httponly=True, secure=secure_cookies,
                            samesite="strict", max_age=SESSION_AGE)
        return {"account": account}

    def product_for(product_id: str):
        if product_id not in catalog:
            raise HTTPException(404, "Garment not found.")
        return catalog[product_id]

    def shopper(request: Request, response: Response, virtualwear_shop: Annotated[str | None, Cookie()] = None) -> str:
        account = identity(request, response)
        if account:
            return account["cart_id"]
        if request.headers.get("X-VirtualWear-Client") == "native":
            token, _ = store.session(request.headers.get("X-Shopper-Session"))
            response.headers["X-Shopper-Session"] = token
            return token
        token, created = store.session(virtualwear_shop)
        if created:
            response.set_cookie(
                SESSION_COOKIE, token, httponly=True, secure=secure_cookies,
                samesite="strict", max_age=60 * 60 * 24 * 30,
            )
        return token

    @app.exception_handler(StoreConflict)
    def conflict(_request: Request, exc: StoreConflict):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "catalog_count": len(catalog)}

    @app.get("/api/account")
    def account(request: Request, response: Response):
        row = identity(request, response)
        return {"account": accounts.public(row) if row else None}

    @app.post("/api/account/register", status_code=201)
    def register(body: Registration, request: Request, response: Response):
        data = body.model_dump()
        data["name"] = body.name.strip()
        data["seller_name"] = body.seller_name.strip() if body.seller_name else None
        if len(data["name"]) < 2 or (data["seller_name"] is not None and len(data["seller_name"]) < 2):
            raise HTTPException(422, "Enter a name with at least two characters.")
        return session_payload(request, response, *accounts.register(**data))

    @app.post("/api/account/login")
    def sign_in(body: Credentials, request: Request, response: Response):
        result = accounts.login(body.email, body.password)
        if not result:
            raise HTTPException(401, "The email or password is incorrect.")
        return session_payload(request, response, *result)

    @app.post("/api/account/logout")
    def sign_out(request: Request, response: Response):
        accounts.sign_out(account_token(request))
        response.headers["Cache-Control"] = "private, no-store"
        response.delete_cookie(ACCOUNT_COOKIE)
        return {"account": None}

    @app.patch("/api/account")
    def save_profile(body: Profile, row: Annotated[object, Depends(require_account)]):
        return {"account": accounts.preferences(row["id"], body.community, body.language)}

    @app.get("/api/seller/verifications")
    def seller_checks(row: Annotated[object, Depends(require_seller)]):
        return {"verifications": accounts.reviews(row["id"])}

    @app.post("/api/seller/verifications", status_code=201)
    def submit_check(body: SellerSubmission, row: Annotated[object, Depends(require_seller)]):
        if body.evidence.scheme != "https" or body.evidence.username or body.evidence.password:
            raise HTTPException(422, "Use an HTTPS evidence URL without credentials.")
        accounts.submit(row["id"], body.community, body.product_id, str(body.evidence))
        return {"verifications": accounts.reviews(row["id"])}

    @app.get("/api/reviewer/verifications", dependencies=[Depends(require_reviewer)])
    def list_reviews():
        return {"verifications": accounts.reviews()}

    @app.patch("/api/reviewer/verifications/{review_id}", dependencies=[Depends(require_reviewer)])
    def decide_review(review_id: int, body: SellerDecision):
        accounts.review(review_id, body.status)
        return {"verifications": accounts.reviews()}

    def selected_community(community, row):
        return community or (row["community"] if row else "All")

    @app.get("/api/festivals")
    def festivals(row: Annotated[object, Depends(identity)], community: Community | None = None):
        return {"festivals": festival_edits(selected_community(community, row), today_in_store())}

    def present(item, inventory, sellers, today):
        result = item.public(inventory)
        campaign = offer(item, today)
        return {**result, "price": sale_price(item, today), "seller": sellers.get(item.id),
                "offer": {"discount": campaign["discount"], "tag": campaign["tag"],
                          "original_price": item.price} if campaign else None}

    @app.get("/api/products")
    def list_products(
        row: Annotated[object, Depends(identity)],
        q: Annotated[str, Query(max_length=100)] = "",
        category: Annotated[str, Query(max_length=40)] = "all",
        community: Community | None = None,
        available: bool = True,
        try_on: bool = False,
        sort: Literal["featured", "price_asc", "price_desc", "rating"] = "featured",
    ):
        community = selected_community(community, row)
        inventory = store.inventory()
        sellers, today = accounts.verified_sellers(), today_in_store()
        available_ids = {product_id for (product_id, _), stock in inventory.items() if stock > 0}
        terms = q.lower().split()
        selection = [
            item for item in catalog.values()
            if in_community(item.community, community) and (not available or item.id in available_ids)
            and (not try_on or item.supports_try_on)
        ]
        products = [
            item for item in selection
            if (category == "all" or item.category == category)
            and all(term in " ".join((item.name, item.category, item.community, *item.tags)).lower() for term in terms)
        ]
        if sort == "price_asc":
            products.sort(key=lambda item: (sale_price(item, today), item.id))
        elif sort == "price_desc":
            products.sort(key=lambda item: (-sale_price(item, today), item.id))
        elif sort == "rating":
            products.sort(key=lambda item: (-item.rating, item.id))
        elif community != "All":
            products.sort(key=lambda item: item.community != community)
        return {"products": [present(item, inventory, sellers, today) for item in products],
                "categories": sorted({item.category for item in selection})}

    @app.get("/api/products/{product_id}")
    def product(product_id: str):
        return present(product_for(product_id), store.inventory(), accounts.verified_sellers(), today_in_store())

    @app.get("/api/recommendations")
    def recommend(
        row: Annotated[object, Depends(identity)],
        category: Annotated[str, Query(max_length=40)] = "all",
        community: Community | None = None,
        style: Annotated[str, Query(max_length=100)] = "",
        min_price: Annotated[int, Query(ge=0, le=20000)] = 0,
        max_price: Annotated[int, Query(ge=1, le=20000)] = 6000,
        shoppable: bool = True,
    ):
        community = selected_community(community, row)
        inventory = store.inventory()
        sellers, today = accounts.verified_sellers(), today_in_store()
        if min_price > max_price:
            raise HTTPException(422, "Minimum price must be at or below maximum price.")
        available_ids = {product_id for (product_id, _), stock in inventory.items() if stock > 0}
        candidates = (item for item in catalog.values() if not shoppable or item.id in available_ids)
        priced = (replace(item, price=sale_price(item, today)) for item in candidates)
        ranked = ranker.recommend(priced, Preferences(category, community, style, max_price, min_price), limit=10)
        return {
            "recommendations": [{"product": present(catalog[item.id], inventory, sellers, today), "reasons": reasons}
                                for item, reasons in ranked],
            "model": "catalog_logistic_ranker",
        }

    @app.post("/api/products/{product_id}/fit")
    def fit_check(product_id: str, body: FitRequest):
        item = product_for(product_id)
        if not item.chart:
            raise HTTPException(409, "This garment has no size chart.")
        return recommend_size(item, body.shoulder_cm, body.hip_cm, body.fit)

    @app.post("/api/products/{product_id}/try-on")
    async def try_on(
        product_id: str, request: Request,
        height_cm: Annotated[float, Query(ge=120, le=220)] = 165,
        fit: Fit = "regular",
    ):
        item = product_for(product_id)
        if not item.supports_try_on:
            raise HTTPException(409, "Try-on is unavailable for this garment.")
        if request.headers.get("content-type", "").split(";")[0].lower() not in {"image/jpeg", "image/png"}:
            raise HTTPException(415, "Choose a JPEG or PNG photo.")
        upload = bytearray()
        async for chunk in request.stream():
            if len(upload) + len(chunk) > MAX_PHOTO_BYTES:
                raise HTTPException(413, "Choose a photo no larger than 8 MB.")
            upload.extend(chunk)
        if not model_slots.acquire(blocking=False):
            raise HTTPException(503, "The fitting room is busy. Try again shortly.")
        try:
            result = await run_in_threadpool(render, bytes(upload), item, height_cm, fit)
        except (InvalidPhoto, PhotoPoseError) as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            model_slots.release()
        return JSONResponse(result, headers={"Cache-Control": "private, no-store"})

    @app.get("/api/cart")
    def cart(session: Annotated[str, Depends(shopper)]):
        return store.cart(session)

    @app.put("/api/cart/items")
    def change_cart(change: CartChange, session: Annotated[str, Depends(shopper)]):
        product_for(change.product_id)
        return store.set_cart(session, change.product_id, change.size, change.quantity, change.mode == "add")

    @app.post("/api/checkout", status_code=201)
    def checkout(body: CheckoutRequest, session: Annotated[str, Depends(shopper)]):
        return store.checkout(session, str(body.request_id), body.model_dump(exclude={"request_id"}))

    app.mount("/garments", StaticFiles(directory=ROOT / "asset"), name="garments")
    dist = ROOT / "web" / "dist"
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="web-assets")

    @app.get("/", include_in_schema=False)
    def storefront():
        if not (dist / "index.html").is_file():
            raise HTTPException(503, "Build the storefront with npm run build from web/.")
        return FileResponse(dist / "index.html")

    return app


app = create_app()
