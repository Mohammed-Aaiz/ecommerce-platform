import sqlite3
import unittest
from contextlib import ExitStack, closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src.commerce.api import create_app
from src.commerce.try_on import composite_garment, pose_api
from src.commerce.tryon_refiner import MODEL_SIZE, refine, research_preview
from src.measurement.body_measure import PhotoPoseError
from src.recommendation.recommender import recommend_products


class ResearchPreviewTests(unittest.TestCase):
    def test_model_is_opt_in(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        alpha = np.ones((32, 32), dtype=np.float32)
        with patch.dict("os.environ", {"VIRTUALWEAR_RESEARCH_TRYON": "0"}):
            self.assertIsNone(research_preview(image, alpha))

    def test_refiner_preserves_pixels_outside_the_garment(self):
        class FakeSession:
            def run(self, output_names, inputs):
                self.inputs = inputs["preview"]
                return [np.full((1, 3, MODEL_SIZE, MODEL_SIZE), .15, dtype=np.float32)]

        image = np.full((32, 32, 3), 120, dtype=np.uint8)
        alpha = np.zeros((32, 32), dtype=np.float32)
        alpha[8:24, 8:24] = 1
        model = FakeSession()
        refined = refine(image, alpha, model)
        self.assertEqual((1, 4, MODEL_SIZE, MODEL_SIZE), model.inputs.shape)
        np.testing.assert_array_equal(image[alpha == 0], refined[alpha == 0])
        self.assertTrue(np.all(refined[alpha == 1] > image[alpha == 1]))


class StorefrontTests(unittest.TestCase):
    def setUp(self):
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)
        location = self.resources.enter_context(TemporaryDirectory())
        self.database = Path(location) / "store.sqlite3"
        self.app = create_app(self.database)
        self.client = self.client_for_session()
        self.assertEqual(200, self.client.get("/api/cart").status_code)

    def client_for_session(self):
        return self.resources.enter_context(TestClient(self.app))

    def update(self, client, product_id, size, qty, mode="set"):
        return client.put("/api/cart/items", json={
            "product_id": product_id, "size": size, "quantity": qty, "mode": mode,
        })

    def checkout(self, client, request_id="9281e9a2-d1c9-4439-98fa-f757584fbb6a"):
        return client.post("/api/checkout", json={
            "request_id": request_id, "name": "Demo Shopper", "email": "shopper@example.com",
            "address": "16 Market Lane", "city": "Bengaluru", "postal_code": "560001",
        })

    def test_catalog_search_sort_and_variants(self):
        items = self.client.get("/api/products").json()["products"]
        self.assertEqual(16, len(items))
        self.assertEqual(4, sum(item["try_on"] for item in items))
        self.assertEqual(110, len(self.client.get("/api/products?available=false").json()["products"]))
        tops = self.client.get("/api/products?category=top&sort=price_asc").json()["products"]
        self.assertEqual([699, 799, 999], [top["price"] for top in tops])
        item = self.client.get("/api/products?q=red").json()["products"][0]
        self.assertEqual("P057", item["id"])
        self.assertEqual({"S", "M", "L", "XL"}, {variant["size"] for variant in item["variants"]})
        self.assertEqual(404, self.client.get("/api/products/P999").status_code)

    def test_community_catalog_changes_categories_and_matches_festival(self):
        data = self.client.get("/api/products", params={
            "community": "Sikh", "available": "false", "q": "gurpurab",
        }).json()
        self.assertTrue(data["products"])
        self.assertEqual({"Sikh"}, {item["community"] for item in data["products"]})
        self.assertIn("ceremonial", data["categories"])
        self.assertTrue(all("gurpurab" in item["tags"] for item in data["products"]))

    def test_every_catalog_image_is_served_and_cart_keeps_its_image(self):
        products = self.client.get("/api/products?available=false").json()["products"]
        self.assertEqual(len(products), len({product["image"] for product in products}))
        for product in products:
            with self.subTest(product_id=product["id"]):
                self.assertTrue(product["image"])
                response = self.client.get(product["image"])
                self.assertEqual(200, response.status_code)
                self.assertEqual("image/jpeg", response.headers["content-type"])

        photo = self.client.get("/api/products/P061").json()["image"]
        item = self.update(self.client, "P061", "One size", 1).json()["items"][0]
        self.assertEqual(photo, item["image"])

    def test_community_ranker_honors_price_floor_and_ceiling(self):
        recommendations = self.client.get("/api/recommendations", params={
            "community": "Christian", "shoppable": "false",
            "style": "christmas", "min_price": 400, "max_price": 1200,
        }).json()["recommendations"]
        self.assertTrue(recommendations)
        self.assertTrue(all(400 <= item["product"]["price"] <= 1200 for item in recommendations))
        self.assertTrue(all(item["product"]["community"] in ("Christian", "All") for item in recommendations))
        self.assertTrue(any(item["product"]["community"] == "Christian" for item in recommendations))
        self.assertEqual(422, self.client.get("/api/recommendations?min_price=1200&max_price=400").status_code)

    def test_ranker_applies_budget_and_rewards_preferred_style(self):
        response = self.client.get("/api/recommendations?category=kurta&style=festive&max_price=2000")
        self.assertEqual(200, response.status_code)
        rank = response.json()
        self.assertEqual("catalog_logistic_ranker", rank["model"])
        self.assertEqual("P056", rank["recommendations"][0]["product"]["id"])
        self.assertTrue(all(item["product"]["price"] <= 2000 for item in rank["recommendations"]))
        self.assertEqual([], self.client.get("/api/recommendations?max_price=1").json()["recommendations"])

    def test_fit_uses_variant_chart_and_works_without_photo(self):
        close = {"shoulder_cm": 35, "hip_cm": 32, "fit": "close"}
        self.assertEqual("S", self.client.post("/api/products/P057/fit", json=close).json()["size"])
        self.assertEqual("M", self.client.post("/api/products/P057/fit", json={**close, "fit": "relaxed"}).json()["size"])
        self.assertIsNone(self.client.post("/api/products/P057/fit", json={**close, "hip_cm": 55}).json()["size"])
        self.assertEqual(409, self.client.post("/api/products/P002/fit", json=close).status_code)

    def test_long_catalog_pieces_allow_photo_try_on_without_a_size_chart(self):
        response = self.client.get("/api/products?available=false&try_on=true").json()
        items = {item["id"]: item for item in response["products"]}
        self.assertEqual(33, len(items))
        self.assertEqual({"abaya", "dress", "kurta", "top"}, set(response["categories"]))
        self.assertNotIn("P061", items)
        for product_id in ("P060", "P003", "P001"):
            self.assertTrue(items[product_id]["try_on"])
            self.assertFalse(items[product_id]["has_size_chart"])
            self.assertEqual([], items[product_id]["variants"])
            self.assertEqual(415, self.client.post(f"/api/products/{product_id}/try-on", content=b"invalid").status_code)
        self.assertEqual(409, self.client.post("/api/products/P061/try-on").status_code)

    def test_long_garment_hem_uses_knee_and_ankle_landmarks(self):
        pose = [SimpleNamespace(visibility=0) for _ in pose_api.PoseLandmark]
        for side, x in (("LEFT", .37), ("RIGHT", .63)):
            for landmark, y in (("SHOULDER", .24), ("HIP", .49), ("KNEE", .70), ("ANKLE", .94)):
                pose[pose_api.PoseLandmark[f"{side}_{landmark}"].value] = SimpleNamespace(x=x, y=y, visibility=1)
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        cutout = np.full((100, 42, 4), 255, dtype=np.uint8)

        hems = {}
        for garment in ("kurta", "dress", "abaya"):
            _, alpha = composite_garment(frame, pose, cutout, catalog_style=garment)
            hems[garment] = int(np.nonzero(alpha > .5)[0].max())
            self.assertFalse(alpha[:20].any())
        self.assertAlmostEqual(139, hems["kurta"], delta=4)
        self.assertAlmostEqual(164, hems["dress"], delta=4)
        self.assertAlmostEqual(185, hems["abaya"], delta=4)

        pose[pose_api.PoseLandmark.LEFT_ANKLE.value].visibility = 0
        with self.assertRaisesRegex(PhotoPoseError, "both ankles"):
            composite_garment(frame, pose, cutout, catalog_style="abaya")

    def register(self, client, *, seller_name=None, community="Christian", headers=None):
        return client.post("/api/account/register", headers=headers, json={
            "name": "Demo Shopper", "email": "account@example.com", "password": "example-password",
            "community": community, "language": "hi", "seller_name": seller_name,
        })

    def test_account_persists_language_community_and_separate_bag(self):
        self.assertEqual(401, self.client.patch("/api/account", json={"community": "Sikh", "language": "hi"}).status_code)
        registration = self.register(self.client)
        self.assertEqual(201, registration.status_code)
        self.assertIn("HttpOnly", registration.headers["set-cookie"])
        self.assertNotIn("token", registration.json())
        self.assertEqual(409, self.register(self.client).status_code)
        self.assertEqual("hi", self.client.get("/api/account").json()["account"]["language"])
        catalog = self.client.get("/api/products?available=false").json()
        self.assertEqual({"Christian", "All"}, {item["community"] for item in catalog["products"]})
        self.assertEqual({"Christian"}, {item["community"] for item in self.client.get("/api/festivals").json()["festivals"]})
        self.assertEqual(1, self.update(self.client, "P101", "One size", 1).json()["count"])
        self.client.post("/api/account/logout")
        self.assertEqual(0, self.client.get("/api/cart").json()["count"])
        self.assertIsNone(self.client.get("/api/account").json()["account"])
        login = self.client.post("/api/account/login", json={
            "email": "ACCOUNT@example.com", "password": "example-password",
        })
        self.assertEqual(200, login.status_code)
        self.assertEqual(1, self.client.get("/api/cart").json()["count"])
        self.assertEqual("Sikh", self.client.patch("/api/account", json={
            "community": "Sikh", "language": "en",
        }).json()["account"]["community"])

    def test_verification_requires_reviewer_and_is_scoped(self):
        self.assertEqual(401, self.client.get("/api/seller/verifications").status_code)
        self.assertEqual(201, self.register(self.client, seller_name="Studio Sample").status_code)
        endpoint = "/api/seller/verifications"
        submission = {"community": "Sikh", "product_id": "P101", "evidence": "https://example.com/ownership"}
        self.assertEqual(409, self.client.post(endpoint, json=submission).status_code)
        submission.update(community="Christian")
        pending = self.client.post(endpoint, json=submission)
        self.assertEqual(201, pending.status_code)
        review_id = pending.json()["verifications"][0]["id"]
        self.assertIsNone(self.client.get("/api/products/P101").json()["seller"])
        other = self.client_for_session()
        path = f"/api/reviewer/verifications/{review_id}"
        with patch.dict("os.environ", {"VIRTUALWEAR_ADMIN_TOKEN": "test-review-token"}):
            self.assertEqual(403, other.patch(path, json={"status": "approved"}).status_code)
            self.assertEqual(200, other.patch(path, json={"status": "approved"},
                                             headers={"X-Admin-Token": "test-review-token"}).status_code)
        self.assertEqual({"name": "Studio Sample", "communities": ["Christian"]},
                         other.get("/api/products/P101").json()["seller"])

    def test_festival_price_reaches_cart_and_checkout(self):
        with patch("src.commerce.api.today_in_store", return_value=date(2026, 12, 10)), patch(
            "src.commerce.store.today_in_store", return_value=date(2026, 12, 10)
        ):
            festival = self.client.get("/api/festivals?community=Christian").json()["festivals"][0]
            self.assertEqual(("christmas", "active"), (festival["tag"], festival["status"]))
            product = self.client.get("/api/products/P101").json()
            self.assertEqual(584, product["price"])
            self.assertEqual(649, product["offer"]["original_price"])
            self.assertEqual(584, self.update(self.client, "P101", "One size", 1).json()["total"])
            self.assertEqual(584, self.checkout(self.client).json()["total"])
        with patch("src.commerce.api.today_in_store", return_value=date(2026, 12, 27)):
            self.assertIsNone(self.client.get("/api/products/P101").json()["offer"])

    def test_native_guest_and_bearer_sessions(self):
        with patch.dict("os.environ", {"VIRTUALWEAR_NATIVE_CLIENT": "1"}):
            app = create_app(self.database)
        native = {"Origin": "capacitor://localhost", "X-VirtualWear-Client": "native"}
        with TestClient(app) as client:
            preflight = client.options("/api/cart", headers={
                "Origin": native["Origin"], "Access-Control-Request-Method": "PUT",
                "Access-Control-Request-Headers": "X-Shopper-Session, X-VirtualWear-Client",
            })
            self.assertEqual(native["Origin"], preflight.headers["access-control-allow-origin"])
            cart = client.get("/api/cart", headers=native)
            native["X-Shopper-Session"] = cart.headers["X-Shopper-Session"]
            self.assertEqual(1, client.put("/api/cart/items", headers=native, json={
                "product_id": "P057", "size": "M", "quantity": 1,
            }).json()["count"])
            self.assertEqual(1, client.get("/api/cart", headers=native).json()["count"])
            response = self.register(client, headers=native)
            self.assertNotIn("set-cookie", response.headers)
            native["Authorization"] = "Bearer " + response.json()["token"]
            self.assertEqual("Christian", client.get("/api/account", headers=native).json()["account"]["community"])
            self.assertEqual(0, client.get("/api/cart", headers=native).json()["count"])
            client.post("/api/account/logout", headers=native)
            self.assertIsNone(client.get("/api/account", headers=native).json()["account"])

    def test_bags_are_isolated_and_checkout_is_idempotent(self):
        other = self.client_for_session()
        self.assertEqual(1, self.update(self.client, "P057", "M", 1, "add").json()["count"])
        self.assertEqual(2, self.update(self.client, "P057", "M", 1, "add").json()["count"])
        self.assertEqual(0, other.get("/api/cart").json()["count"])
        first = self.checkout(self.client)
        retry = self.checkout(self.client)
        self.assertEqual(201, first.status_code)
        self.assertEqual(first.json(), retry.json())
        self.assertEqual(1598, first.json()["total"])
        self.assertEqual(0, self.client.get("/api/cart").json()["count"])
        with closing(sqlite3.connect(self.database)) as db:
            self.assertEqual((15,), db.execute("SELECT stock FROM inventory WHERE product_id='P057' AND size='M'").fetchone())
            self.assertEqual((1,), db.execute("SELECT COUNT(*) FROM orders").fetchone())

    def test_stock_conflict_rolls_back_the_whole_order(self):
        other = self.client_for_session()
        self.assertEqual(200, self.update(self.client, "P056", "S", 2).status_code)
        self.assertEqual(200, self.update(self.client, "P059", "XL", 5).status_code)
        self.assertEqual(200, self.update(other, "P059", "XL", 5).status_code)
        self.assertEqual(201, self.checkout(other).status_code)
        self.assertEqual(409, self.checkout(self.client).status_code)
        self.assertEqual(7, self.client.get("/api/cart").json()["count"])
        self.assertEqual(8, self.client.get("/api/products/P056").json()["variants"][0]["stock"])

    def test_try_on_validation_and_private_response(self):
        url = "/api/products/P057/try-on?height_cm=170"
        self.assertEqual(415, self.client.post(url, content=b"text").status_code)
        self.assertEqual(422, self.client.post(url, headers={"Content-Type": "image/png"}, content=b"bad").status_code)
        self.assertEqual(413, self.client.post(url, headers={"Content-Type": "image/png"}, content=b"x" * (8 * 1024 * 1024 + 1)).status_code)
        with patch("src.commerce.api.render", return_value={"preview": "test"}) as render:
            response = self.client.post(url, headers={"Content-Type": "image/png"}, content=b"image")
            self.assertEqual("private, no-store", response.headers["Cache-Control"])
            self.assertEqual({"preview": "test"}, response.json())
            self.assertEqual(b"image", render.call_args.args[0])
            self.assertEqual("P057", render.call_args.args[1].id)
            self.assertEqual(170, render.call_args.args[2])


class AssignmentRecommendationTests(unittest.TestCase):
    def test_top_ten_use_an_explicit_community_and_purchase_metadata(self):
        results = recommend_products({
            "community": "Muslim",
            "preferred_categories": ["abaya", "headwear"],
            "price_range": [100, 2500],
            "past_purchases": ["P060"],
        })
        self.assertEqual(10, len(results))
        self.assertEqual({"Muslim"}, {item["community"] for item in results})
        self.assertTrue(all(100 <= item["price"] <= 2500 and item["explanation"] for item in results))
        self.assertIn("black", next(item["explanation"] for item in results if item["product_id"] == "P060"))


if __name__ == "__main__":
    unittest.main()
