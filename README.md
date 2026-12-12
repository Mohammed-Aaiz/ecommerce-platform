# VirtualWear

A multi-community marketplace demo with photo-based virtual try-on. Shoppers can browse 110 products with individual images, explore community and festival collections, and preview 33 garments on their own photo. The React storefront also powers the Capacitor projects for Android and iOS.

- **Shopping** covers account preferences, English and Hindi, community-scoped seller verification, festival pricing, recommendations, and demo checkout.
- **Fitting room** supports abayas, dresses, kurtas, and selected tops. Four garments have illustrative size charts for manual and photo-based sizing.
- **Python demos** cover garment overlay, body measurement, community recommendations, and the bonus garment classifier.

## Tech stack

- React, TypeScript, and Vite for the responsive storefront
- Capacitor for the Android and iOS applications
- FastAPI and SQLite for shopper profiles, seller verification, inventory, carts, and demo orders
- MediaPipe Pose, rembg, OpenCV, and NumPy for the Python try-on and measurement demos
- pandas and scikit-learn for the catalog and recommendation demos
- Optional PyTorch and TorchVision for the bonus classifier, with ONNX Runtime for the optional research refiner

## Run on Windows

Use Python 3.11 and Node 22. From the repository root, install dependencies, build the storefront, and start FastAPI.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Push-Location web
npm.cmd ci
npm.cmd run build
Pop-Location

.\.venv\Scripts\python.exe -m uvicorn src.commerce.api:app --host 127.0.0.1 --port 8530
```

Open [the storefront](http://127.0.0.1:8530) or [the API docs](http://127.0.0.1:8530/docs). For frontend development, run `npm.cmd run dev` from `web` while the API runs on port 8530. Vite proxies API and product image requests.

### Try a garment

1. Open **Collection** and select **Try-on available** to include eligible browse-only items. You can also open **Fitting room** directly.
2. Open a product such as **Embroidered Abaya**, **Gold Trim A-Line Dress**, or **Midnight Embroidered Kurta**, then select **Try it on**.
3. Upload a front-facing, full-body JPEG or PNG up to 8 MB. Keep both knees and ankles visible, then select **Generate preview**. The model download may make the first preview slower.
4. To try sizing, switch to **Black Kurta**, **Red T-Shirt**, **Blue Shirt**, or **White Tee**. Enter your height for a photo-based suggestion or use **Manual sizing**.

| Garment category | Photo previews |
| --- | ---: |
| Abayas | 9 |
| Dresses | 8 |
| Kurtas | 13 |
| Tops | 3 |

Stock and try-on eligibility are separate. Clear **In stock only** to browse the full catalog, or use `GET /api/products?available=false&try_on=true` to list all previewable products.

## Community shopping

- Create an account from **Sign in** and choose a storefront community, or select **Explore all**. The preference drives the default catalog, categories, recommendations, and festival collections. Use the community buttons to browse another storefront temporarily and the account panel to change your saved choice.
- English and Hindi cover the main interface, including signup, catalog controls, product actions, checkout, and the fitting room. Use the header language selector or set a language at signup. Catalog entries and API-provided reason and error text are authored in English.
- `data/festivals.json` holds dated demo campaigns for Ramadan, Eid, Diwali, Christmas, Easter, Gurpurab, Vaisakhi, and Vesak. Dates represent a merchandising calendar in Indian Standard Time. Active campaigns discount products in the matching community and tag. Overlapping campaigns apply the highest discount. The API calculates the checkout price.
- `data/products.csv` has 110 demonstration products with individual images. Sixteen have seeded inventory. The four original garments have illustrative size charts, and 29 additional abayas, dresses, and kurtas support photo previews. Select **Try-on available** to see eligible products, including items that are available to browse only. The 106 AI-generated catalog illustrations are stored under `asset/catalog/`.
- `data/demo_inventory.csv` seeds SQLite stock for the prepared products. Changing the fixture affects new databases. The default runtime database is `instance/store.sqlite3`. Set `VIRTUALWEAR_DB` to use an isolated database.
- Guest and account bags are independent. Signing in restores the account bag. The API validates stock and calculates totals. Checkout atomically updates inventory, writes the order, and clears the bag. Retrying the same checkout request ID returns its original receipt.
- Checkout creates a **demo order**. It does not charge or ship anything. Use dummy contact information. Local order records are stored in the database.

### Verify a seller

1. Sign up with a shop name. Open **Seller verification** in the account panel and submit a community, a catalog product code, and an HTTPS link to your evidence. Product details show the code.
2. Configure a private `VIRTUALWEAR_ADMIN_TOKEN` on the server. Open **Reviewer access** from the account panel, enter the token and load requests. Review the seller and product evidence and select **Approve** or **Reject**.
3. An approved product displays the seller's name and approved community. A shopper browsing another community does not see a badge for that scope. Rejected submissions can be corrected and submitted again.

This demonstration uses manual review and existing catalog entries. It has no identity-verification provider or seller listing editor. The reviewer token is never saved in the app. Production auth would need email ownership verification, password recovery, abuse controls, and individual reviewer accounts with an audit trail.

## Run the mobile app

The native projects live in `web/android` and `web/ios`. Use an API endpoint that your phone can reach over HTTPS. Start FastAPI with `VIRTUALWEAR_NATIVE_CLIENT=1` and `VIRTUALWEAR_SECURE_COOKIES=1`. The first setting allows requests from the two packaged WebView origins. The second enables secure account and guest cookies for the HTTPS web storefront.

From `web`, with Node 22 and installed dependencies:

```powershell
$env:VITE_API_ORIGIN = 'https://api.your-domain.example'
npm.cmd run build:mobile
npx.cmd cap open android
```

Android Studio needs JDK 21 and SDK 35. Select a device or emulator and run the app. For iOS, use macOS with Xcode and CocoaPods. Run `npm run build:mobile` and `npx cap open ios`, choose a signing team, then run on a simulator or device. Both apps use the system photo picker and the same FastAPI endpoints as the web client. Build outputs stay out of Git.

## Recommendations

The storefront uses a logistic model that ranks by garment type, style-tag overlap, community match, rating, and budget headroom. Selected-community and budget limits apply before scoring. The storefront also includes shared products.

```powershell
.\.venv\Scripts\python.exe -m src.commerce.train_ranker
```

The training script generated 133,206 preference–product examples from catalog metadata and weak rule-based labels. It evaluated on 27 held-out product IDs, then fit the shipped model on all 110 products. The held-out average precision was 0.9257 against the rule-based labels. Shopper relevance requires separate evaluation. [Model weights and evaluation](models/catalog_ranker.json)

Retrain after changing the catalog or scoring features. No purchase history, clickstream, or user measurements were used to train the model.

## Assignment demos

Run these commands from the repository root. Supply a clear, front-facing full-body photo you have permission to use and a front-facing flat-lay product photo. The first try-on run may download the rembg model.

### 1. Garment try-on

```powershell
.\.venv\Scripts\python.exe -m src.tryon.engine --person path/to/person.jpg --garment asset/red.jpg --garment-type top --output outputs/try-on.png
```

The script removes both backgrounds, detects shoulder and hip landmarks, and saves the warped overlay as a PNG. The garment-type option accepts `top`, `dress`, `abaya`, `kurta`, and `full_length`. The storefront uses a separate in-memory preview that preserves the original scene.

### 2. Body measurement estimation

```powershell
.\.venv\Scripts\python.exe -m src.measurement.body_measure --image path/to/person.jpg --height-cm 165
```

The same module exposes `estimate_measurements(image_path, reference_height_cm)`. It returns `shoulder_width`, `torso_length`, and `hip_width` formatted in centimeters, plus an `S`, `M`, `L`, or `XL` suggestion. Widths are estimates from a single view. The CLI uses illustrative thresholds.

### 3. Community recommendations

```powershell
.\.venv\Scripts\python.exe -m src.recommendation.recommender
```

The demo uses the CSV columns `product_id`, `name`, `community`, `category`, `price`, `rating`, and `tags`. Call `recommend_products(profile)` with a profile like the one below. The engine restricts candidates to the selected community and price range, combines TF-IDF cosine similarity on categories and tags with rating and an explicit category match, then returns up to ten products with explanations.

```json
{
  "community": "Muslim",
  "preferred_categories": ["abaya", "headwear"],
  "price_range": [100, 2500],
  "past_purchases": ["Embroidered Abaya", "cotton"]
}
```

Earlier purchases can be catalog IDs, product names, or tags. The standalone command also accepts a JSON profile with `--profile-json`.

### 4. Bonus garment classifier

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m src.tryon.garment_classifier --image asset/red.jpg
```

The classifier maps ImageNet-pretrained MobileNetV3 predictions to Top, Bottom, Full Length, Headwear, or Accessory. It reports a class, confidence score, and method. The score is uncalibrated. The output identifies any shape-based fallback.

## Sizing and try-on

- The fitting room accepts a front-facing JPEG or PNG up to 8 MB. It decodes and resizes the photo in memory.
- Pretrained MediaPipe Pose supplies landmarks. A prepared mask isolates the kurta in its on-model catalog photo. The other garments use cached U²-Net foreground masks. The first preview for a flat garment may download the U²-Net weights to the local model cache.
- The renderer places the garment on the shopper's photo and can preserve foreground forearms when the pose landmarks support it. The API returns an encoded copy of the input image and the generated preview for comparison. It marks the response `Cache-Control: private, no-store` and processes both images in memory.
- The same fit check handles manually entered widths and photo estimates calibrated against supplied height. If required landmarks are hidden, the preview may still work and the photo size estimate is omitted. Chart thresholds and fit allowances are illustrative. Supplier charts and real measurements are needed to validate sizing.
- Catalog kurtas align around the knee, dresses around the calf or ankle for maxi styles, and abayas near the ankles. The renderer uses visible leg landmarks to set the hem. Items without a size chart still support photo previews. Use a front-facing full-body photo with your legs visible. The 2D overlay can leave parts of the original clothing visible, especially around the sleeves and feet.

### Fine-tuned try-on research comparison

A 23,203-parameter renderer fine-tunes the first three feature blocks of ImageNet-pretrained MobileNetV3-small and learns an RGB residual from real paired photos. The output is constrained to the existing garment mask, so it can refine color and shading while preserving the scene outside that mask. The model is an upper-body renderer for tops. Its training pairs come from VITON-HD, which uses front-view photographs of women wearing tops. [VITON-HD paper and non-commercial license](https://github.com/shadow2496/VITON-HD)

For local non-commercial research, reproduce the ONNX checkpoint with the commands below or supply an existing copy you are authorized to use. The application looks for `models/tryon_refiner_viton_hd.onnx` by default. Set `VIRTUALWEAR_TRYON_MODEL` to load it from another path. With the checkpoint in place, start the storefront with the flag below and generate a preview for a top. **Compare renderers** shows both results, and **Show original** brings back the input photo. The standard storefront uses the pose-guided renderer.

```powershell
$env:VIRTUALWEAR_RESEARCH_TRYON = '1'
.\.venv\Scripts\python.exe -m uvicorn src.commerce.api:app --host 127.0.0.1 --port 8530
```

The benchmark compares both renderers on 160 held-out, real garment/person pairs. It neutralizes the labeled garment pixels in the person inputs so the model cannot simply copy them. In the garment region, MAE fell from 0.103845 to 0.096903 (6.7%), with lower error in 128 pairs and higher error in 32. The evaluation script creates a local comparison sheet with regressions and improvements. Arbitrary uploads, garment drape, and size accuracy require separate evaluation. [Evaluation report](models/tryon_refiner_evaluation.json)

To reproduce the mask-matched experiment, install the training-only dependencies, then run the following commands from the repository root. The download script retrieves pinned parquet shards and uses byte ranges for the training parsing maps. Images, intermediate arrays, and licensed weights stay in the local workspace.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install onnx==1.17.0 pyarrow==23.0.1
$vwData = 'instance/tryon-training'
$vwMatched = "$vwData/matched"
.\.venv\Scripts\python.exe -m src.commerce.download_tryon_pairs
.\.venv\Scripts\python.exe -m src.commerce.fetch_tryon_parsing
.\.venv\Scripts\python.exe -m src.commerce.prepare_tryon_pairs "$vwData/train-00000-of-00008-6453a8909f0bec19.parquet" "$vwMatched/train.npz" --count 640 --seed 174 --parse-archive "$vwData/viton-hd-original-parsing.zip"
.\.venv\Scripts\python.exe -m src.commerce.prepare_tryon_pairs "$vwData/train-00007-of-00008-89e4bafae18c9c43.parquet" "$vwMatched/validation.npz" --count 100 --seed 175 --parse-archive "$vwData/viton-hd-original-parsing.zip"
.\.venv\Scripts\python.exe -m src.commerce.prepare_tryon_pairs "$vwData/official-test-second.parquet" "$vwMatched/test.npz" --count 160 --seed 177
.\.venv\Scripts\python.exe -m src.commerce.train_tryon_refiner --data $vwMatched
.\.venv\Scripts\python.exe -m src.commerce.evaluate_tryon_refiner --data $vwMatched
```

## Checks

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest -v TEST
Push-Location web
npm.cmd run build
Pop-Location
```

For an HTTPS deployment, set `VIRTUALWEAR_SECURE_COOKIES=1` and use a durable private database location. The repository is a demo storefront and has no payment processor or fulfillment integration.

## Assignment questions

### 1. What approach did you take for garment overlay and why?

The Python CLI cuts out the person and the product with rembg and detects the shoulders and hips with MediaPipe. OpenCV computes a perspective transform from the product bounds to a quadrilateral around the torso. Longer garments extend that quadrilateral below the hips. Alpha compositing places the warped product onto the person. Each stage is inspectable and runs locally on CPU.

### 2. What were the biggest challenges you faced?

The main challenge was matching a flat garment to a moving body using a few visible joints. Hands can overlap the torso, garment photos may already contain another person, and the camera changes apparent body proportions. The storefront restores visible forearms where landmarks support it. The research experiment used comparable garment masks for training and testing so the model learned from an input that hid the target garment.

### 3. What does not work well in your current solution?

Side angles, cropped photos, loose garments, and overlapping limbs can yield poor alignment or no result. The planar warp has limited control over sleeve drape and garment shape. Pose-derived widths are sensitive to camera angle and clothing thickness. The size charts are illustrative. The research refiner worsened garment-region error on 32 of 160 held-out pairs and its benchmark used frontal upper-body garments.

### 4. If you had two weeks instead of 72 hours, what would you build differently?

I would use separate torso and sleeve masks with piecewise warping, then benchmark logo preservation, occlusion, and latency across tops, dresses, abayas, and kurtas. I would collect consented fit measurements and supplier size charts. For the marketplace, I would test the onboarding and fit flows on physical phones, add a community-specific seller audit trail, and give catalog editors a workflow for translated descriptions and local campaign dates.

### 5. What production-grade models would you use for real deployment?

I would benchmark VITON-HD as a high-resolution baseline and evaluate DCI-VTON and IDM-VTON for garment-conditioned inpainting. I would compare garment texture, identity preservation, latency, and failure rate on representative photos before selecting one. A production rollout would require data and checkpoints licensed for its intended use. [VITON-HD](https://github.com/shadow2496/VITON-HD) · [DCI-VTON](https://github.com/bcmi/DCI-VTON-Virtual-Try-On) · [IDM-VTON](https://github.com/yisol/IDM-VTON)

## Design references

The storefront uses category-led navigation, community and festival collections, a product image panel beside size selection, and editorial photos. The visual identity uses Deep Navy `#0D1B2A`, gold `#C9A84C`, warm background `#F9F7F4`, white surfaces, Playfair Display headings, and Inter body text. [Nykaa category navigation](https://www.nykaa.com/skin/c/8377) · [Noon Ramadan collection](https://www.noon.com/uae-en/ramadan-sale-offers-uae/) · [Myntra product details](https://www.myntra.com/kurtas/w/w-straight-cotton-kurta/11369752/buy) · [AJIO editorial collection](https://www.ajio.com/s/women-the-party-edit)

## Repository layout

| Path | Contents |
| --- | --- |
| [`web/`](web/) | React storefront and Capacitor platform projects |
| [`src/commerce/`](src/commerce/) | FastAPI routes, shopping services, try-on renderer, and model experiments |
| [`src/tryon/`](src/tryon/), [`src/measurement/`](src/measurement/), [`src/recommendation/`](src/recommendation/) | Standalone assignment demos |
| [`data/`](data/), [`asset/`](asset/) | Catalog, stock seed, festival campaigns, and product images |
| [`models/`](models/) | Recommendation weights and research evaluation results |
| [`TEST.py`](TEST.py) | Automated storefront and model checks |

The standard demo runs without the research checkpoint. Git ignores local databases, shopper photos, generated previews, training data, and the research checkpoint.
