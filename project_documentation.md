# FormScanner OCR — Complete Technical Documentation

## 1. Project Overview

**FormScanner OCR** is an automated data extraction pipeline and local review web application built for **Nisarg Form (Nov 2025)** — a multi-page Hindi feedback form filled out by respondents using pen on paper and scanned/photographed into PDFs.

The system converts PDF pages into high-resolution images, aligns each scanned page to a blank reference template, decodes a pasted QR sticker to identify the respondent via an external IAM API, detects ticked checkboxes and circled 1–10 ratings locally using OpenCV, transcribes handwritten Hindi/English free-text feedback (`P2_Q14`) via Google Cloud Vision API (with local EasyOCR fallback), flags ambiguous/missing fields, and outputs structured data to either `output.csv` (CLI) or an interactive side-by-side review UI (`app.py`).

### Extracted Schema (33 Columns in `CSV_COLUMNS`)

| Category | Fields | Count | Extraction Method |
| :--- | :--- | :---: | :--- |
| **Metadata** | `Source_File`, `User_ID` | 2 | Filename + QR code (`detect_qr.py`) |
| **Respondent Profile** | `Date`, `Khoji_No`, `City`, `Name` | 4 | `Name` & `City` fetched from IAM API using `User_ID` (`Date` & `Khoji_No` currently left blank) |
| **Page 1 Checkboxes** | `P1_Q1`, `P1_Q2` | 2 | OpenCV template subtraction (`read_checkbox`) |
| **Page 1 Scale (1–10)** | `P1_Q3` – `P1_Q12` | 10 | OpenCV flat-field + Black-Hat + contour analysis (`read_circled_number`) |
| **Page 2 Scale (1–10)** | `P2_Q1` – `P2_Q13` | 13 | OpenCV flat-field + Black-Hat + contour analysis (`read_circled_number`) |
| **Page 2 Free Text** | `P2_Q14` | 1 | Google Cloud Vision `DOCUMENT_TEXT_DETECTION` + spatial reading order (EasyOCR fallback) |
| **Quality Assurance** | `Flagged_Fields` | 1 | Automated rule checks (unanswered, double-marked, both boxes ticked) |

> **Note:** Although `config.py` defines coordinates for Page 3 (`PAGE3_*`), the active `extract_form()` pipeline in `main.py` processes **Page 1 and Page 2** (33 CSV columns total).

---

## 2. System Architecture & End-to-End Flow

```mermaid
flowchart TD
    A["Input PDF (CLI: main.py or Web UI: app.py)"] --> B["pdf_to_images() at 3x Zoom (1786 x 2526 px)"]
    B --> C["Page 1 Raw Image"]
    B --> D["Page 1 & Page 2 vs Blank Template (Nisarg form_Nov 2025.pdf)"]

    C --> E["detect_qr.py: Top-Right ROI QR Scan (zxing-cpp -> pyzbar -> OpenCV -> EasyOCR F-XXXX fallback)"]
    E --> F["fetch_user_profile(): HappyThoughts IAM API"]
    F --> G["Populate User_ID, Name, City"]

    D --> H["align.py: ORB (3000 features) + BFMatcher + RANSAC Homography -> warpPerspective"]
    H --> I["Page 1 Aligned (p1)"]
    H --> J["Page 2 Aligned (p2)"]

    I --> K["detect.py: read_checkbox() for P1_Q1, P1_Q2"]
    I --> L["detect.py: read_circled_number() for P1_Q3..P1_Q12"]
    J --> M["detect.py: read_circled_number() for P2_Q1..P2_Q13"]
    J --> N["detect.py: read_q14_google_vision() for P2_Q14 + q14_crop preview"]

    G & K & L & M & N --> O["Flagging Engine (Unanswered / Double Marks)"]
    O --> P["CLI: append_to_csv() -> output.csv / output_backup.csv"]
    O --> Q["Web UI: JSON -> templates/index.html Review & Client CSV Download"]
```

---

## 3. Technology Stack & Dependencies

Defined in `requirements.txt` and runtime imports:

* **Python 3** (UTF-8 `stdout`/`stderr` forced on Windows for Devanagari logging)
* **PyMuPDF (`fitz >= 1.23.0`)**: Renders PDF pages into BGR/PNG images (`3x` zoom for processing, `2x` zoom for browser preview).
* **OpenCV (`opencv-python >= 4.8.0`)**: ORB feature alignment, homography warping, morphological operations (Black-Hat, dilation, opening), template subtraction, and contour detection.
* **NumPy (`>= 1.24.0`) & Pandas (`>= 2.0.0`)**: Pixel array math and CSV/DataFrame management (`utf-8-sig` encoding for Excel compatibility).
* **QR Decoding**:
  * Primary: `zxing-cpp` (if installed — most robust on scanned stickers)
  * Secondary: `pyzbar` (optional)
  * Built-in: `cv2.QRCodeDetector`
  * Damaged-QR Fallback: `easyocr` (English) regex for `F-XXXX` sticker serials.
* **OCR Engines**:
  * **Primary for `P2_Q14`**: Google Cloud Vision API (`DOCUMENT_TEXT_DETECTION`) via `google-cloud-vision` SDK (`service_account.json` / `GOOGLE_APPLICATION_CREDENTIALS`) or REST API (`GOOGLE_VISION_API_KEY`).
  * **Fallback**: Local `easyocr >= 1.7.0` (`['hi', 'en']` for Hindi+English, `['en']` for headers/stickers).
* **Web Framework**: **Flask (`>= 2.0.0`)** serving `templates/index.html` on `http://127.0.0.1:5002`.

---

## 4. Module-by-Module Technical Breakdown

### 4.1 `config.py` — Coordinate Registry & Credentials
All bounding boxes are `(x1, y1, x2, y2)` pixel coordinates calibrated for **`ZOOM = 3`**, which renders A4 pages at **`1786 x 2526` px**.

* **Credentials**:
  * `GOOGLE_SERVICE_ACCOUNT_PATH`: Defaults to `GOOGLE_APPLICATION_CREDENTIALS` env var or `"service_account.json"`.
  * `GOOGLE_VISION_API_KEY`: Defaults to `GOOGLE_VISION_API_KEY` env var (empty string if unset).
* **Page 1 Coordinates**:
  * Checkboxes: `PAGE1_Q1_HAN_BOX`, `PAGE1_Q1_NA_BOX`, `PAGE1_Q2_HAN_BOX`, `PAGE1_Q2_NA_BOX`
  * Scale rows (1–10): `PAGE1_Q3_ROW` through `PAGE1_Q12_ROW` (`x: 170..1445`)
* **Page 2 Coordinates**:
  * Scale rows (1–13): `PAGE2_Q1_ROW` through `PAGE2_Q13_ROW` (`x: 170..1445`)
  * Free-text feedback: `PAGE2_Q14_TEXT = (140, 2225, 1650, 2390)`
* **Page 3 Coordinates**: Defined (`PAGE3_DATE`..`PAGE3_Q12_ROW`), currently unused in `main.py`.

---

### 4.2 `align.py` — PDF Rendering & Page Registration
Corrects scanning skew, rotation, translation, and scale differences so fixed coordinates in `config.py` land on the right regions.

1. **`pdf_to_images(pdf_path, zoom=ZOOM)`**:
   * Opens PDF with `fitz.open()` and renders each page using `fitz.Matrix(3, 3)`.
   * Converts RGB/RGBA pixmap buffers to OpenCV BGR arrays.
2. **`align_page(filled_img, template_img)`**:
   * Converts both images to grayscale.
   * Detects up to **3,000 ORB keypoints** (`cv2.ORB_create(nfeatures=3000)`).
   * Matches descriptors with `cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)`, sorts by distance, and keeps the top `min(200, len(matches))` matches.
   * Computes a perspective transform using `cv2.findHomography(..., cv2.RANSAC, 5.0)` and warps the filled page via `cv2.warpPerspective()`.
   * **Fallback**: If `< 10` keypoints, `< 10` good matches, or homography fails (`M is None`), logs a `[WARN]` and falls back to `cv2.resize(filled_img, (w_tmpl, h_tmpl))` (which does **not** correct skew/shift).

---

### 4.3 `detect_qr.py` — QR Code & Sticker ID Extraction
Runs on the **raw (unwarped) Page 1 image** (`p1_raw`) so alignment distortion never corrupts the QR matrix.

1. **ROI Cropping**: Searches the top-right quadrant:
   * `QR_ROI_TOP = 0.00`, `QR_ROI_BOTTOM = 0.25`
   * `QR_ROI_LEFT = 0.50`, `QR_ROI_RIGHT = 1.00`
2. **Multi-Variant Preprocessing (`_preprocess_for_qr`)**:
   * Pads with 30 px white border.
   * Rotates across 11 angles: `[0, -5, -3, -2, 2, 3, 5, -8, 8, -12, 12]` degrees.
   * For each angle, generates: raw grayscale, CLAHE (`clipLimit=3.0, tileGridSize=(8,8)`), and Otsu binary threshold.
   * Also appends a `2x` bicubic upscaled variant.
3. **Decoder Cascade (`extract_qr_raw`)**:
   * Tries `zxingcpp.read_barcodes()` → `pyzbar.decode()` → `cv2.QRCodeDetector().detectAndDecode()`.
4. **UUID Parsing (`_parse_user_id`)**:
   * Extracts UUID from key-value format like `user_ids=0de859c7-...` or returns raw string.
5. **Damaged QR Fallback (`extract_qr_user_id`)**:
   * If all QR decoders fail, runs English EasyOCR on the ROI looking for `\b([A-Z]-\d{4})\b` (e.g. `F-0002`) and returns `"QR_DAMAGED (Found: F-0002)"`.

---

### 4.4 `detect.py` — Field Extraction Algorithms

#### A. Yes/No Checkboxes (`read_checkbox`)
* Crops the interior of `han_bbox` and `na_bbox` with a **6 px inward margin** (`y1+6:y2-6, x1+6:x2-6`) to avoid pre-printed box borders.
* Subtracts the blank template crop (`cv2.absdiff`), thresholds at `35`, and applies `2x2` morphological opening to remove noise.
* **Decision thresholds** (count of foreground ink pixels):
  * Both `< 150` → `""` (unanswered)
  * Both `>= 380` and `abs(han_score - na_score) < 40` → `"Yes, No"` (double-marked)
  * Otherwise returns `"Yes"` or `"No"` for the higher ink count.

#### B. Circled 1–10 Scale Questions (`read_circled_number`)
Handles varying paper brightness and pen thickness without relying solely on raw pixel subtraction:
1. **Flat-field illumination correction**: Estimates local background with `cv2.medianBlur(gray_filled, 31)` and divides (`cv2.divide(gray_filled, bg, scale=255.0)`).
2. **Black-Hat morphology**: Extracts dark ink strokes using a `15x15` elliptical kernel (`cv2.MORPH_BLACKHAT`).
3. **Binarization & Dilation**: Thresholds at `25` and dilates (`5x5` ellipse, 2 iterations) to close gaps in hand-drawn circles.
4. **Contour Filtering & Slot Mapping**:
   * Rejects lighting blobs larger than `35%` of row area.
   * Maps contour centroid `cx` to slots `1–10` using calibrated template ratios:
     * `NUM_START_RATIO = 216 / 1275` (~0.169, center of `1`)
     * `NUM_END_RATIO = 1188 / 1275` (~0.932, center of `10`)
   * **Slot-dependent minimum area** (to ignore pre-printed Devanagari digits):
     * Slot `10` (`१०` merges into a larger blob): requires `area >= 1400`.
     * Slots `1–9`: requires `area >= 750`; if `area < 1000` or `bw < 35` or `bh < 30`, verifies against `new_ink_mask` (template subtraction `diff > 55` & darker than template, requiring `slot_ink >= 120`).
   * Returns single number `"7"`, comma-separated `"4, 9"` if multiple circled, or `""` if none.

#### C. Free-Text Feedback `P2_Q14` (`read_q14_google_vision` + `reconstruct_reading_order`)
1. Crops `C.PAGE2_Q14_TEXT = (140, 2225, 1650, 2390)` from aligned Page 2 and encodes as JPEG (`quality=95`).
2. **Priority 1 — Google Cloud Vision SDK**: Uses `service_account.json` with `DOCUMENT_TEXT_DETECTION` and `language_hints=["hi", "en"]`.
3. **Priority 2 — Google Vision REST API**: Uses `GOOGLE_VISION_API_KEY` if SDK client is unavailable.
4. **Spatial Reading Order (`reconstruct_reading_order`)**: Groups word-level bounding boxes by Y-center (`line_tolerance=25` px) and sorts left-to-right (`x_min`) per line. This prevents Google Vision's layout analyzer from misreading wide-spaced Hindi handwriting as vertical columns.
5. **Priority 3 — Local EasyOCR Fallback**: Calls `read_text()` using `_reader_hi_en` if Google Vision credentials are missing or fail.

---

### 4.5 `main.py` — CLI Pipeline & External Profile Lookup

* **`fetch_user_profile(user_id)`**: Calls `https://staging.api.happythoughts.in/iam/public/user-profile/?pid={user_id}` (with SSL verification disabled and 10s timeout) to populate `Name` (`first_name + last_name`) and `City`.
* **`extract_form(filled_pdf_path, template_images)`**:
  * Aligns Page 1 & Page 2 (`align_page`), extracts QR (`p1_raw`), fetches IAM profile, extracts `P2_Q14` + base64 `q14_crop` preview, runs `P1_Q1..P1_Q2` checkboxes and `P1_Q3..P1_Q12` + `P2_Q1..P2_Q13` scale questions.
  * Computes `Flagged_Fields` for unanswered or double-marked fields.
* **`append_to_csv(row, csv_path)`**:
  * Updates existing row if `Source_File` already exists in `output.csv` (no duplicates), or appends a new row.
  * If `output.csv` is locked (e.g., open in Excel), automatically writes to `output_backup.csv`.

---

### 4.6 `app.py` & `templates/index.html` — Local Review Web UI

* **Server**: Flask app on `http://127.0.0.1:5002` (`MAX_CONTENT_LENGTH = 50 MB`).
* **Startup**: Pre-loads and caches `Nisarg form_Nov 2025.pdf` via `get_template_images()`.
* **`POST /process`**:
  * Saves uploaded PDF to a temp directory, runs `extract_form()`, renders Page 1 & Page 2 at `2x` zoom (`pdf_pages_to_base64()`), cleans up temp files, and returns JSON (`status`, `fields`, `pages`, `filename`).
* **UI Features (`templates/index.html`)**:
  * Side-by-side PDF page viewer and editable form fields.
  * Displays **Page 2 Q14 Cropped Region** (`q14_crop`) directly above the `P2_Q14` textarea for quick visual verification.
  * Highlights flagged fields and exports the reviewed CSV client-side (does not mutate `output.csv` on the server).

---

## 5. Verification & Accuracy Tools

### `check_accuracy.py`
Evaluates `output.csv` against `ground_truth.csv` (matching on `Source_File`):
* **Metrics**: QR `User_ID` match, Profile (`Name`, `City`), Checkboxes (`P1_Q1`, `P1_Q2`), Scale Questions (`Exact Match`, `Off-by-One +/- 1`, `False Double-Marks`, `Missed Circles`), and `P2_Q14` character-level Levenshtein similarity (`difflib.SequenceMatcher`).
* **Outputs**: Generates `accuracy_report.html` (interactive audit table) and `accuracy_summary.json`.

### `verify_pipeline_crops.py`
Visual debugging tool that renders aligned pages, overlays bounding boxes from `config.py`, and saves individual crop images into `pipeline_verification/<form_name>/crops/` along with `all_crops_viewer.html` to inspect alignment and crop accuracy.

---

## 6. Setup & Usage

### Installation
```bash
pip install -r requirements.txt
# Optional for best QR decoding & Google Vision SDK:
pip install zxing-cpp google-cloud-vision
```

### Credentials (Optional, for Google Cloud Vision on Q14)
* Place `service_account.json` in the project root (or set `GOOGLE_APPLICATION_CREDENTIALS`), **or**
* Set `GOOGLE_VISION_API_KEY` environment variable.
* If neither is present, `P2_Q14` automatically falls back to local EasyOCR.

### Running the Web UI (Recommended for Review)
```bash
python app.py
# Open http://localhost:5002
```

### Running the Batch CLI
```bash
# Process all PDFs in ./input/
python main.py

# Process a specific PDF
python main.py path/to/form.pdf
```

### Evaluating Accuracy
```bash
python check_accuracy.py
```

---

## 7. Known Limitations & Troubleshooting

1. **Page Alignment / Crop Shift (e.g., Q14 showing printed question text instead of answer)**:
   * **Cause**: Either `align_page()` in `align.py` failed homography/warping (or warped inaccurately due to heavy scan distortion/cropping) and fell back to `cv2.resize()`, **or** the scanned form's vertical layout differs slightly from `PAGE2_Q14_TEXT = (140, 2225, 1650, 2390)` in `config.py`.
   * **How to diagnose**: Check console logs for `[WARN] ... using resize only` and run `verify_pipeline_crops.py` to inspect `P2_Q14.png` and overlaid boxes.
2. **QR Code Not Detected / `QR_DAMAGED`**:
   * Ensure the QR sticker is in the top-right 50%–100% width, 0%–25% height region of Page 1. Install `zxing-cpp` for significantly higher scan resilience.
3. **IAM API Dependency**:
   * `Name` and `City` require network access to `staging.api.happythoughts.in`. If offline or `User_ID` is `QR_DAMAGED`, those fields remain blank.
4. **Google Vision Billing / Credentials**:
   * Only 1 API call per form (`P2_Q14`) is made. All checkboxes and 1–10 scale questions run 100% locally at zero API cost.
