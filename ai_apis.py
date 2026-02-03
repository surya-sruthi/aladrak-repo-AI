import os
import io
import re
import json
import warnings
from typing import List, Optional, Callable

import pandas as pd
import numpy as np
from openai import OpenAI

import fitz  # PyMuPDF
from PIL import Image
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from docx import Document
import zipfile
from dotenv import load_dotenv
import os
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Optional: RFQ search (CLIP) - heavy model loaded on first use
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
warnings.filterwarnings("ignore", message=".*HF Hub.*")

# ===========================
# Global config / setup
# ===========================

os.environ["OPENAI_API_KEY"] = os.environ.get(
    "OPENAI_API_KEY",
    OPENAI_API_KEY,
)

client = OpenAI()


app = FastAPI(title="AI Al-Adrak Combined APIs")


# ====================================================
# PART 1 – Document extraction API (from aladrak.py)
# ====================================================

EXTRACTION_MODEL = "gpt-4o"  # Smartest for reading PDFs/Excel


def parse_document(file_bytes: bytes, filename: str) -> str:
    """Reads PDF, Word, or Multi-tab Excel and returns a single text stream."""
    ext = os.path.splitext(filename)[1].lower()
    text_content = ""

    try:
        if ext in ['.xlsx', '.xls']:
            # sheet_name=None reads ALL sheets into a dict
            xls = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None)
            for sheet_name, df in xls.items():
                # Clean up: remove completely empty rows/cols
                df = df.dropna(how='all').fillna("")
                text_content += f"\n--- SHEET: {sheet_name} ---\n"
                text_content += df.to_string(index=False)
        
        elif ext == '.csv':
            df = pd.read_csv(io.BytesIO(file_bytes)).fillna("")
            text_content = df.to_string(index=False)

        elif ext == '.pdf':
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(file_bytes))
            for page in reader.pages:
                text = page.extract_text()
                if text: 
                    text_content += text + "\n"

        elif ext == '.docx':
            doc = Document(io.BytesIO(file_bytes))
            text_content = "\n".join([p.text for p in doc.paragraphs])
            
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error parsing file: {str(e)}")

    return text_content


def ai_extract_items(text: str) -> List[dict]:
    """Sends text chunks to OpenAI to find items/quantities."""
    # Split text into chunks (approx 10k chars) to fit context window
    chunk_size = 10000 
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    
    extracted_items = []

    print(f"Processing {len(chunks)} chunks of text...")

    for i, chunk in enumerate(chunks):
        prompt = f"""
        Analyze the Tender SOW text below. Extract ALL billable line items.
        
        RULES:
        1. Ignore page numbers, headers, or general terms like "Summary".
        2. Extract: 'description', 'quantity' (number), 'unit' (m2, nos, etc).
        3. If quantity is missing, use 0.
        
        TEXT SEGMENT:
        {chunk}

        Return JSON object with key "items":
        {{ "items": [ {{ "description": "...", "quantity": 10.5, "unit": "m2" }} ] }}
        """

        try:
            response = client.chat.completions.create(
                model=EXTRACTION_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            data = json.loads(response.choices[0].message.content)
            if "items" in data:
                extracted_items.extend(data["items"])
        except Exception as e:
            print(f"Chunk {i} failed: {e}")
            
    return extracted_items


async def process_single_file(file: UploadFile) -> dict:
    """Processes a single file and returns extraction result."""
    # Validate file type
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ['.pdf', '.xlsx', '.xls', '.docx', '.csv']:
        return {
            "filename": file.filename,
            "status": "error",
            "error": "Unsupported file type. Please upload PDF, Excel, Word, or CSV file."
        }
    try:
        # Extract text from document
        file_bytes = await file.read()
        raw_text = parse_document(file_bytes, file.filename)
        if not raw_text.strip():
            return {
                "filename": file.filename,
                "status": "error",
                "error": "Could not extract text from file"
            }
        
        # Extract items using AI
        extracted_items = ai_extract_items(raw_text)
        

        # Prepare output data
        output_data = {
            "filename": file.filename,
            "extracted_at": datetime.now().isoformat(),
            "total_items": len(extracted_items),
            "items": extracted_items
        }
        
        # Save to JSON file in the directory
        base_name = os.path.splitext(file.filename)[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{base_name}_extracted_{timestamp}.json"
        output_path = os.path.join(os.getcwd(), output_filename)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        return {
            "filename": file.filename,
            "status": "success",
            "total_items": len(extracted_items),
            "saved_to": output_filename,
            "data": extracted_items
        }
    except Exception as e:
        error_msg = str(e)
        # Ensure error message is UTF-8 safe
        try:
            error_msg.encode('utf-8')
        except (UnicodeEncodeError, UnicodeDecodeError):
            error_msg = "An error occurred while processing the file"
        
        return {
            "filename": file.filename,
            "status": "error",
            "error": error_msg
        }


@app.post("/extract")
async def extract_document(
    files: List[UploadFile] = File(...)
):
    """
    Uploads one or more PDF/Excel/Word/CSV files, extracts all items from each,
    and saves each to a separate JSON file.
    Returns results for all processed files.
    """

    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    
    results = []
    
    # Process each file
    for file in files:
        result = await process_single_file(file)
        results.append(result)

    # Count successes and failures
    successful = sum(1 for r in results if r.get("status") == "success")
    failed = len(results) - successful
    total_items = sum(r.get("total_items", 0) for r in results if r.get("status") == "success")

    return {
        "message": f"Processed {len(files)} file(s)",
        "summary": {
            "total_files": len(files),
            "successful": successful,
            "failed": failed,
            "total_items_extracted": total_items
        },
        "results": results
    }


# ====================================================
# PART 2 – Image extraction APIs (from main-img.py)
# ====================================================

TARGET_KEYWORDS = [
    "PLAN",
    "PLOT LAYOUT",
    "SITE LAYOUT",
    "LOCATION OF BOREHOLES",
    "SITE PLAN",
]
IGNORE_KEYWORDS = ["SAMPLE", "PHOTOGRAPH", "PHOTO", "ANNEXURE COVER"]

MIN_IMAGE_WIDTH = 200
MIN_IMAGE_HEIGHT = 200
MIN_IMAGE_SIZE_KB = 10


def clean_filename(text: str) -> str:
    """Converts text into a safe, clean filename."""
    if not text:
        return "unnamed_diagram"
    clean = re.sub(r"[^a-zA-Z0-9\s_-]", "", text)
    clean = " ".join(clean.split())
    return clean[:120] if clean else "Unnamed_Diagram"


def is_likely_text_image(pil_image: Image.Image) -> bool:
    """Heuristic to filter out images that are likely just text pages."""
    try:
        gray = pil_image.convert("L")
        width, height = gray.size

        max_dim = 500
        if width > max_dim or height > max_dim:
            scale = max_dim / max(width, height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            gray = gray.resize((new_width, new_height), Image.Resampling.LANCZOS)
            width, height = new_width, new_height

        img_array = np.array(gray)

        mean_brightness = np.mean(img_array)
        if mean_brightness > 240:
            std_dev = np.std(img_array)
            if std_dev < 50:
                return True
            if std_dev < 80 and mean_brightness > 245:
                return True

        try:
            grad_x = np.abs(np.diff(img_array, axis=1))
            grad_y = np.abs(np.diff(img_array, axis=0))

            grad_x = np.pad(grad_x, ((0, 0), (0, 1)), mode="edge")
            grad_y = np.pad(grad_y, ((0, 1), (0, 0)), mode="edge")

            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)

            edge_threshold = 30
            edge_pixels = np.sum(gradient_magnitude > edge_threshold)
            edge_density = edge_pixels / (width * height)

            if 0.05 < edge_density < 0.20 and mean_brightness > 230:
                horizontal_edges = np.sum(grad_x > edge_threshold)
                vertical_edges = np.sum(grad_y > edge_threshold)
                total_edges = horizontal_edges + vertical_edges

                if total_edges > 0:
                    horizontal_ratio = horizontal_edges / total_edges
                    if horizontal_ratio > 0.6:
                        return True
        except Exception:
            pass

        unique_values = len(np.unique(img_array))
        total_pixels = width * height

        if unique_values < 50 and total_pixels > 100000:
            hist, _ = np.histogram(img_array, bins=256)
            sorted_hist = np.sort(hist)[::-1]
            if (
                len(sorted_hist) >= 2
                and (sorted_hist[0] + sorted_hist[1]) / total_pixels > 0.8
            ):
                return True

        aspect_ratio = width / height if height > 0 else 0
        if 0.6 < aspect_ratio < 1.6 and mean_brightness > 230:
            if np.std(img_array) < 60:
                return True

        return False

    except Exception:
        return False


def extract_images_from_pdf_bytes(
    pdf_bytes: bytes, output_dir: str, filename_base: str
) -> List[dict]:
    """Extract images from PDF bytes and save to output directory."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    extracted_images: List[dict] = []
    seen_images = set()

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images(full=True)

            if not image_list:
                continue

            text_blocks = page.get_text("blocks")
            heading = ""
            for block in text_blocks:
                block_text = block[4].strip()
                if len(block_text) > 5 and not block_text.isdigit():
                    heading = block_text
                    break

            if not heading:
                heading = f"Page_{page_num + 1}"

            for img_index, img in enumerate(image_list):
                xref = img[0]

                if xref in seen_images:
                    continue
                seen_images.add(xref)

                try:
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    ext = base_image["ext"]

                    image_size_kb = len(image_bytes) / 1024
                    if image_size_kb < MIN_IMAGE_SIZE_KB:
                        continue

                    width, height = None, None
                    try:
                        pil_image = Image.open(io.BytesIO(image_bytes))
                        width, height = pil_image.size

                        if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                            continue

                        if is_likely_text_image(pil_image):
                            continue

                        aspect_ratio = width / height if height > 0 else 0
                        pixels_per_kb = (
                            (width * height) / image_size_kb
                            if image_size_kb > 0
                            else 0
                        )

                        if pixels_per_kb > 50000 or (
                            aspect_ratio > 10 or aspect_ratio < 0.1
                        ):
                            continue

                    except Exception:
                        pass

                    safe_heading = clean_filename(heading)
                    image_filename = (
                        f"{filename_base}_{safe_heading}_P{page_num + 1}_I{img_index + 1}.{ext}"
                    )
                    image_path = os.path.join(output_dir, image_filename)

                    with open(image_path, "wb") as f:
                        f.write(image_bytes)

                    extracted_images.append(
                        {
                            "filename": image_filename,
                            "path": os.path.abspath(image_path),
                            "size_kb": round(image_size_kb, 2),
                            "dimensions": f"{width}x{height}"
                            if width and height
                            else "unknown",
                            "page": page_num + 1,
                        }
                    )

                except Exception:
                    continue

        doc.close()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing PDF: {str(e)}")

    return extracted_images


def extract_images_from_docx_bytes(
    docx_bytes: bytes, output_dir: str, filename_base: str
) -> List[dict]:
    """Extract images from Word document bytes."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    extracted_images: List[dict] = []

    try:
        temp_path = os.path.join(output_dir, f"temp_{filename_base}.docx")
        with open(temp_path, "wb") as f:
            f.write(docx_bytes)

        doc = Document(temp_path)

        docx_zip = zipfile.ZipFile(temp_path, "r")
        image_index = 0

        for rel in doc.part.rels.values():
            if "image" in rel.target_ref:
                try:
                    image_data = docx_zip.read(rel.target_ref)
                    image_size_kb = len(image_data) / 1024

                    if image_size_kb < MIN_IMAGE_SIZE_KB:
                        continue

                    ext = rel.target_ref.split(".")[-1].lower()
                    if ext not in ["png", "jpg", "jpeg", "gif", "bmp"]:
                        ext = "png"

                    width, height = None, None
                    try:
                        pil_image = Image.open(io.BytesIO(image_data))
                        width, height = pil_image.size

                        if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                            continue

                        if is_likely_text_image(pil_image):
                            continue
                    except Exception:
                        pass

                    image_filename = f"{filename_base}_image_{image_index + 1}.{ext}"
                    image_path = os.path.join(output_dir, image_filename)

                    with open(image_path, "wb") as f:
                        f.write(image_data)

                    extracted_images.append(
                        {
                            "filename": image_filename,
                            "path": os.path.abspath(image_path),
                            "size_kb": round(image_size_kb, 2),
                            "dimensions": f"{width}x{height}"
                            if width and height
                            else "unknown",
                            "page": None,
                        }
                    )

                    image_index += 1
                except Exception:
                    continue

        docx_zip.close()
        os.remove(temp_path)

    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error processing Word document: {str(e)}"
        )

    return extracted_images


def extract_images_from_excel_bytes(
    excel_bytes: bytes, output_dir: str, filename_base: str
) -> List[dict]:
    """Extract images from Excel file bytes."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    extracted_images: List[dict] = []

    try:
        excel_zip = zipfile.ZipFile(io.BytesIO(excel_bytes), "r")

        image_index = 0
        for file_info in excel_zip.filelist:
            if file_info.filename.startswith("xl/media/"):
                try:
                    image_data = excel_zip.read(file_info.filename)
                    image_size_kb = len(image_data) / 1024

                    if image_size_kb < MIN_IMAGE_SIZE_KB:
                        continue

                    ext = file_info.filename.split(".")[-1].lower()
                    if ext not in ["png", "jpg", "jpeg", "gif", "bmp"]:
                        ext = "png"

                    width, height = None, None
                    try:
                        pil_image = Image.open(io.BytesIO(image_data))
                        width, height = pil_image.size

                        if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                            continue

                        if is_likely_text_image(pil_image):
                            continue
                    except Exception:
                        pass

                    image_filename = f"{filename_base}_image_{image_index + 1}.{ext}"
                    image_path = os.path.join(output_dir, image_filename)

                    with open(image_path, "wb") as f:
                        f.write(image_data)

                    extracted_images.append(
                        {
                            "filename": image_filename,
                            "path": os.path.abspath(image_path),
                            "size_kb": round(image_size_kb, 2),
                            "dimensions": f"{width}x{height}"
                            if width and height
                            else "unknown",
                            "page": None,
                        }
                    )

                    image_index += 1
                except Exception:
                    continue

        excel_zip.close()

    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error processing Excel file: {str(e)}"
        )

    return extracted_images


async def process_file_for_images(file: UploadFile, storage_path: str) -> dict:
    """Process a single file to extract images."""
    ext = os.path.splitext(file.filename)[1].lower()
    filename_base = os.path.splitext(file.filename)[0]

    file_output_dir = os.path.join(storage_path, filename_base)

    if ext == ".pdf":
        file_bytes = await file.read()
        images = extract_images_from_pdf_bytes(file_bytes, file_output_dir, filename_base)
    elif ext == ".docx":
        file_bytes = await file.read()
        images = extract_images_from_docx_bytes(
            file_bytes, file_output_dir, filename_base
        )
    elif ext in [".xlsx", ".xls"]:
        file_bytes = await file.read()
        images = extract_images_from_excel_bytes(
            file_bytes, file_output_dir, filename_base
        )
    else:
        return {
            "filename": file.filename,
            "status": "error",
            "error": f"Unsupported file type: {ext}. Supported: PDF, DOCX, XLSX, XLS",
        }

    return {
        "filename": file.filename,
        "status": "success",
        "image_count": len(images),
        "images": images,
    }


@app.post("/extract-images")
async def extract_images(
    files: List[UploadFile] = File(...),
    storage_path: str = Form(...),
):
    """
    Extract images from multiple files (PDF, Word, Excel) and save to storage paths.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    storage_path = os.path.abspath(storage_path)
    if not os.path.exists(storage_path):
        try:
            os.makedirs(storage_path, exist_ok=True)
        except Exception as e:
            raise HTTPException(
                status_code=400, detail=f"Cannot create storage path: {str(e)}"
            )

    results: List[dict] = []
    all_images: List[dict] = []

    for file in files:
        try:
            result = await process_file_for_images(file, storage_path)
            results.append(result)

            if result.get("status") == "success":
                all_images.extend(result.get("images", []))
        except Exception as e:
            results.append(
                {
                    "filename": file.filename,
                    "status": "error",
                    "error": str(e),
                }
            )

    successful = sum(1 for r in results if r.get("status") == "success")
    failed = len(results) - successful
    total_images = len(all_images)

    return {
        "message": f"Processed {len(files)} file(s)",
        "storage_path": storage_path,
        "summary": {
            "total_files": len(files),
            "successful": successful,
            "failed": failed,
            "total_images_extracted": total_images,
        },
        "file_results": results,
        "all_images": all_images,
    }


# ====================================================
# PART 3 – RFQ document search (from email-attachment.py)
# ====================================================
# CLIP-based semantic search over images and PDFs in a folder (recursive).
# Discipline-aware re-ranking: e.g. plumbing context prefers plumbing drawings over electrical.

# Keywords per discipline (lowercase) – used to infer context and score documents.
DISCIPLINE_KEYWORDS = {
    "plumbing": [
        "plumbing", "plumber", "pipe", "tap", "faucet", "drain", "waste", "water",
        "sanitary", "sewer", "wrench", "fitting", "valve", "gasket", "nipple", "elbow",
        "tee", "reducer", "cap", "flange", "p-trap", "fixture", "hose", "sink", "toilet",
        "pump", "flow", "riser", "cold water", "hot water", "cw", "hw", "rw", "soil",
        "vent", "plumbing layout", "pl-", "pl ", "sanitary layout", "water supply",
    ],
    "electrical": [
        "electrical", "conduit", "cable", "wire", "lighting", "power", "panel",
        "circuit", "switch", "outlet", "mep", "volt", "ampere", "db", "distribution board",
        "light fixture", "receptacle", "cabling", "el-", "el ", "lighting layout",
        "power layout", "single line", "sld", "schedule", "electrical drawing",
    ],
    "hvac": [
        "hvac", "duct", "air conditioning", "ventilation", "ac", "ductwork",
        "grille", "ahu", "fcu", "vav", "chiller", "hvac layout", "mechanical",
    ],
    "civil": [
        "civil", "structural", "foundation", "reinforcement", "rebar", "concrete",
        "steel", "beam", "column", "slab", "footing", "civil layout", "structural drawing",
    ],
}

# How many CLIP candidates to fetch before re-ranking (then take top_k by adjusted score).
RFQ_RERANK_CANDIDATES_MULTIPLIER = 3

_rfq_model = None


def _get_rfq_model():
    """Lazy-load SentenceTransformer CLIP model on first /search-rfq request."""
    global _rfq_model
    if _rfq_model is None:
        from sentence_transformers import SentenceTransformer
        _rfq_model = SentenceTransformer("clip-ViT-B-32")
    return _rfq_model


def _normalize_path_rfq(path_str: str) -> str:
    """Handle paths with spaces and relative paths."""
    if not path_str or not path_str.strip():
        return path_str
    path_str = path_str.strip()
    path_str = os.path.abspath(os.path.expanduser(path_str))
    return os.path.normpath(path_str)


def _extract_text_from_pdf_rfq(pdf_path: str, max_pages: int = 10) -> str:
    """Extract text from PDF for RFQ search (paths with spaces supported)."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for i in range(min(max_pages, len(doc))):
            text += doc[i].get_text()
        doc.close()
        return text[:4000]
    except Exception:
        return ""


def _infer_discipline_from_context(context: str) -> str:
    """
    Infer discipline (plumbing, electrical, hvac, civil) from search context
    so we can prefer documents in the same discipline. Returns 'general' if unclear.
    """
    if not context or not context.strip():
        return "general"
    lower = context.lower().strip()
    scores = {}
    for discipline, keywords in DISCIPLINE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in lower)
        if score > 0:
            scores[discipline] = score
    if not scores:
        return "general"
    return max(scores, key=scores.get)


def _document_discipline_scores(text_or_none: Optional[str], path: str) -> dict:
    """
    Score how much a document belongs to each discipline using path + optional text.
    Returns dict like {"plumbing": 0.5, "electrical": 0.1, ...}; higher = more related.
    """
    combined = (text_or_none or "") + " " + path
    combined_lower = combined.lower()
    scores = {}
    for discipline, keywords in DISCIPLINE_KEYWORDS.items():
        count = sum(1 for kw in keywords if kw in combined_lower)
        if count > 0:
            scores[discipline] = count
    if not scores:
        return {}
    total = sum(scores.values())
    return {d: round(s / total, 3) for d, s in scores.items()}


def _rerank_by_discipline(
    context_discipline: str,
    items: List[dict],
    get_doc_text: Optional[Callable[[str], Optional[str]]] = None,
) -> List[dict]:
    """
    Re-rank (path, confidence_score) items by boosting same-discipline docs
    and penalizing strong other-discipline docs. get_doc_text(path) returns text for PDFs else None.
    """
    if context_discipline == "general" or not items:
        return items

    scored = []
    for item in items:
        path = item.get("path") or item.get("path", "")
        text = get_doc_text(path) if get_doc_text else None
        doc_scores = _document_discipline_scores(text, path)
        clip_score = float(item.get("confidence_score", 0.0))

        if not doc_scores:
            adjusted = clip_score
        else:
            best_doc_discipline = max(doc_scores, key=doc_scores.get)
            best_doc_weight = doc_scores[best_doc_discipline]
            if best_doc_discipline == context_discipline:
                adjusted = clip_score + 0.15 * best_doc_weight  # boost same discipline
            else:
                adjusted = clip_score - 0.2 * best_doc_weight  # penalize wrong discipline

        scored.append({**item, "confidence_score": round(adjusted, 4), "_sort_score": adjusted})

    scored.sort(key=lambda x: x["_sort_score"], reverse=True)
    for x in scored:
        x.pop("_sort_score", None)
    return scored


def _search_images_for_rfq(
    context: str,
    folder_path: str,
    top_k: int = 5,
) -> dict:
    """
    Search images and PDFs in folder_path (recursive) that match the context.
    Returns dict with matched_images, matched_pdfs, folder_searched, and optional error.
    """
    folder_path = _normalize_path_rfq(folder_path)

    if not os.path.isdir(folder_path):
        return {
            "error": f"Folder not found or not a directory: {folder_path}",
            "matched_images": [],
            "matched_pdfs": [],
            "folder_searched": folder_path,
        }

    from sentence_transformers import util

    model = _get_rfq_model()
    image_results = []
    pdf_results = []

    image_paths = []
    pdf_paths = []
    dirs_scanned = 0
    for root, dirs, files in os.walk(folder_path):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        dirs_scanned += 1
        for f in files:
            if f.startswith("."):
                continue
            path = os.path.join(root, f)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")):
                image_paths.append(path)
            elif f.lower().endswith(".pdf"):
                pdf_paths.append(path)

    context_discipline = _infer_discipline_from_context(context)
    fetch_k = min(top_k * RFQ_RERANK_CANDIDATES_MULTIPLIER, len(image_paths)) if image_paths else 0

    if image_paths:
        try:
            img_embeddings = model.encode([Image.open(p) for p in image_paths])
            text_embedding = model.encode([context])
            n_candidates = max(top_k, min(fetch_k, len(image_paths)))
            hits = util.semantic_search(
                text_embedding, img_embeddings, top_k=n_candidates
            )[0]
            raw_image_results = [
                {"path": image_paths[hit["corpus_id"]], "confidence_score": round(hit["score"], 4)}
                for hit in hits
            ]
            image_results = _rerank_by_discipline(
                context_discipline, raw_image_results, get_doc_text=None
            )[:top_k]
        except Exception as e:
            return {
                "error": f"Image search failed: {str(e)}",
                "matched_images": [],
                "matched_pdfs": [],
                "folder_searched": folder_path,
            }

    if pdf_paths:
        pdf_texts = []
        valid_pdf_paths = []
        path_to_text = {}
        for p in pdf_paths:
            text = _extract_text_from_pdf_rfq(p)
            if text.strip():
                pdf_texts.append(text)
                valid_pdf_paths.append(p)
                path_to_text[p] = text
        if pdf_texts:
            try:
                text_embedding = model.encode([context])
                pdf_embeddings = model.encode(pdf_texts)
                n_candidates = max(top_k, min(top_k * RFQ_RERANK_CANDIDATES_MULTIPLIER, len(valid_pdf_paths)))
                hits = util.semantic_search(
                    text_embedding, pdf_embeddings, top_k=n_candidates
                )[0]
                raw_pdf_results = [
                    {"path": valid_pdf_paths[hit["corpus_id"]], "confidence_score": round(hit["score"], 4)}
                    for hit in hits
                ]
                pdf_results = _rerank_by_discipline(
                    context_discipline,
                    raw_pdf_results,
                    get_doc_text=lambda p: path_to_text.get(p),
                )[:top_k]
            except Exception as e:
                return {
                    "error": f"PDF search failed: {str(e)}",
                    "matched_images": image_results,
                    "matched_pdfs": [],
                    "folder_searched": folder_path,
                }

    return {
        "matched_images": image_results,
        "matched_pdfs": pdf_results,
        "folder_searched": folder_path,
        "dirs_scanned": dirs_scanned,
        "images_found": len(image_paths),
        "pdfs_found": len(pdf_paths),
        "inferred_discipline": context_discipline,
    }


class SearchRfqRequest(BaseModel):
    """Request body for RFQ document search."""

    context: str
    docs_path: str
    top_k: Optional[int] = 5


@app.post("/search-rfq-documents")
async def search_rfq(body: SearchRfqRequest):
    """
    Search a folder (and all subdirectories) for images and PDFs that match the given context.
    Uses CLIP semantic search. Accepts context (e.g. RFQ keywords) and docs_path (folder to scan).
    First call may be slow while the CLIP model loads.
    """
    result = _search_images_for_rfq(
        context=body.context,
        folder_path=body.docs_path,
        top_k=body.top_k or 5,
    )
    if result.get("error"):
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.get("/")
async def root():
    return {
        "message": "AI Al-Adrak Combined APIs",
        "version": "1.0.0",
        "endpoints": {
            "POST /extract": {
                "description": "Upload PDF/Excel/Word/CSV files and extract items using AI",
                "body": {
                    "files": "multipart file[] - files to process (PDF, Excel, Word, CSV)",
                },
            },
            "POST /extract-images": {
                "description": "Extract images from uploaded PDF/DOCX/XLSX/XLS files",
                "body": {
                    "files": "multipart file[] - files to process",
                    "storage_path": "form string - base directory to save images",
                },
            },
            "POST /search-rfq-documents": {
                "description": "Search folder (recursive) for images/PDFs matching context (CLIP); discipline-aware re-ranking",
                "body": {
                    "context": "string - RFQ keywords or search context",
                    "docs_path": "string - absolute or relative path to folder to scan",
                    "top_k": "optional int - max matches per type (default 5)",
                },
            },
        },
    }


if __name__ == "__main__":
    import uvicorn

    print("\n" + "=" * 60)
    print("Starting AI Al-Adrak Combined API Server")
    print("=" * 60)
    print("Server will be available at: http://localhost:8000")
    print("Swagger UI: http://localhost:8000/docs")
    print("ReDoc: http://localhost:8000/redoc")
    print("=" * 60 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=8001)

