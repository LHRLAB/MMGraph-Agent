"""
Shared search utilities for KG and MEM API servers.
Common functions: FAISS index loading/search, web search, PDF/OCR.
"""
import json
import os
import ast
import ctypes
import gc
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import requests
from PIL import Image

# SerpAPI key (used by text_search / image_search)
_SERPAPI_KEY: Optional[str] = None


def get_serpapi_key() -> str:
    """Resolve the SerpAPI key.

    Resolution order:
      1. ``SERPAPI_KEY`` environment variable.
      2. File at ``$SERPAPI_KEY_FILE`` (if the env var is set).
      3. ``serpapi_key.txt`` at the repo root.
      4. ``serpapi_key.txt`` next to this file.
    """
    global _SERPAPI_KEY
    if _SERPAPI_KEY is not None:
        return _SERPAPI_KEY

    env_key = os.environ.get("SERPAPI_KEY")
    if env_key:
        _SERPAPI_KEY = env_key.strip()
        return _SERPAPI_KEY

    candidates = []
    env_file = os.environ.get("SERPAPI_KEY_FILE")
    if env_file:
        candidates.append(env_file)
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(here, "..", "..", "serpapi_key.txt"))
    candidates.append(os.path.join(here, "serpapi_key.txt"))

    for path in candidates:
        if path and os.path.exists(path):
            _SERPAPI_KEY = open(path).read().strip()
            return _SERPAPI_KEY

    raise RuntimeError(
        "SerpAPI key not found. Set the SERPAPI_KEY environment variable, or "
        "create serpapi_key.txt at the repository root."
    )


# ============================================================
# FAISS index loading & search
# ============================================================

def load_kv_store(json_path: str, name_field: str) -> Dict[str, List[str]]:
    """Load a kv_store JSON, group name_field values by corpus_source.

    Returns: {corpus_source: [name1, name2, ...]}
    """
    corpus = {}
    with open(json_path) as f:
        data = json.load(f)
    for item in data.values():
        corpus.setdefault(item["corpus_source"], []).append(item[name_field])
    # Free the full parsed JSON (kv_store_images.json is ~20GB) and return the memory to the OS
    data = item = None
    gc.collect()
    _malloc_trim()
    return corpus


def _malloc_trim():
    """Ask glibc to release freed heap memory back to the OS (no-op where unavailable)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def load_faiss_indices(expr_dir: str, corpus_keys: list, index_filename: str) -> Dict[str, faiss.Index]:
    """Load FAISS .bin indices for each corpus_source.

    Args:
        expr_dir: e.g. "expr/ALL"
        corpus_keys: list of corpus_source names
        index_filename: e.g. "index_entity.bin"
    Returns: {corpus_source: faiss.Index}
    """
    indices = {}
    for key in corpus_keys:
        path = os.path.join(expr_dir, "embeddings", key, index_filename)
        if os.path.exists(path):
            indices[key] = faiss.read_index(path)
    return indices


def faiss_search(index: faiss.Index, corpus: List[str],
                 query_embedding: np.ndarray, top_k: int = 5) -> List[str]:
    """Search a FAISS index and map result IDs back to corpus names.

    Args:
        index: FAISS index
        corpus: ordered list of names (entity_name / hyperedge_name / corpus_id)
        query_embedding: shape (1, dim), float32
        top_k: number of results
    Returns: list of matched names
    """
    _, ids = index.search(query_embedding, top_k)
    return [corpus[idx] for idx in ids[0] if 0 <= idx < len(corpus)]


def load_all_indices(expr_dir: str) -> Tuple[
    Dict[str, List[str]], Dict[str, faiss.Index],
    Dict[str, List[str]], Dict[str, faiss.Index],
    Dict[str, List[str]], Dict[str, faiss.Index],
]:
    """Load entity/hyperedge/image KV stores and their FAISS indices.

    Returns: (corpus_entity, index_entity,
              corpus_hyperedge, index_hyperedge,
              corpus_image, index_image)
    """
    corpus_entity = load_kv_store(os.path.join(expr_dir, "kv_store_entities.json"), "entity_name")
    index_entity = load_faiss_indices(expr_dir, list(corpus_entity.keys()), "index_entity.bin")
    for k in corpus_entity:
        if k in index_entity:
            assert index_entity[k].ntotal == len(corpus_entity[k]), \
                f"Entity index/corpus mismatch for {k}: {index_entity[k].ntotal} vs {len(corpus_entity[k])}"

    corpus_hyperedge = load_kv_store(os.path.join(expr_dir, "kv_store_hyperedges.json"), "hyperedge_name")
    index_hyperedge = load_faiss_indices(expr_dir, list(corpus_hyperedge.keys()), "index_hyperedge.bin")
    for k in corpus_hyperedge:
        if k in index_hyperedge:
            assert index_hyperedge[k].ntotal == len(corpus_hyperedge[k]), \
                f"Hyperedge index/corpus mismatch for {k}"

    corpus_image = load_kv_store(os.path.join(expr_dir, "kv_store_images.json"), "corpus_id")
    index_image = load_faiss_indices(expr_dir, list(corpus_image.keys()), "index_image.bin")
    for k in corpus_image:
        if k in index_image:
            assert index_image[k].ntotal == len(corpus_image[k]), \
                f"Image index/corpus mismatch for {k}"

    return (corpus_entity, index_entity,
            corpus_hyperedge, index_hyperedge,
            corpus_image, index_image)


# ============================================================
# Web search via SerpAPI
# ============================================================

def text_search(query: str, num_results: int = 3) -> List[str]:
    """Google text search via SerpAPI, returns list of URLs."""
    r = requests.get(
        "https://serpapi.com/search",
        params={"engine": "google", "q": query, "num": num_results, "api_key": get_serpapi_key()},
    )
    data = r.json()
    return [x["link"] for x in data.get("organic_results", [])][:num_results]


def image_search(img_url: str, num_results: int = 3) -> List[str]:
    """Google Lens image search via SerpAPI, returns list of URLs."""
    r = requests.get(
        "https://serpapi.com/search",
        params={"engine": "google_lens", "url": img_url, "api_key": get_serpapi_key()},
    )
    data = r.json()
    return [x["link"] for x in data.get("visual_matches", [])][:num_results]


# ============================================================
# PDF / OCR utilities
# ============================================================

_ocr_reader = None


def _get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(['en'], gpu=False)
    return _ocr_reader


def ocr_from_bytes(img_bytes: bytes) -> str:
    img = np.array(Image.open(BytesIO(img_bytes)).convert("RGB"))
    return "\n".join(_get_ocr_reader().readtext(img, detail=0))


def url_to_pdf_bytes(url: str) -> bytes:
    """Render a URL to PDF via headless Chromium.

    Set the PLAYWRIGHT_PROXY environment variable (e.g. ``http://<host>:<port>``)
    if outbound HTTP requests must be routed through a proxy. When unset, the
    browser launches without a proxy.
    """
    from playwright.sync_api import sync_playwright

    proxy_server = os.environ.get("PLAYWRIGHT_PROXY")
    launch_kwargs = {"proxy": {"server": proxy_server}} if proxy_server else {}

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(3000)
        pdf_bytes = page.pdf(format="A4")
        browser.close()
    return pdf_bytes



def link2pdf_contents(links: List[str], domain: str) -> List[dict]:
    """Convert a list of URLs to PDF, extract text+images per page.

    Uses ThreadPoolExecutor to fetch all URLs in parallel (each URL launches
    an independent Playwright browser instance). Single URL failure is caught
    and logged without affecting other URLs. Typically 2-3x faster than the
    original sequential version when links contain 2-3 URLs.
    """
    import fitz
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _process_one_link(link):
        page_results = []
        pdf_bytes = url_to_pdf_bytes(link)
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for i in range(len(doc)):
            page = doc[i]
            text = page.get_text("text")
            img_bytes = page.get_pixmap(dpi=200).tobytes("jpg")
            if len(text.strip()) < 10:
                text = ocr_from_bytes(img_bytes)
            if len(text.strip()) == 0:
                continue

            image = Image.open(BytesIO(img_bytes)).convert("RGB")
            max_size = 1024
            ratio = min(max_size / image.width, max_size / image.height)
            image = image.resize((int(image.width * ratio), int(image.height * ratio)))
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            img_bytes = buffer.getvalue()

            text += f"\nExtracted from {link.split('/')[-1]} document. (Page {i+1})"
            page_results.append({"corpus_text": text, "corpus_images": [str(img_bytes)], "corpus_source": domain})
        doc.close()
        return page_results

    results = []
    with ThreadPoolExecutor(max_workers=len(links)) as executor:
        futures = {executor.submit(_process_one_link, link): link for link in links}
        for future in as_completed(futures):
            try:
                results.extend(future.result())
            except Exception as e:
                print(f"link2pdf_contents failed for {futures[future]}: {e}")
    return results


# ============================================================
# Helpers
# ============================================================

def make_empty_image_bytes() -> bytes:
    """Create a small gray placeholder image (for search failures)."""
    img = Image.new("RGB", (224, 224), (200, 200, 200))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def parse_query_info(query: str, query_type: str):
    """Convert raw query string to model input (text or PIL Image)."""
    if query_type == "image":
        return Image.open(BytesIO(ast.literal_eval(query)))
    return query
