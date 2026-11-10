"""
Memory / web-search API server (port 8102).
Uses FAISS indices for vector search.

Pipeline:
  1. Receives queries from rollout
  2. Forwards to KG server (port 8101) for knowledge retrieval
  3. Optionally does web search (text/image) via SerpAPI
  4. Inserts all contexts into MEMORY graph (builds FAISS indices)
  5. Loads FAISS indices from MEMORY, searches for final results
"""
import asyncio
import json
import os
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests as http_requests
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from mmgraph_agent.graph.mmgraph import MMGraph, QueryParam
from mmgraph_agent.api.search_utils import (
    load_all_indices, faiss_search,
    text_search, image_search,
    link2pdf_contents, make_empty_image_bytes, parse_query_info,
)

request_lock = asyncio.Lock()

# ---------- Paths ----------
import argparse as _argparse
_parser = _argparse.ArgumentParser()
_parser.add_argument('--expr_dir', default=None,
                     help='Base expr dir (MEMORY subdir will be created inside)')
_parser.add_argument('--memory_subdir', default='MEMORY',
                     help='Name of MEMORY subdir under expr_dir (default: MEMORY)')
_parser.add_argument('--port', type=int, default=8102,
                     help='Port for this mem_server instance')
_parser.add_argument('--kg_port', type=int, default=8101,
                     help='Port of the kg_server to forward to')
_args, _ = _parser.parse_known_args()

MEM_PORT = _args.port
KG_PORT = _args.kg_port

if _args.expr_dir:
    MEMORY_EXPR_DIR = os.path.join(_args.expr_dir, _args.memory_subdir)
else:
    _ROOT = os.path.dirname(os.path.abspath(__file__))
    MEMORY_EXPR_DIR = os.path.join(_ROOT, "..", "..", "expr", _args.memory_subdir)


# ---------- Per-query processing ----------
def process_one_query(args):
    """Process a single query: merge KG results + optional web search."""
    query, query_type, source, mode, traj_hash, img_url, websearch, kg_result = args
    results = []

    # KG results (from port 8101)
    if mode != "search":
        for res in json.loads(kg_result)["results"]:
            context = res['<knowledge>']
            context["corpus_source"] = traj_hash
            results.append(context)

    # Web search (SerpAPI)
    if mode != "knowledge" and websearch == "on":
        empty_bytes = make_empty_image_bytes()
        try:
            if query_type == "image":
                links = image_search(img_url)
                results.extend(link2pdf_contents(links, traj_hash))
                print(f"Image Search OK: {img_url}")
            else:
                links = text_search(query)
                results.extend(link2pdf_contents(links, traj_hash))
                print(f"Text Search OK: {query}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            fallback_text = (
                "The Image is not suitable for Web Search." if query_type == "image"
                else "The Query is not suitable for Web Search."
            )
            print(f"{'Image' if query_type == 'image' else 'Text'} Search Failed: {img_url if query_type == 'image' else query} | Error: {e}")
            results.append({"corpus_text": fallback_text, "corpus_images": [str(empty_bytes)], "corpus_source": traj_hash})

    return results


# ---------- Main pipeline ----------
    
def update_memory_and_search(packed_queries):
    # New MMGraph per request (CLIP is a class variable, so it is not reloaded)
    rag_memory = MMGraph(
        working_dir=MEMORY_EXPR_DIR,
    )
    model = rag_memory.embedding_model

    # Parallel context collection
    unique_contexts = []
    with ThreadPoolExecutor(max_workers=rag_memory.max_async) as executor:
        futures = [executor.submit(process_one_query, q) for q in packed_queries]
        for future in as_completed(futures):
            unique_contexts.extend(future.result())

    # Insert into MEMORY graph (triggers _update_embeddings_done → builds FAISS indices)
    rag_memory.insert(unique_contexts)

    # Load freshly built FAISS indices from MEMORY
    print("[MEM] Loading FAISS indices from MEMORY...")
    (corpus_entity, index_entity,
     corpus_hyperedge, index_hyperedge,
     corpus_image, index_image) = load_all_indices(MEMORY_EXPR_DIR)
    print("[MEM] FAISS indices loaded")

    # Search MEMORY graph
    results = []
    for query, query_type, source, mode, traj_hash, img_url, websearch, kg_result in packed_queries:
        if mode == "search" and websearch == "off":
            results.append("search")
            continue

        query_info = parse_query_info(query, query_type)
        embeddings = model.encode([query_info])

        # FAISS search by traj_hash (each query's context is tagged with its traj_hash)
        if traj_hash in index_entity:
            entity_match = faiss_search(index_entity[traj_hash], corpus_entity[traj_hash], embeddings, 5)
        else:
            entity_match = []

        if traj_hash in index_hyperedge:
            hyperedge_match = faiss_search(index_hyperedge[traj_hash], corpus_hyperedge[traj_hash], embeddings, 5)
        else:
            hyperedge_match = []

        if traj_hash in index_image:
            image_match_res = faiss_search(index_image[traj_hash], corpus_image[traj_hash], embeddings, 5)
        else:
            image_match_res = []

        result = rag_memory.query(
            query, param=QueryParam(only_need_context=True, top_k=10),
            entity_match=entity_match, hyperedge_match=hyperedge_match, image_match=image_match_res,
        )
        results.append(json.dumps({"results": result}))

    return results


# ---------- FastAPI ----------
app = FastAPI(title="MEM Search API", description="Memory graph + web search API (FAISS).")


class SearchRequest(BaseModel):
    queries: List[str]


@app.post("/search")
async def search(request: SearchRequest):
    async with request_lock:
        query_str = request.queries

        # Forward to KG server first
        try:
            kg_results = http_requests.post(
                f"http://localhost:{KG_PORT}/search",
                json={"queries": query_str},
            ).json()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[MEM] KG server request failed: {e}")
            kg_results = [json.dumps({"results": []}) for _ in query_str]

        # Parse all fields
        parsed = [json.loads(item) for item in query_str]
        packed = [
            (p["query"], p["query_type"], p["source"], p["mode"],
             p["traj_hash"], p["img_url"], p["websearch"], r)
            for p, r in zip(parsed, kg_results)
        ]

        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(None, update_memory_and_search, packed)
        return results


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=MEM_PORT)
