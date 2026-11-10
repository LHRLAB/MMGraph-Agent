"""
Knowledge Graph search API server (port 8101).
Uses FAISS indices for vector search.
"""
import os
import json
import asyncio
import argparse
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from mmgraph_agent.graph.mmgraph import MMGraph, QueryParam
from mmgraph_agent.api.search_utils import (
    load_all_indices, faiss_search, parse_query_info,
)

# ---------- CLI ----------
parser = argparse.ArgumentParser()
parser.add_argument('--data_source', default='ALL')
parser.add_argument('--expr_dir', default=None,
                    help='Knowledge base dir. Default: expr/{data_source}')
args = parser.parse_args()
data_source = args.data_source
EXPR_DIR = args.expr_dir or f"expr/{data_source}"

# ---------- Init MMGraph ----------
# Queries only use FAISS image matches, so kv_store_images.json (~20GB) is not kept in RAM.
# Set KG_LOAD_IMAGES_KV=1 to load it anyway.
LOAD_IMAGES_KV = os.environ.get("KG_LOAD_IMAGES_KV", "0").strip().lower() in ("1", "true", "yes")
rag = MMGraph(
    working_dir=EXPR_DIR,
    load_images_kv=LOAD_IMAGES_KV,
)
model = rag.embedding_model

# ---------- Load FAISS indices at startup ----------
print("[KG] Loading FAISS indices...")
(corpus_entity, index_entity,
 corpus_hyperedge, index_hyperedge,
 corpus_image, index_image) = load_all_indices(EXPR_DIR)
print(f"[KG] Loaded: {len(index_entity)} entity, {len(index_hyperedge)} hyperedge, {len(index_image)} image indices")


# ---------- Core ----------
async def process_query(query_text, rag_instance, entity_match, hyperedge_match, image_match):
    result = await rag_instance.aquery(
        query_text,
        param=QueryParam(only_need_context=True, top_k=10),
        entity_match=entity_match,
        hyperedge_match=hyperedge_match,
        image_match=image_match,
    )
    return {"query": query_text, "result": result}


def _get_event_loop() -> asyncio.AbstractEventLoop:
    try:
        return asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop


def queries_to_results(queries):
    results = []
    loop = _get_event_loop()

    for query, query_type, source, mode, traj_hash in queries:
        if mode == "search":
            results.append("search")
            continue

        # mode == "knowledge" or "knowledge+search"
        query_info = parse_query_info(query, query_type)
        embeddings = model.encode([query_info])

        # FAISS search: entity
        if source in index_entity:
            entity_match = faiss_search(index_entity[source], corpus_entity[source], embeddings, 5)
        else:
            entity_match = []

        # FAISS search: hyperedge
        if source in index_hyperedge:
            hyperedge_match = faiss_search(index_hyperedge[source], corpus_hyperedge[source], embeddings, 5)
        else:
            hyperedge_match = []

        # FAISS search: image
        if source in index_image:
            image_match = faiss_search(index_image[source], corpus_image[source], embeddings, 5)
        else:
            image_match = []

        result = loop.run_until_complete(
            process_query(query, rag, entity_match, hyperedge_match, image_match)
        )
        results.append(json.dumps({"results": result["result"]}))

    return results


# ---------- FastAPI ----------
app = FastAPI(title="KG Search API", description="Knowledge graph search via MMGraph + FAISS.")


class SearchRequest(BaseModel):
    queries: List[str]


@app.post("/search")
def search(request: SearchRequest):
    try:
        query_str = request.queries
        parsed = [json.loads(item) for item in query_str]
        queries = [(p["query"], p["query_type"], p["source"], p["mode"], p["traj_hash"]) for p in parsed]
        return queries_to_results(queries)
    except Exception as e:
        import traceback
        traceback.print_exc()
        # Return an empty result instead of a 500 so mem_server does not fail in cascade
        return [json.dumps({"results": []}) for _ in request.queries]


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8101)
