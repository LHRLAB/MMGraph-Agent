import asyncio
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import partial
from typing import Type, cast
import json
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
from PIL import Image
from io import BytesIO
import ast
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import torch
from sentence_transformers.util import batch_to_device


# NOTE: Entity extraction uses spaCy + CLIP only. No OpenAI API is needed.
# These are dummy placeholders to satisfy the dataclass defaults (never actually called).
async def _dummy_llm_func(*args, **kwargs):
    raise RuntimeError("LLM function should not be called. Entity extraction uses spaCy only.")

async def _dummy_embedding_func(*args, **kwargs):
    raise RuntimeError("Embedding function should not be called. FAISS uses CLIP (SentenceTransformer) only.")

from .operate import (
    extract_entities,
    kg_query
)

from .utils import (
    EmbeddingFunc,
    compute_mdhash_id,
    limit_async_func_call,
    convert_response_to_json,
    logger,
    set_logger,
)
from .base import (
    BaseGraphStorage,
    BaseKVStorage,
    StorageNameSpace,
    QueryParam,
)


from .storage import (
    JsonKVStorage,
    NetworkXStorage,
)



def always_get_an_event_loop() -> asyncio.AbstractEventLoop:
    """
    Ensure that there is always an event loop available.

    This function tries to get the current event loop. If the current event loop is closed or does not exist,
    it creates a new event loop and sets it as the current event loop.

    Returns:
        asyncio.AbstractEventLoop: The current or newly created event loop.
    """
    try:
        # Try to get the current event loop
        current_loop = asyncio.get_event_loop()
        if current_loop.is_closed():
            raise RuntimeError("Event loop is closed.")
        return current_loop

    except RuntimeError:
        # If no event loop exists or it is closed, create a new one
        logger.info("Creating a new event loop in main thread.")
        new_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(new_loop)
        return new_loop


# ---------- Embedding-stage helpers (performance only; outputs identical up to float noise) ----------
# Env overrides:
#   MMGRAPH_EMBED_DEVICE      "auto" (default: CUDA device with most free memory, else cpu), "cpu", "cuda:N"
#   MMGRAPH_EMBED_BATCH_SIZE  encode batch size (default 256)
#   MMGRAPH_IMAGE_WORKERS     threads for image literal_eval/decode/preprocess (default 8)

def _select_embedding_device() -> str:
    requested = os.environ.get("MMGRAPH_EMBED_DEVICE", "auto").strip() or "auto"
    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        return "cpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        free_by_uuid = {}
        for line in out.strip().splitlines():
            uuid, free = [x.strip() for x in line.split(",")]
            free_by_uuid[uuid.removeprefix("GPU-")] = int(free)
        # Map torch ordinals (respecting CUDA_VISIBLE_DEVICES) to nvidia-smi GPUs by UUID
        free = [free_by_uuid.get(str(torch.cuda.get_device_properties(i).uuid), -1)
                for i in range(torch.cuda.device_count())]
        return f"cuda:{int(np.argmax(free))}"
    except Exception as e:
        logger.warning(f"GPU selection via nvidia-smi failed ({e}); using cuda:0")
        return "cuda:0"


@contextmanager
def _embedding_model_on(model, device: str):
    """Temporarily move the shared CPU model to `device` with full-fp32 math (no TF32), then restore."""
    orig_device = model.device
    orig_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.to(device)
    try:
        yield model
    finally:
        model.to(orig_device)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = orig_tf32
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _group_content_by_source(kv_data: dict) -> dict:
    corpus_content = dict()
    for item in kv_data:
        if kv_data[item]["corpus_source"] not in corpus_content:
            corpus_content[kv_data[item]["corpus_source"]] = []
        corpus_content[kv_data[item]["corpus_source"]].append(kv_data[item]['content'])
    return corpus_content


def _save_embeddings_and_index(embeddings, out_dir: str, kind: str, expected: int):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    np.save(f"{out_dir}/corpus_{kind}.npy", embeddings)

    corpus_numpy = embeddings.astype(np.float32)
    dim = corpus_numpy.shape[-1]

    index = faiss.index_factory(dim, 'Flat', faiss.METRIC_INNER_PRODUCT)
    index.add(corpus_numpy)
    faiss.write_index(index, f"{out_dir}/index_{kind}.bin")
    assert index.ntotal == expected


def _preprocess_images(model, img_contents):
    # Same decode as before: str repr of bytes -> PIL -> CLIP image processor (per-image, order kept)
    images = [Image.open(BytesIO(ast.literal_eval(img_content))) for img_content in img_contents]
    return model.tokenize(images)["pixel_values"]


def _encode_images(model, img_contents, batch_size: int, workers: int, chunk_size: int = 16):
    """Equivalent to model.encode([PIL images]) but decodes/preprocesses in worker threads,
    overlapped with the model forward pass. Row i corresponds to img_contents[i]."""
    model.eval()
    device = model.device
    starts = deque(range(0, len(img_contents), chunk_size))
    window = max(2 * workers, 2 * batch_size // chunk_size)
    outputs, buf, buf_n = [], [], 0

    def forward(pixel_values):
        features = {"pixel_values": pixel_values, "image_text_info": [0] * len(pixel_values)}
        features = batch_to_device(features, device)
        with torch.no_grad():
            out = model.forward(features)["sentence_embedding"].detach().cpu()
        outputs.append(out.numpy())

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()

        def submit_next():
            if starts:
                s = starts.popleft()
                pending.append(pool.submit(_preprocess_images, model, img_contents[s:s + chunk_size]))

        for _ in range(window):
            submit_next()
        while pending:
            pixel_values = pending.popleft().result()
            submit_next()
            buf.append(pixel_values)
            buf_n += len(pixel_values)
            if buf_n >= batch_size or not pending:
                forward(torch.cat(buf))
                buf, buf_n = [], 0
    return np.concatenate(outputs, axis=0)


class _UnloadedKVStorage:
    """Stand-in for a KV store that was deliberately not loaded (query-only servers).

    Holds no data; any use (read of _data, upsert, index_done_callback, ...) raises, so
    graph-building code fails loudly instead of reading nothing or overwriting the
    on-disk kv_store_<namespace>.json with an empty dict.
    """

    def __init__(self, namespace: str):
        self.namespace = namespace

    def _fail(self):
        raise RuntimeError(
            f"KV store '{self.namespace}' was not loaded (MMGraph(load_images_kv=False)); "
            f"it is only usable for queries. Create MMGraph with load_images_kv=True to insert/build."
        )

    @property
    def _data(self):
        self._fail()

    def __len__(self):
        self._fail()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        self._fail()


@dataclass
class MMGraph:
    working_dir: str = field(
        default_factory=lambda: f"mmgraph_cache_{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}"
    )
    kv_storage: str = field(default="JsonKVStorage")
    graph_storage: str = field(default="NetworkXStorage")

    current_log_level = logger.level
    log_level: str = field(default=current_log_level)

    # entity extraction
    entity_summary_to_max_tokens: int = 500

    # Dummy embedding func (never called; FAISS uses CLIP via embedding_model)
    embedding_func: EmbeddingFunc = field(default_factory=lambda: _dummy_embedding_func)
    embedding_func_max_async: int = 16

    # Dummy LLM func (never called; entity extraction uses spaCy)
    llm_model_func: callable = _dummy_llm_func
    llm_model_max_token_size: int = 32768
    llm_model_max_async: int = 16
    llm_model_kwargs: dict = field(default_factory=dict)
    
    max_async: int = 8
    embedding_model = SentenceTransformer('clip-ViT-L-14', device='cpu')

    enable_llm_cache: bool = True

    # Load kv_store_images.json into images_vdb. Queries only use FAISS image matches, so
    # query-only servers can set False to save host RAM (images_vdb then raises if used).
    load_images_kv: bool = True

    # extension
    addon_params: dict = field(default_factory=dict)
    convert_response_to_json_func: callable = convert_response_to_json

    def __post_init__(self):
        log_file = os.path.join("mmgraph.log")
        set_logger(log_file)
        logger.setLevel(self.log_level)

        logger.info(f"Logger initialized for working directory: {self.working_dir}")

        _print_config = ",\n  ".join([f"{k} = {v}" for k, v in asdict(self).items()])
        logger.debug(f"MMGraph init with param:\n  {_print_config}\n")

        self.key_string_value_json_storage_cls: Type[BaseKVStorage] = (
            self._get_storage_class()[self.kv_storage]
        )
        self.graph_storage_cls: Type[BaseGraphStorage] = self._get_storage_class()[
            self.graph_storage
        ]

        if not os.path.exists(self.working_dir):
            logger.info(f"Creating working directory {self.working_dir}")
            os.makedirs(self.working_dir)

        self.llm_response_cache = (
            self.key_string_value_json_storage_cls(
                namespace="llm_response_cache",
                global_config=asdict(self),
                embedding_func=None,
            )
            if self.enable_llm_cache
            else None
        )
        self.embedding_func = limit_async_func_call(self.embedding_func_max_async)(
            self.embedding_func
        )

        self.full_docs = self.key_string_value_json_storage_cls(
            namespace="full_docs",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
        )
        self.text_chunks = self.key_string_value_json_storage_cls(
            namespace="text_chunks",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
        )
        self.chunk_entity_relation_graph = self.graph_storage_cls(
            namespace="chunk_entity_relation",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
        )

        self.entities_vdb = self.key_string_value_json_storage_cls(
            namespace="entities",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
        )
        self.hyperedges_vdb = self.key_string_value_json_storage_cls(
            namespace="hyperedges",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
        )
        if self.load_images_kv:
            self.images_vdb = self.key_string_value_json_storage_cls(
                namespace="images",
                global_config=asdict(self),
                embedding_func=self.embedding_func,
            )
        else:
            logger.info("Skip loading KV images (load_images_kv=False)")
            self.images_vdb = _UnloadedKVStorage(namespace="images")

        self.llm_model_func = limit_async_func_call(self.llm_model_max_async)(
            partial(
                self.llm_model_func,
                hashing_kv=self.llm_response_cache,
                **self.llm_model_kwargs,
            )
        )

    def _get_storage_class(self) -> Type[BaseGraphStorage]:
        return {
            "JsonKVStorage": JsonKVStorage,
            "NetworkXStorage": NetworkXStorage,
        }

    def insert(self, corpus):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.ainsert(corpus))

    async def ainsert(self, corpus):
        import time
        t_total_start = time.time()
        update_storage = False
        try:
            inserting_chunks = {
                compute_mdhash_id(dp["corpus_text"]+ " | Source: " + dp["corpus_source"], prefix="chunk-"): {
                    **dp,
                }
                for dp in corpus
            }

            _add_chunk_keys = await self.text_chunks.filter_keys(
                list(inserting_chunks.keys())
            )
            inserting_chunks = {
                k: v for k, v in inserting_chunks.items() if k in _add_chunk_keys
            }
            if not len(inserting_chunks):
                logger.warning("All chunks are already in the storage")
                return
            update_storage = True

            logger.info(f"[New Chunks] inserting {len(inserting_chunks)} chunks")

            t_extract_start = time.time()
            logger.info("[Entity Extraction]...")
            maybe_new_kg = await extract_entities(
                inserting_chunks,
                knowledge_graph_inst=self.chunk_entity_relation_graph,
                entity_vdb=self.entities_vdb,
                hyperedge_vdb=self.hyperedges_vdb,
                image_vdb=self.images_vdb,
                global_config=asdict(self),
                max_workers=self.max_async,
            )
            t_extract_end = time.time()
            logger.info(f"[TIMING] Entity extraction: {t_extract_end - t_extract_start:.2f}s")

            if maybe_new_kg is None:
                logger.warning("No new hyperedges and entities found")
                return
            self.chunk_entity_relation_graph = maybe_new_kg

            await self.text_chunks.upsert(inserting_chunks)
        finally:
            if update_storage:
                t_persist_start = time.time()
                await self._insert_done()
                t_persist_end = time.time()
                logger.info(f"[TIMING] KV/Graph persist: {t_persist_end - t_persist_start:.2f}s")

                t_embed_start = time.time()
                await self._update_embeddings_done()
                t_embed_end = time.time()
                logger.info(f"[TIMING] Embedding update: {t_embed_end - t_embed_start:.2f}s")

                logger.info(f"[TIMING] Total insert: {time.time() - t_total_start:.2f}s")

    async def _insert_done(self):
        tasks = []
        for storage_inst in [
            self.text_chunks,
            self.entities_vdb,
            self.hyperedges_vdb,
            self.images_vdb,
            self.chunk_entity_relation_graph,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)
        
    async def _update_embeddings_done(self):
        data_source = self.working_dir
        model = self.embedding_model
        device = _select_embedding_device()
        batch_size = int(os.environ.get("MMGRAPH_EMBED_BATCH_SIZE", 256))
        image_workers = int(os.environ.get("MMGRAPH_IMAGE_WORKERS", 8))
        logger.info(f"[Embedding] device={device} batch_size={batch_size} image_workers={image_workers}")

        # The KV stores were just written by _insert_done(); their in-memory dicts have the same
        # key order and content as json.load of kv_store_{entities,hyperedges,images}.json.
        corpus_entity_content = _group_content_by_source(self.entities_vdb._data)
        corpus_hyperedge_content = _group_content_by_source(self.hyperedges_vdb._data)

        if os.path.exists(f"{data_source}/embeddings/") is True:
            os.system(f"rm -rf {data_source}/embeddings/")

        with _embedding_model_on(model, device):
            t0 = time.time()
            for corpus_source in corpus_entity_content:
                embeddings = model.encode(corpus_entity_content[corpus_source], batch_size=batch_size)
                _save_embeddings_and_index(embeddings, f"{data_source}/embeddings/{corpus_source}", "entity",
                                           len(corpus_entity_content[corpus_source]))
            logger.info(f"[TIMING] Embedding entities: {time.time() - t0:.2f}s")

            t0 = time.time()
            for corpus_source in corpus_hyperedge_content:
                embeddings = model.encode(corpus_hyperedge_content[corpus_source], batch_size=batch_size)
                _save_embeddings_and_index(embeddings, f"{data_source}/embeddings/{corpus_source}", "hyperedge",
                                           len(corpus_hyperedge_content[corpus_source]))
            logger.info(f"[TIMING] Embedding hyperedges: {time.time() - t0:.2f}s")

            t0 = time.time()
            corpus_image_content = _group_content_by_source(self.images_vdb._data)
            for corpus_source in corpus_image_content:
                embeddings = _encode_images(model, corpus_image_content[corpus_source], batch_size, image_workers)
                _save_embeddings_and_index(embeddings, f"{data_source}/embeddings/{corpus_source}", "image",
                                           len(corpus_image_content[corpus_source]))
            logger.info(f"[TIMING] Embedding images: {time.time() - t0:.2f}s")

    def query(self, query: str, param: QueryParam = QueryParam(), entity_match=None, hyperedge_match=None, image_match=None):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.aquery(query, param, entity_match, hyperedge_match, image_match))

    async def aquery(self, query: str, param: QueryParam = QueryParam(), entity_match=None, hyperedge_match=None, image_match=None):
        if param.mode in ["hybrid"]:
            response = await kg_query(
                query,
                self.chunk_entity_relation_graph,
                entity_match,
                hyperedge_match,
                image_match,
                self.text_chunks,
                param,
                asdict(self),
                hashing_kv=self.llm_response_cache,
            )
        await self._query_done()
        return response

    async def _query_done(self):
        tasks = []
        for storage_inst in [self.llm_response_cache]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)
