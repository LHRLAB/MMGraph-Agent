import asyncio
import multiprocessing
import os
import threading
from tqdm.asyncio import tqdm as tqdm_async
from collections import defaultdict
import spacy
import ast
from concurrent.futures import ProcessPoolExecutor
from .utils import (
    logger,
    clean_str,
    compute_mdhash_id,
    split_string_by_multi_markers,
)
from .base import (
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    TextChunkSchema,
    QueryParam,
)
from .prompt import GRAPH_FIELD_SEP, PROMPTS


async def _handle_single_entity_extraction(
    record_attributes: list[str],
    chunk_key: str,
    now_hyper_relation: str,
    chunk_dp: dict,
):
    entity_name = clean_str(record_attributes.upper())
    if not entity_name.strip():
        return None
    hyper_relation = now_hyper_relation
    entity_source_id = chunk_key
    return dict(
        entity_name=entity_name+ " | Source: " + chunk_dp["corpus_source"],
        hyper_relation=hyper_relation,
        source_id=entity_source_id,
        chunk_dp=chunk_dp,
    )


async def _handle_single_hyperrelation_extraction(
    record_attributes: list[str],
    chunk_key: str,
    chunk_dp: dict,
):
    knowledge_fragment = clean_str(record_attributes['sentence'])
    edge_source_id = chunk_key
    return dict(
        hyper_relation="<hyperedge>"+knowledge_fragment+ " | Source: " + chunk_dp["corpus_source"],
        source_id=edge_source_id,
        chunk_dp=chunk_dp,
    )
    

async def _merge_hyperedges_then_upsert(
    hyperedge_name: str,
    nodes_data: list[dict],
    knowledge_graph_inst: BaseGraphStorage,
):
    already_source_ids = []

    already_hyperedge = await knowledge_graph_inst.get_node(hyperedge_name)
    if already_hyperedge is not None:
        already_source_ids.extend(
            split_string_by_multi_markers(already_hyperedge["source_id"], [GRAPH_FIELD_SEP])
        )

    source_id = GRAPH_FIELD_SEP.join(
        set([dp["source_id"] for dp in nodes_data] + already_source_ids)
    )
    node_data = dict(
        role = "hyperedge",
        source_id=source_id,
        corpus_source = hyperedge_name.split(" | Source: ")[-1]
    )
    await knowledge_graph_inst.upsert_node(
        hyperedge_name,
        node_data=node_data
    )
    node_data["hyperedge_name"] = hyperedge_name
    return node_data


async def _merge_nodes_then_upsert(
    entity_name: str,
    nodes_data: list[dict],
    knowledge_graph_inst: BaseGraphStorage,
):
    already_source_ids = []

    already_node = await knowledge_graph_inst.get_node(entity_name)
    if already_node is not None:
        already_source_ids.extend(
            split_string_by_multi_markers(already_node["source_id"], [GRAPH_FIELD_SEP])
        )
    source_id = GRAPH_FIELD_SEP.join(
        set([dp["source_id"] for dp in nodes_data] + already_source_ids)
    )
    node_data = dict(
        role="entity",
        source_id=source_id,
        corpus_source = entity_name.split(" | Source: ")[-1]
    )
    await knowledge_graph_inst.upsert_node(
        entity_name,
        node_data=node_data,
    )
    node_data["entity_name"] = entity_name
    return node_data


async def _merge_edges_then_upsert(
    entity_name: str,
    nodes_data: list[dict],
    knowledge_graph_inst: BaseGraphStorage,
):
    edge_data = []
    
    for node in nodes_data:
        source_id = node["source_id"]
        hyper_relation = node["hyper_relation"]
        
        already_source_ids = []
        
        if await knowledge_graph_inst.has_edge(hyper_relation, entity_name):
            already_edge = await knowledge_graph_inst.get_edge(hyper_relation, entity_name)
            already_source_ids.extend(
                split_string_by_multi_markers(already_edge["source_id"], [GRAPH_FIELD_SEP])
            )
        
        source_id = GRAPH_FIELD_SEP.join(
            set([source_id] + already_source_ids)
        )
        
        await knowledge_graph_inst.upsert_edge(
            hyper_relation,
            entity_name,
            edge_data=dict(
                source_id=source_id,
                corpus_source = f"{hyper_relation.split(' | Source: ')[-1]}",
            ),
        )

        edge_data.append(dict(
            src_id=hyper_relation,
            tgt_id=entity_name,
        ))

    return edge_data

# Worker functions live outside mmgraph_agent.graph so pool workers do not import mmgraph.py (CLIP)
from mmgraph_agent.spacy_worker import _init_spacy, _mmextractor_worker

# Persistent spaCy process pool: created on first use and reused across inserts,
# so spaCy is loaded once per worker instead of once per worker per insert.
_SPACY_POOLS: dict = {}
_SPACY_POOLS_LOCK = threading.Lock()


def _get_spacy_pool(max_workers: int, spacy_model: str) -> ProcessPoolExecutor:
    key = (max_workers, spacy_model)
    with _SPACY_POOLS_LOCK:
        pool = _SPACY_POOLS.get(key)
        if pool is None or getattr(pool, "_broken", False):
            # Use forkserver to avoid deadlocks from forking a multithreaded process inside the asyncio event loop
            pool = ProcessPoolExecutor(
                max_workers=max_workers,
                initializer=_init_spacy,
                initargs=(spacy_model, os.getpid()),
                mp_context=multiprocessing.get_context("forkserver"),
            )
            _SPACY_POOLS[key] = pool
        return pool


async def extract_entities(
    chunks: dict[str, "TextChunkSchema"],
    knowledge_graph_inst: "BaseGraphStorage",
    entity_vdb: "BaseVectorStorage",
    hyperedge_vdb: "BaseVectorStorage",
    image_vdb: "BaseVectorStorage",
    global_config: dict,
    max_workers: int = 8,                 # number of processes = actual parallelism
    spacy_model: str = "en_core_web_lg",
):
    ordered_chunks = list(chunks.items())

    already_processed = 0
    already_entities = 0
    already_relations = 0

    loop = asyncio.get_running_loop()

    pool = _get_spacy_pool(max_workers, spacy_model)

    async def _process_single_content(chunk_key_dp):
        nonlocal already_processed, already_entities, already_relations
        chunk_key, chunk_dp = chunk_key_dp

        # CPU-heavy spaCy work -> multiprocessing
        output_records = await loop.run_in_executor(
            pool, _mmextractor_worker, chunk_dp["corpus_text"]
        )

        # Logic that depends on KG/VDB stays in the main process
        maybe_nodes = defaultdict(list)
        maybe_edges = defaultdict(list)
        now_hyper_relation = ""

        for record in output_records:
            if_relation = await _handle_single_hyperrelation_extraction(
                record, chunk_key, chunk_dp
            )
            maybe_edges[if_relation["hyper_relation"]].append(if_relation)
            now_hyper_relation = if_relation["hyper_relation"]

            for ent_record in record["entities"]:
                if_entities = await _handle_single_entity_extraction(
                    ent_record, chunk_key, now_hyper_relation, chunk_dp
                )
                if if_entities is not None:
                    maybe_nodes[if_entities["entity_name"]].append(if_entities)

        already_processed += 1
        already_entities += len(maybe_nodes)
        already_relations += len(maybe_edges)
        now_ticks = PROMPTS["process_tickers"][
            already_processed % len(PROMPTS["process_tickers"])
        ]
        print(
            f"{now_ticks} Processed {already_processed} chunks, "
            f"{already_entities} entities(duplicated), {already_relations} relations(duplicated)\r",
            end="",
            flush=True,
        )
        return dict(maybe_nodes), dict(maybe_edges)

    tasks = [asyncio.create_task(_process_single_content(c)) for c in ordered_chunks]

    results = []
    for fut in tqdm_async(
        asyncio.as_completed(tasks),
        total=len(tasks),
        desc=f"Extracting entities (proc={max_workers})",
        unit="chunk",
    ):
        results.append(await fut)

    maybe_nodes = defaultdict(list)
    maybe_edges = defaultdict(list)
    for m_nodes, m_edges in results:
        for k, v in m_nodes.items():
            maybe_nodes[k].extend(v)
        for k, v in m_edges.items():
            maybe_edges[k].extend(v)
            
    logger.info("Inserting hyperedges into storage...")
    all_hyperedges_data = []
    for result in tqdm_async(
        asyncio.as_completed(
            [
                _merge_hyperedges_then_upsert(k, v, knowledge_graph_inst)
                for k, v in maybe_edges.items()
            ]
        ),
        total=len(maybe_edges),
        desc="Inserting hyperedges",
        unit="entity",
    ):
        all_hyperedges_data.append(await result)
            
    logger.info("Inserting entities into storage...")
    all_entities_data = []
    for result in tqdm_async(
        asyncio.as_completed(
            [
                _merge_nodes_then_upsert(k, v, knowledge_graph_inst)
                for k, v in maybe_nodes.items()
            ]
        ),
        total=len(maybe_nodes),
        desc="Inserting entities",
        unit="entity",
    ):
        all_entities_data.append(await result)

    logger.info("Inserting relationships into storage...")
    all_relationships_data = []
    for result in tqdm_async(
        asyncio.as_completed(
            [
                _merge_edges_then_upsert(k, v, knowledge_graph_inst)
                for k, v in maybe_nodes.items()
            ]
        ),
        total=len(maybe_nodes),
        desc="Inserting relationships",
        unit="relationship",
    ):
        all_relationships_data.append(await result)

    if not len(all_hyperedges_data) and not len(all_entities_data) and not len(all_relationships_data):
        logger.warning(
            "Didn't extract any hyperedges and entities, maybe your LLM is not working"
        )
        return None

    if not len(all_hyperedges_data):
        logger.warning("Didn't extract any hyperedges")
    if not len(all_entities_data):
        logger.warning("Didn't extract any entities")
    if not len(all_relationships_data):
        logger.warning("Didn't extract any relationships")

    if hyperedge_vdb is not None:
        data_for_vdb = {
            compute_mdhash_id(dp["hyperedge_name"], prefix="rel-"): {
                "content": dp["hyperedge_name"].split("<hyperedge>")[-1].split(" | Source: ")[0],
                "hyperedge_name": dp["hyperedge_name"],
                "corpus_source": dp["hyperedge_name"].split(" | Source: ")[-1],
            }
            for dp in all_hyperedges_data
        }
        await hyperedge_vdb.upsert(data_for_vdb)

    if entity_vdb is not None:
        data_for_vdb = {
            compute_mdhash_id(dp["entity_name"], prefix="ent-"): {
                "content": dp["entity_name"].split(" | Source: ")[0],
                "entity_name": dp["entity_name"],
                "corpus_source": dp["entity_name"].split(" | Source: ")[-1],
            }
            for dp in all_entities_data
        }
        await entity_vdb.upsert(data_for_vdb)
        
    all_images_data = []
    for corpus_id in chunks:
        dp = chunks[corpus_id]
        for img in dp["corpus_images"]:
            # store the image as hex
            img_b = ast.literal_eval(img)
            img_hex = img_b.hex()
            image_name = compute_mdhash_id(img_hex + " | Source: " + dp["corpus_source"], prefix="img-")
            all_images_data.append({"image_name": image_name,"content":img,"corpus_id":corpus_id,"corpus_source":dp["corpus_source"]})
        
    if image_vdb is not None:
        data_for_vdb = {
            dp["image_name"]: {"image_name":dp["image_name"] + " | Source: " + dp["corpus_source"],"content":dp["content"],"corpus_id":dp["corpus_id"],"corpus_source":dp["corpus_source"]}
            for dp in all_images_data
        }
        await image_vdb.upsert(data_for_vdb)

    return knowledge_graph_inst


async def kg_query(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: list,
    hyperedges_vdb: list,
    images_vdb: list,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict,
    hashing_kv: BaseKVStorage = None,
) -> str:
    
    hl_keywords = query
    ll_keywords = query
    keywords = [ll_keywords, hl_keywords]
    context = await _build_query_context(
        keywords,
        knowledge_graph_inst,
        entities_vdb,
        hyperedges_vdb,
        images_vdb,
        text_chunks_db,
        query_param,
    )
    
    return context



async def _build_query_context(
    query: list,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    hyperedges_vdb: BaseVectorStorage,
    images_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
):

    ll_kewwords, hl_keywrds = query[0], query[1]

    knowledge_list_1 = await _get_node_data(
        ll_kewwords,
        knowledge_graph_inst,
        entities_vdb,
        text_chunks_db,
        query_param,
    )
    know1 = []
    for k in knowledge_list_1:
        # if k not in know1:
        know1.append(k)

    knowledge_list_2 = await _get_edge_data(
        hl_keywrds,
        knowledge_graph_inst,
        hyperedges_vdb,
        text_chunks_db,
        query_param,
    )
    know2 = []
    for k in knowledge_list_2:
        # if k not in know2:
        know2.append(k)
    
    knowledge_list_3 = images_vdb
    know3 = []
    for k in knowledge_list_3:
        # if k not in know3:
        know3.append(k)
    
    know_score = dict()
    for i, k in enumerate(know1):
        if k not in know_score:
            know_score[k] = 0
        score = 1/(i+4)
        know_score[k] += score
    for i, k in enumerate(know2):
        if k not in know_score:
            know_score[k] = 0
        score = 1/(i+4)
        know_score[k] += score
    if len(know3)>0:
        for i, k in enumerate(know3):
            if k not in know_score:
                know_score[k] = 0
            score = 1/(i+2)
            know_score[k] += score   
    
    knowledge_list = sorted(know_score.items(), key=lambda x: x[1], reverse=True)[:query_param.top_k]
    knowledge=[]
    for k in knowledge_list:
        if k[0] and k[0] in text_chunks_db._data:
            knowledge.append({"<knowledge>": text_chunks_db._data[k[0]], "<coherence>": round(k[1],3)})
    return knowledge


async def _get_node_data(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
):  
    results = entities_vdb
    if not len(results):
        return "", "", ""
    # get entity information
    node_datas = await asyncio.gather(
        *[knowledge_graph_inst.get_node(r) for r in results]
    )
    if not all([n is not None for n in node_datas]):
        logger.warning("Some nodes are missing, maybe the storage is damaged")

    # get entity degree
    node_degrees = await asyncio.gather(
        *[knowledge_graph_inst.node_degree(r) for r in results]
    )
    node_datas = [
        {**n, "entity_name": k, "rank": d}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]  
    use_relations = await _find_most_related_edges_from_entities(
        node_datas, query_param, knowledge_graph_inst
    )
    # use_relations = [s["description"] for s in use_relations]
    knowledge_list = []
    for r in use_relations:
        knowledge_list.extend(r["source_id"].split(GRAPH_FIELD_SEP))
    # knowledge_list = [(await text_chunks_db.get_by_id(s))["content"] for s in s_ids]
    return knowledge_list


async def _find_most_related_edges_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    knowledge_graph_inst: BaseGraphStorage,
):
    all_related_edges = await asyncio.gather(
        *[knowledge_graph_inst.get_node_edges(dp["entity_name"]) for dp in node_datas]
    )
    all_edges = []
    seen = set()

    for this_edges in all_related_edges:
        for e in this_edges:
            sorted_edge = tuple(e)
            if sorted_edge not in seen:
                seen.add(sorted_edge)
                all_edges.append(sorted_edge)

    all_edges_pack = await asyncio.gather(
        *[knowledge_graph_inst.get_edge(e[0], e[1]) for e in all_edges]
    )
    all_edges_degree = await asyncio.gather(
        *[knowledge_graph_inst.edge_degree(e[0], e[1]) for e in all_edges]
    )
    all_edges_data = [
        {"src_tgt": k, "rank": d, "description": k[1], **v}
        for k, v, d in zip(all_edges, all_edges_pack, all_edges_degree)
        if v is not None
    ]
    all_edges_data = sorted(
        all_edges_data, key=lambda x: (x["rank"]), reverse=True
    )
    return all_edges_data


async def _get_edge_data(
    keywords,
    knowledge_graph_inst: BaseGraphStorage,
    hyperedges_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
):  
    results = hyperedges_vdb

    if not len(results):
        return "", "", ""

    edge_datas = await asyncio.gather(
        *[knowledge_graph_inst.get_node(r) for r in results]
    )

    if not all([n is not None for n in edge_datas]):
        logger.warning("Some edges are missing, maybe the storage is damaged")
    # edge_degree = await asyncio.gather(
    #     *[knowledge_graph_inst.node_degree(r) for r in results]
    # )
    edge_datas = [
        {"hyperedge": k, **v}
        for k, v in zip(results, edge_datas)
        if v is not None
    ]
    # edge_datas = sorted(
    #     edge_datas, key=lambda x: (x["rank"]), reverse=True
    # )
    # edge_datas = [s["hyperedge"] for s in edge_datas]
    knowledge_list = []
    for r in edge_datas:
        knowledge_list.extend(r["source_id"].split(GRAPH_FIELD_SEP))
    # knowledge_list = [(await text_chunks_db.get_by_id(s))["content"] for s in s_ids]
    return knowledge_list
