import os
import json
import time
import argparse
import multiprocessing as mp
from tqdm import tqdm
from mmgraph_agent.graph import MMGraph


def insert_knowledge_with_dir(expr_dir, unique_contexts):
    rag = MMGraph(
        working_dir=expr_dir,
    )
    t0 = time.time()
    rag.insert(unique_contexts)
    elapsed = time.time() - t0
    print(f"[TIMING] Initial graph build ({len(unique_contexts)} contexts): {elapsed:.2f}s")
    print(f"Knowledge successfully inserted and embedded in {expr_dir}")

def read_chunk(args):
    path, start, end = args
    out = []
    pid = os.getpid()
    with open(path, "r") as f:
        f.seek(start)
        if start != 0:
            f.readline()
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            out.append(json.loads(line))
    return pid, out

def read_jsonl_chunked(path, workers=40):
    size = os.path.getsize(path)
    chunk = size // workers
    ranges = [(path, i * chunk, (i + 1) * chunk) for i in range(workers)]
    ranges[-1] = (path, ranges[-1][1], size)

    ctx = mp.get_context("fork")
    results = []
    pids = set()

    with ctx.Pool(processes=workers) as pool:
        for pid, part in tqdm(pool.imap_unordered(read_chunk, ranges), total=len(ranges)):
            pids.add(pid)
            results.extend(part)
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_source", type=str, default="ALL")
    parser.add_argument("--corpus", type=str, default="dataset/all_datasets_corpus.jsonl")
    parser.add_argument("--expr_dir", type=str, default=None,
                        help="Knowledge base output dir. Default: expr/{data_source}")
    args = parser.parse_args()
    data_source = args.data_source
    expr_dir = args.expr_dir or f"expr/{data_source}"

    unique_contexts = read_jsonl_chunked(args.corpus, workers=16)

    insert_knowledge_with_dir(expr_dir, unique_contexts)
