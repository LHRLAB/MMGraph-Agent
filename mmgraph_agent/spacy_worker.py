"""
spaCy worker functions for the entity-extraction process pool.

Kept outside the ``mmgraph_agent.graph`` package on purpose: importing anything
under ``mmgraph_agent.graph`` runs ``graph/__init__.py`` -> ``mmgraph.py``, which
loads CLIP as a class attribute. Pool workers only need spaCy.
"""
import os
import threading
import time

import spacy

_NLP = None


def _exit_when_owner_dies(owner_pid: int, interval_s: float = 2.0):
    # The pool is persistent, and uvicorn re-raises SIGTERM (skipping atexit), so workers
    # would otherwise outlive the server (forkserver children never see their queue pipe close).
    while True:
        time.sleep(interval_s)
        try:
            os.kill(owner_pid, 0)
        except (ProcessLookupError, PermissionError):
            os._exit(0)


def _init_spacy(model_name: str = "en_core_web_lg", owner_pid: int = None):
    global _NLP
    _NLP = spacy.load(model_name)
    if owner_pid is not None:
        threading.Thread(target=_exit_when_owner_dies, args=(owner_pid,), daemon=True).start()


def _mmextractor_worker(text: str):
    global _NLP
    doc = _NLP(text)
    results = []
    for sent in doc.sents:
        ents = [ent.text for ent in sent.ents]
        if ents:
            results.append({
                "sentence": sent.text.strip(),
                "entities": list(dict.fromkeys(ents))
            })
    return results
