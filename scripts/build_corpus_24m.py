"""Build the Qwen3 paired corpus on CPU. Publish metadata after validating every split."""
import gzip
import hashlib
import itertools
import json
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[key] = ""
os.environ["RAYON_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/corpus_qwen3_24m_512"
MODEL = Path("models/Qwen3-0.6B")
WIKI = Path("data/wikitext-2-raw/wiki.train.raw")
C4 = ROOT / "data/c4-train-00000.json.gz"
FILES = dict(train="input_ids.int32", val="eval_c4_val.int32", test="eval_c4_test.int32")
LIMIT = dict(train=48000 * 512, val=256 * 512, test=256 * 512)


def documents():
    if WIKI.exists():
        for article in re.split(r"(?m)(?=^ = [^=].*? = $)", WIKI.read_text()):
            yield "wiki", article
    with gzip.open(C4, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield "c4", json.loads(line)["text"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    start = time.monotonic()
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    eos = tokenizer.token_to_id("<|im_end|>")
    assert eos == 151645
    OUT.mkdir(exist_ok=True)
    seen = set()
    hashes = {k: set() for k in FILES}
    sources = {k: Counter() for k in FILES}
    counts = Counter()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        tmp = Path(tmp)
        streams = {k: (tmp / name).open("wb") for k, name in FILES.items()}
        for source, doc in documents():
            doc = doc.strip()
            digest = hashlib.sha256(doc.encode()).digest()
            if not doc or digest in seen:
                continue
            seen.add(digest)
            bucket = int.from_bytes(digest[:4], "big") % 100
            key = ("val", "test")[bucket] if source == "c4" and bucket < 2 else "train"
            remaining = LIMIT[key] - counts[key]
            if remaining == 0:
                continue
            ids = tokenizer.encode(doc, add_special_tokens=False).ids + [eos]
            arr = np.asarray(ids[:remaining], dtype="<i4")
            streams[key].write(arr.tobytes())
            counts[key] += len(arr)
            hashes[key].add(digest)
            sources[key][source] += 1
            if counts == LIMIT:
                break
        for stream in streams.values():
            stream.close()
        if any(counts[k] != LIMIT[k] for k in ("val", "test")):
            raise ValueError(f"Incomplete C4 holdouts: {counts}")
        if counts["train"] % 512:
            counts["train"] -= counts["train"] % 512
            os.truncate(tmp / FILES["train"], counts["train"] * 4)
        assert all(hashes[a].isdisjoint(hashes[b]) for a, b in itertools.combinations(FILES, 2))
        splits = {}
        for k, name in FILES.items():
            path = tmp / name
            assert path.stat().st_size == counts[k] * 4
            splits[k] = dict(file=name, sha256=sha(path), bytes=path.stat().st_size,
                             tokens=counts[k], sequences=counts[k] // 512, docs=len(hashes[k]),
                             docs_by_source=sources[k], doc_set_sha256=hashlib.sha256(
                                 b"".join(sorted(hashes[k]))).hexdigest())
        meta = dict(seq_len=512, num_sequences=counts["train"] // 512, total_tokens=counts["train"],
                    input_ids_sha256=splits["train"]["sha256"], eos_token_id=eos,
                    tokenizer_sha256=sha(MODEL / "tokenizer.json"), tokenizer_name=str(MODEL),
                    disjoint_document_hash_sets=True, splits=splits, build_seconds=time.monotonic()-start)
        (tmp / "corpus_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        for name in [*FILES.values(), "corpus_meta.json"]:
            os.replace(tmp / name, OUT / name)
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
