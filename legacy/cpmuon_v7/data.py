import os, json, glob, shutil, itertools, time, urllib.request
import numpy as np

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

def data_id(source, tokenizer, vocab_size, n_tokens):
    tag = source if source in ("fineweb-edu", "shakespeare") else "custom-" + os.path.basename(source.replace("jsonl:", "")).split(".")[0]
    voc = "gpt2" if tokenizer == "gpt2" else f"{tokenizer}{vocab_size}"
    return f"{tag}_{voc}_{n_tokens // 1_000_000}M"

def iter_texts(source):
    if source == "fineweb-edu":
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for ex in ds:
            yield ex["text"]
    elif source == "shakespeare":
        path = "tinyshakespeare.txt"
        if not os.path.exists(path): urllib.request.urlretrieve(SHAKESPEARE_URL, path)
        text = open(path).read()
        for i in range(0, len(text), 2000):          # pseudo-documents of 2000 chars
            yield text[i:i + 2000]
    elif source.startswith("jsonl:"):
        with open(source[6:]) as f:
            for line in f:
                yield json.loads(line)["text"]
    else:                                            # plain text file, blank-line separated documents
        buf = []
        with open(source) as f:
            for line in f:
                if line.strip(): buf.append(line)
                elif buf: yield "".join(buf); buf = []
        if buf: yield "".join(buf)

def prepare(source, tokenizer, vocab_size, n_tokens, root="data", val_frac=0.03, tok_train_chars=30_000_000,
            search_dirs=()):
    did = data_id(source, tokenizer, vocab_size, n_tokens)
    out = os.path.join(root, did)
    if os.path.exists(os.path.join(out, "meta.json")):
        return did, json.load(open(os.path.join(out, "meta.json")))
    for d in search_dirs:                                     # e.g. a previous Kaggle version's output
        for m in glob.glob(os.path.join(d, "**", did, "meta.json"), recursive=True):
            shutil.copytree(os.path.dirname(m), out, dirs_exist_ok=True)
            print(f"reused prepared dataset from {os.path.dirname(m)}")
            return did, json.load(open(os.path.join(out, "meta.json")))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    texts = iter_texts(source)
    if tokenizer == "gpt2":
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        encode_batch = lambda b: enc.encode_ordinary_batch(b)
        eot, vocab = enc.eot_token, enc.n_vocab
        head = []
    else:
        from tokenizers import ByteLevelBPETokenizer
        head, n = [], 0
        for t in texts:                                       # documents used to train the tokenizer
            head.append(t); n += len(t)
            if n >= tok_train_chars: break
        tok = ByteLevelBPETokenizer()
        tok.train_from_iterator(head, vocab_size=vocab_size, min_frequency=2, special_tokens=["<|endoftext|>"], show_progress=False)
        tok.save(os.path.join(out, "tokenizer.json"))
        eot, vocab = tok.token_to_id("<|endoftext|>"), tok.get_vocab_size()
        encode_batch = lambda b: [e.ids for e in tok.encode_batch(b)]
        print(f"trained byte-level BPE (vocab {vocab}) on {n/1e6:.1f}M chars in {time.time()-t0:.0f}s")
    assert vocab < 65536
    need = int(n_tokens * (1 + val_frac))
    chunks, total, n_docs = [], 0, 0
    stream = itertools.chain(head, texts)
    while total < need:
        batch = list(itertools.islice(stream, 512))
        if not batch: break
        for ids in encode_batch(batch):
            a = np.array(ids + [eot], dtype=np.uint16); chunks.append(a); total += len(a)
        n_docs += len(batch)
        if len(chunks) % 20480 < 512: print(f"  tokenized {total/1e6:.1f}M / {need/1e6:.1f}M tokens ({time.time()-t0:.0f}s)", flush=True)
    allt = np.concatenate(chunks)
    n_val = int(len(allt) * val_frac / (1 + val_frac))
    val, train = allt[-n_val:], allt[:-n_val]           # val = the final documents, disjoint from train
    train.tofile(os.path.join(out, "train.bin")); val.tofile(os.path.join(out, "val.bin"))
    meta = dict(data_id=did, source=source, tokenizer=tokenizer, vocab=int(vocab), n_train=int(len(train)), n_val=int(len(val)),
                n_docs=n_docs, short=bool(total < need))
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"dataset {did}: {len(train)/1e6:.1f}M train / {len(val)/1e6:.2f}M val tokens from {n_docs:,} docs in {time.time()-t0:.0f}s")
    return did, meta