"""Pure-numpy BM25 over the BrowseComp-Plus corpus (100K docs). Build once, mmap thereafter."""
import json, math, os, pickle, re, sys
import numpy as np

BUILD = os.path.join(os.environ.get("BCP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "build")
STOP = set("a an the of in on at to for and or is are was were be been being by with from as that "
           "this it its he she they we you i not no but if then than so such can will would should "
           "有 的 了".split())
TOKEN_RE = re.compile(r"[a-z0-9]+")


def toks(s):
    return [w for w in TOKEN_RE.findall(s.lower()) if w not in STOP and len(w) < 24]


class BM25:
    def __init__(self, d):
        self.__dict__.update(d)

    # ---------------------------------------------------------------- build
    @staticmethod
    def build(corpus_path, out_path, k1=0.9, b=0.4, max_doc_toks=4000):
        vocab, postings = {}, []          # term -> id ; id -> list of (doc, tf)
        docids, dlen = [], []
        with open(corpus_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                docids.append(r["docid"])
                t = toks(r["text"])[:max_doc_toks]
                dlen.append(len(t))
                tf = {}
                for w in t:
                    tf[w] = tf.get(w, 0) + 1
                for w, c in tf.items():
                    tid = vocab.get(w)
                    if tid is None:
                        tid = vocab[w] = len(postings)
                        postings.append([])
                    postings[tid].append((i, c))
                if (i + 1) % 20000 == 0:
                    print("  indexed", i + 1, "vocab", len(vocab), flush=True)
        N = len(docids)
        # flatten postings into CSR-style arrays
        starts = np.zeros(len(postings) + 1, dtype=np.int64)
        for tid, pl in enumerate(postings):
            starts[tid + 1] = starts[tid] + len(pl)
        pdoc = np.empty(starts[-1], dtype=np.int32)
        ptf = np.empty(starts[-1], dtype=np.float32)
        for tid, pl in enumerate(postings):
            s = starts[tid]
            for j, (d, c) in enumerate(pl):
                pdoc[s + j] = d
                ptf[s + j] = c
        dlen = np.array(dlen, dtype=np.float32)
        df = np.diff(starts).astype(np.float32)
        idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        obj = dict(vocab=vocab, starts=starts, pdoc=pdoc, ptf=ptf, dlen=dlen, idf=idf,
                   docids=docids, N=N, k1=k1, b=b, avgdl=float(dlen.mean()))
        with open(out_path, "wb") as f:
            pickle.dump(obj, f, protocol=4)
        print("built: docs", N, "vocab", len(vocab), "postings", int(starts[-1]))
        return BM25(obj)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return BM25(pickle.load(f))

    # ---------------------------------------------------------------- search
    def search(self, query, k=10):
        q = toks(query)
        if not q:
            return []
        scores = np.zeros(self.N, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.dlen / self.avgdl)
        seen = set()
        for w in q:
            tid = self.vocab.get(w)
            if tid is None or w in seen:
                continue
            seen.add(w)
            s, e = self.starts[tid], self.starts[tid + 1]
            d, tf = self.pdoc[s:e], self.ptf[s:e]
            scores[d] += self.idf[tid] * tf * (self.k1 + 1) / (tf + norm[d])
        k = min(k, self.N)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.docids[i], float(scores[i])) for i in top if scores[i] > 0]


class DocStore:
    def __init__(self, build=BUILD):
        self.path = os.path.join(build, "corpus.jsonl")
        self.off = json.load(open(os.path.join(build, "corpus_offsets.json")))
        self._f = None

    def get(self, docid):
        e = self.off.get(str(docid))
        if e is None:
            return None
        if self._f is None:
            self._f = open(self.path, "rb")
        self._f.seek(e[0])
        return json.loads(self._f.read(e[1]).decode("utf-8"))


if __name__ == "__main__":
    BM25.build(os.path.join(BUILD, "corpus.jsonl"), os.path.join(BUILD, "bm25.pkl"))
