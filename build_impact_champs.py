import math
import pickle
import re
from pathlib import Path

import ir_datasets
import pyterrier as pt

INDEX_DIR = "./indices/msmarco_passage/data.properties"
EVAL_DATASET = "msmarco-passage/dev/small"
OUT_FILE = Path("./runs/impact_champions_m1000.pkl")

M = 1000
K1 = 1.2
B = 0.75

STOPWORDS = {
    "a","an","and","are","as","at","be","by","for","from","has","he",
    "in","is","it","its","of","on","that","the","to","was","were",
    "will","with","what","who","when","where","why","how","s","u"
}

pt.java.init()

from jnius import autoclass
PorterStemmer = autoclass("org.terrier.terms.PorterStemmer")
stemmer = PorterStemmer()

index = pt.IndexFactory.of(INDEX_DIR)
lexicon = index.getLexicon()
posting_index = index.getInvertedIndex()
doc_index = index.getDocumentIndex()
stats = index.getCollectionStatistics()

N = stats.getNumberOfDocuments()
AVG_DL = stats.getAverageDocumentLength()

def tokenize(text):
    toks = re.findall(r"[A-Za-z0-9]+", text.lower())
    return [t for t in toks if t not in STOPWORDS]

def bm25_score(tf, df, dl):
    idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
    denom = tf + K1 * (1 - B + B * dl / AVG_DL)
    return idf * ((tf * (K1 + 1)) / denom)

dataset = ir_datasets.load(EVAL_DATASET)

terms = set()
for q in dataset.queries_iter():
    for tok in tokenize(q.text):
        terms.add(stemmer.stem(tok))

print(f"Unique query terms: {len(terms)}", flush=True)

champions = {}

for i, term in enumerate(sorted(terms), start=1):
    entry = lexicon.getLexiconEntry(term)
    if entry is None:
        continue

    df = entry.getDocumentFrequency()
    postings = posting_index.getPostings(entry)

    heap = []

    for _ in range(df):
        docid = postings.next()
        tf = postings.getFrequency()
        dl = doc_index.getDocumentLength(docid)
        impact = bm25_score(tf, df, dl)

        item = (impact, docid, tf)

        if len(heap) < M:
            import heapq
            heapq.heappush(heap, item)
        elif item[0] > heap[0][0]:
            import heapq
            heapq.heapreplace(heap, item)

    # Store sorted descending by impact
    champions[term] = {
        "df": df,
        "postings": [(docid, tf, impact) for impact, docid, tf in sorted(heap, reverse=True)]
    }

    if i % 100 == 0:
        print(f"Processed {i}/{len(terms)} terms", flush=True)

OUT_FILE.parent.mkdir(exist_ok=True)
with open(OUT_FILE, "wb") as f:
    pickle.dump(champions, f)

print(f"Saved champions to {OUT_FILE}")
print(f"Terms saved: {len(champions)}")