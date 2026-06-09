# Query Me Maybe

Query Me Maybe is an information retrieval project that explores the efficiency–effectiveness trade-off in ad-hoc document retrieval. The system compares standard BM25 retrieval with posting-list pruning and impact-based champion lists, then applies neural CrossEncoder re-ranking to improve the quality of the final ranked results.

The project uses the MS MARCO Passage collection and evaluates retrieval quality with metrics such as MAP, nDCG@10, Recall@100, and MRR. The main idea is to make Stage 1 retrieval faster with pruning/champion lists, while using Stage 2 neural re-ranking to recover or improve ranking quality.

The system supports:

* BM25 baseline retrieval
* Impact-based champion list retrieval
* BM25 + neural re-ranking
* Champion list + neural re-ranking
* CrossEncoder model comparison with MiniLM-L6, MiniLM-L12, and ELECTRA-base

---

# 1. Running the Demo

## 1.1. Install requirements

First clone the repository and install the dependencies:

```bash
git clone <repo-url>
cd query_me_maybe
pip install -r requirements.txt
```

The required packages are listed in `requirements.txt`:

```text
streamlit>=1.35.0
python-terrier>=0.10.0
ir_datasets>=0.5.8
nltk>=3.8
sentence-transformers>=2.7.0
transformers
torch
pandas
numpy
tqdm
```

The demo can be run locally, but Google Colab is recommended because neural re-ranking benefits from GPU acceleration.

## 1.2. Prepare the Terrier index

The demo requires a Terrier/PyTerrier index for MS MARCO Passage.

The expected folder structure is:

```text
query_me_maybe/
├── demo.py
├── reranker.py
├── requirements.txt
├── indices/
│   └── msmarco_passage/
│       └── data.properties
└── runs/
    └── impact_champions_m1000.pkl
```

The index directory must contain `data.properties` and the other Terrier index files. The index is not included in the repository because it is large.

If your index is stored somewhere else, you can either move it to:

```text
./indices/msmarco_passage/
```

or enter its path manually in the Streamlit sidebar.

For example:

```text
./indices/msmarco_passage/data.properties
```

or:

```text
./pt_index/data.properties
```

## 1.3. Optional: build the champion list

Champion-list modes require a precomputed champion-list pickle file.

To create it, run:

```bash
python build_impact_champs_m1000.py
```

This creates:

```text
./runs/impact_champions_m1000.pkl
```

This file stores, for each query term, the top-impact postings selected offline. At query time, the Champion retrieval mode uses this file instead of traversing the full posting lists.

If this file is missing, the demo can still run these modes:

```text
BM25 baseline
BM25 + Reranker
```

But these modes require the champion pickle:

```text
Champion list
Champion list + Reranker
```

## 1.4. Run the Streamlit demo

Start the demo with:

```bash
streamlit run demo.py
```

In the sidebar, set:

```text
Terrier index path:
./indices/msmarco_passage/data.properties

Champion list path:
./runs/impact_champions_m1000.pkl
```

Then select one of the retrieval modes:

```text
BM25 baseline
Champion list
BM25 + Reranker
Champion list + Reranker
```

For neural re-ranking, the demo uses `reranker.py`, which loads a CrossEncoder model. The model can be selected from the demo interface or configured manually.

The default model is:

```text
cross-encoder/ms-marco-MiniLM-L6-v2
```

Other supported models include:

```text
cross-encoder/ms-marco-MiniLM-L12-v2
cross-encoder/ms-marco-electra-base
```

The first run may take longer because `ir_datasets` may prepare the MS MARCO passage text store, and the neural model may be downloaded.

---

# 2. Reproducing Stage 2 Experiments

The experiment pipeline has two stages:

```text
Stage 1:
BM25 or Champion retrieval produces top-1000 candidate documents.

Stage 2:
A CrossEncoder re-ranks the top-k candidates and computes evaluation metrics.
```

The Stage 2 script expects two candidate files:

```text
<name>_fast.csv
<name>_with_text.csv
```

The `fast.csv` file contains document ids, ranks, scores, query ids, and queries.
The `with_text.csv` file additionally contains the passage text required by the neural reranker.

## 2.1. Generate BM25 candidate files

To produce BM25 top-1000 candidates:

```bash
python generate_bm25_candidates_with_text.py \
  --index ./indices/msmarco_passage/data.properties \
  --dataset msmarco-passage/dev/small \
  --top-k 1000 \
  --out-prefix bm25_top1000
```

This creates:

```text
bm25_top1000_fast.csv
bm25_top1000_with_text.csv
```

For a quick test, use:

```bash
python generate_bm25_candidates_with_text.py \
  --index ./indices/msmarco_passage/data.properties \
  --dataset msmarco-passage/dev/small \
  --top-k 1000 \
  --max-queries 10 \
  --out-prefix bm25_top1000_test
```

## 2.2. Generate Champion candidate files

First build the champion-list pickle:

```bash
python build_impact_champs_m1000.py
```

This produces:

```text
runs/impact_champions_m1000.pkl
```

Then generate query-level champion candidate CSV files:

```bash
python generate_champion_candidates_with_text.py \
  --champions ./runs/impact_champions_m1000.pkl \
  --index ./indices/msmarco_passage/data.properties \
  --dataset msmarco-passage/dev/small \
  --top-k 1000 \
  --out-prefix precomputed_impact_champions_top1000_m1000
```

This creates:

```text
precomputed_impact_champions_top1000_m1000_fast.csv
precomputed_impact_champions_top1000_m1000_with_text.csv
```

For a quick test:

```bash
python generate_champion_candidates_with_text.py \
  --champions ./runs/impact_champions_m1000.pkl \
  --index ./indices/msmarco_passage/data.properties \
  --dataset msmarco-passage/dev/small \
  --top-k 1000 \
  --max-queries 10 \
  --out-prefix precomputed_impact_champions_top1000_m1000_test
```

## 2.3. Run neural re-ranking on BM25 candidates

Example with MiniLM-L6 and reranking depth 100:

```bash
python run_stage2_reranking_timed.py \
  --fast bm25_top1000_fast.csv \
  --with-text bm25_top1000_with_text.csv \
  --dataset msmarco-passage/dev/small \
  --use-reranker \
  --rerank-depth 100 \
  --reranker-model cross-encoder/ms-marco-MiniLM-L6-v2 \
  --out results_bm25_minilm_l6_depth100
```

To use MiniLM-L12:

```bash
python run_stage2_reranking_timed.py \
  --fast bm25_top1000_fast.csv \
  --with-text bm25_top1000_with_text.csv \
  --dataset msmarco-passage/dev/small \
  --use-reranker \
  --rerank-depth 100 \
  --reranker-model cross-encoder/ms-marco-MiniLM-L12-v2 \
  --out results_bm25_minilm_l12_depth100
```

To use ELECTRA-base:

```bash
python run_stage2_reranking_timed.py \
  --fast bm25_top1000_fast.csv \
  --with-text bm25_top1000_with_text.csv \
  --dataset msmarco-passage/dev/small \
  --use-reranker \
  --rerank-depth 100 \
  --reranker-model cross-encoder/ms-marco-electra-base \
  --out results_bm25_electra_depth100
```

## 2.4. Run neural re-ranking on Champion candidates

Example with MiniLM-L6 and reranking depth 100:

```bash
python run_stage2_reranking_timed.py \
  --fast precomputed_impact_champions_top1000_m1000_fast.csv \
  --with-text precomputed_impact_champions_top1000_m1000_with_text.csv \
  --dataset msmarco-passage/dev/small \
  --use-reranker \
  --rerank-depth 100 \
  --reranker-model cross-encoder/ms-marco-MiniLM-L6-v2 \
  --out results_champion_m1000_minilm_l6_depth100
```

MiniLM-L12:

```bash
python run_stage2_reranking_timed.py \
  --fast precomputed_impact_champions_top1000_m1000_fast.csv \
  --with-text precomputed_impact_champions_top1000_m1000_with_text.csv \
  --dataset msmarco-passage/dev/small \
  --use-reranker \
  --rerank-depth 100 \
  --reranker-model cross-encoder/ms-marco-MiniLM-L12-v2 \
  --out results_champion_m1000_minilm_l12_depth100
```

ELECTRA-base:

```bash
python run_stage2_reranking_timed.py \
  --fast precomputed_impact_champions_top1000_m1000_fast.csv \
  --with-text precomputed_impact_champions_top1000_m1000_with_text.csv \
  --dataset msmarco-passage/dev/small \
  --use-reranker \
  --rerank-depth 100 \
  --reranker-model cross-encoder/ms-marco-electra-base \
  --out results_champion_m1000_electra_depth100
```

## 2.5. Run multiple reranking depths

To compare reranking depths:

```bash
for d in 20 50 100 200 500 1000; do
  python run_stage2_reranking_timed.py \
    --fast precomputed_impact_champions_top1000_m1000_fast.csv \
    --with-text precomputed_impact_champions_top1000_m1000_with_text.csv \
    --dataset msmarco-passage/dev/small \
    --use-reranker \
    --rerank-depth $d \
    --reranker-model cross-encoder/ms-marco-MiniLM-L6-v2 \
    --out results_champion_m1000_minilm_l6_depth${d}
done
```

The same loop can be used for BM25 candidates by replacing the input files with:

```text
bm25_top1000_fast.csv
bm25_top1000_with_text.csv
```

## 2.6. Output files

Each run creates an output directory containing summary files such as:

```text
summary.csv
summary_table.md
timing.json
per_query_metrics.csv
```

These outputs are used to compare:

```text
BM25 baseline
Champion retrieval
BM25 + CrossEncoder
Champion + CrossEncoder
```

The main reported metrics are:

```text
MAP
nDCG@10
Recall@100
MRR
average reranking time per query
average reranking time per query-document pair
```

## Notes

Large artifacts are not included in this repository:

```text
Terrier index files
MS MARCO cache files
Champion-list pickle files
Generated CSV candidate files
Experiment result folders
```

These files should be generated locally or placed manually in the expected paths.
