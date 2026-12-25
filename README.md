# DR-RAG: experiment code for the IJPE paper

Code for *DR-RAG: Diverse-Redundancy Retrieval-Augmented Generation for Dependable Question Answering under
Knowledge-Base and Retriever Faults* (M. Babu J and B. A. Virgin, submitted to the International Journal of
Performability Engineering).

Fault-tolerant retrieval-augmented generation with diverse redundancy. A curated OKF knowledge track runs beside Anthropic-style Contextual Retrieval; a risk monitor (CTAM) and a degradation policy (RGDP) decide per query whether to answer, re-retrieve, switch to the healthier track or decline; FAR repairs stale context blurbs after a knowledge-base update.

## Run it on Kaggle (recommended)

1. **Upload the code.** On kaggle.com: *Datasets → New Dataset*, upload a zip of this repository, name it `drrag-ijpe`, keep it private.
2. **Open the notebook.** *Code → New Notebook → File → Import Notebook*, choose `drrag_kaggle.ipynb`.
3. **Settings** (right panel): *Accelerator → GPU T4 x2*, *Internet → on* (needs a phone-verified account). *Add Input → your `drrag-ijpe` dataset*.
4. **Pilot** (about 1 hour): run all cells with `RUN_PILOT = True`. The last line of the pilot prints the **pilot gate** (pass = DR-RAG beats Sufficient Context on at least 2 faults). Send `runs/pilot/report/summary.txt` back.
5. **Full run** (about 6-10 GPU hours): set `RUN_PILOT = False`, `RUN_FULL = True`, then *Save Version → Save & Run All (Commit)*. It runs in the background; close the tab if you like.
6. **If the 12-hour limit cuts it:** create a new version with the previous version's output added as an input and commit again. Every LLM call is cached and every result file is resumable, so nothing is redone.
7. **Second model:** set `RUN_FULL = False`, `RUN_MODEL2 = True`, add the full run's output as input, commit.
8. Download `drrag_results.zip` from the Output tab.

## Run it offline (no GPU, for checking the code)

```bash
pip install numpy scipy pandas scikit-learn matplotlib pyyaml tqdm openai
python -m drrag.cli all --config configs/mock.yaml      # synthetic data + mock LLM, ~30 s
```

## Steps

`python -m drrag.cli <step> --config <yaml> [--set key.sub=value]`

| Step | What it does |
| --- | --- |
| `prepare` | Samples HotpotQA (distractor) and MuSiQue (answerable) questions; pools their paragraphs into one corpus |
| `build` | Writes Contextual Retrieval blurbs, builds the OKF bundle (one concept file per covered entity), embeds everything |
| `calibrate` | Runs validation questions under clean + main faults; fits B3's selector and DR-RAG's CTAM weights and RGDP thresholds |
| `run` | Main comparison (clean + 11 faults x seeds), severity/targeting check, ablations (`--part main/secondary/ablation`) |
| `maintenance` | RQ4 stream: KB update at an epoch, repair policies none / full / FAR (+ FAR ablations) |
| `report` | Tables, figures, paired statistics and the pilot gate in `<run_dir>/report/` |

## Outputs and where they go in the paper

| File in `report/` | Paper |
| --- | --- |
| `table1_sl_kappa1.csv`, `table1_sl_kappa0.csv`, `table1_retention.csv` | Table 1 (RQ1, RQ3) |
| `table_stats_drrag_vs_baselines.csv` | Significance in Sec. 5 (paired bootstrap CI, sign-flip test, Holm) |
| `fig2_fault_window.*` | Fig. 2, service level by epoch through a fault window |
| `fig3_risk_coverage.*`, `table_aurc.csv` | Fig. 3 (RQ2) |
| `table_detection_auroc.csv` | Fault detection AUROC of each signal (RQ2) |
| `table2_maintenance.csv`, `fig4_maintenance.*` | Table 2 / RQ4 |
| `table3_ablation.csv` | Table 3 |
| `table4_overhead.csv` | Table 4 |

## Systems

| ID | System |
| --- | --- |
| B1 | Vanilla hybrid RAG (BM25 + dense, RRF, no blurbs, no reranker) |
| B2 | Contextual Retrieval (blurb-prefixed BM25 + dense, RRF, cross-encoder reranker) |
| B3 | B2 + Sufficient Context selective generation (autorater score + confidence, logistic selector) |
| B4 | Astute RAG on B2 retrieval (t = 1, one internal passage) |
| B5 | CRAG on B2 retrieval (LLM evaluator, web search disabled) |
| B6 | B2 + top OKF concepts appended to the prompt, no gating |
| DRRAG | B2 + OKF track + CTAM risk + RGDP policy (+ FAR in the maintenance study) |

Prompts for B3, B4 and B5 follow the method descriptions in their papers (their exact prompts are published only as figures); corruption prompts are adapted from the MIT-licensed CorruptRAG/RAGStress code.

## Faults

Corpus content: `factual`, `numeric`, `relevance`, `contradiction` · Infrastructure: `outage` (BM25 or dense channel down per query), `rerank_timeout`, `stale_index` (documents missing from the index), `blurb_drift` (context blurbs that no longer match their chunk) · OKF: `okf_stale` (old fact, past `stale_after`), `okf_missing`, `okf_misedit` (wrong fact, fresh timestamp, unverified).

Targeted faults hit the supporting documents of a share rho of the test questions; random faults hit the same number of documents uniformly. Metrics on targeted faults are reported on the affected questions.

## Fault-injection validity

Content and OKF corruptions are written by the LLM, so they are checked: the rewriter sees the gold answer only when
the passage already states it, and an output that states the gold answer (or an alias) is rejected; after three
rejections the answer is replaced by another question's answer of the same type. Blurb drift borrows a blurb from
another question's documents, never from a sibling hop. `report/table_fault_impact.csv` gives each fault's paired
impact against the clean condition, and `summary.txt` warns if a fault does not hurt the baselines. Results written
by older code (`results_version.txt` missing or not `2`) are archived automatically and recomputed from the cache.

## Licence and credits

MIT licence (see `LICENSE`). The content-corruption prompts are adapted from RAGStress
(https://github.com/Salliberg/CorruptRAG-Code, MIT). Baselines follow the published descriptions of Contextual
Retrieval (Anthropic), Sufficient Context and Astute RAG (Google) and CRAG.
