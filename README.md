# Grounded Financial Document Question Answering with RAG

Break Through Tech AI Studio, Fall 2026 | Retail 1B

## Team Members

| Name | GitHub Handle | Contribution |
|------|---------------|--------------|
| Sarayu Poddutoori | @Sarayu-code | Data Analyzing, Insufficient Evidence Handling |
| Amy Rodriguez | @amyherra | Visuals, Testing Pipeline, Website for Project |
| Barbara Semidey | @bsemidey | EDA, Dense Vector Indexing, Compare Configs & Eval |
| Pranavi Veluguleti | @pranavivel | EDA, Model Selection and Tuning, Evaluate Frozen Test Set, Hybrid Retrieve Rerank |

## Project Highlights

- Built an end-to-end retrieval-augmented generation pipeline for answering questions about public financial filings.
- Used overlapping text chunks and a FAISS dense vector index so answers could be traced back to individual filing pages.
- Compared TF-IDF, dense retrieval, hybrid reciprocal-rank fusion, and cross-encoder reranking.
- Added page-level citations and an insufficient-evidence response to reduce unsupported answers.
- Evaluated the final pipeline on a frozen set of 32 FinanceBench questions.
- The final dense retrieval setup achieved **75% Hit@5** and an improvement of **12.5 percentage points** over the TF-IDF baseline on the frozen test set.

## Setup and Installation

The project was developed with Python 3.11.

```bash
git clone https://github.com/Break-Through-Tech/Retail-1B-grounded-financial-document-qa-with-rag.git
cd Retail-1B-grounded-financial-document-qa-with-rag

python3 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt
```

Build the dense index:

```bash
python3 dense_index.py build
```

Search the index with a single question:

```bash
python3 dense_index.py search "What was 3M's FY2018 capital expenditure?"
```

Run the frozen test evaluation:

```bash
python3 run_frozen_test.py
```

The script writes output to `results/frozen_test_results.json`.

Compare configurations:

```bash
python3 compare_configurations.py
```

The project also includes test modules such as `test_dense_index.py`, `test_keyword_baseline.py`, and `test_compare_configurations.py`. They can be run with:

```bash
python3 -m pytest
```

## Project Overview

Financial filings such as 10-K, 10-Q, 8-K, and earnings reports contain detailed tables and long sections of technical language. Finding a specific value or comparing information across filing periods is time-consuming for an analyst.

This project was completed as part of the Break Through Tech AI Studio challenge. Our goal was to build a system that answers financial questions with evidence from the source filing instead of relying only on an LLM's general knowledge. The project focuses on:

- Direct extraction of financial metrics
- Comparisons across reporting periods
- Basic financial calculations
- Evidence synthesis
- Abstaining when the available documents do not support an answer

The work is a research prototype rather than a production financial advisory tool. It is intended to show how retrieval, grounding, citations, and abstention can help users inspect financial information more reliably.

## Data Exploration

We used the public FinanceBench sample available in `data/financebench_merged.jsonl`.

- Source: Patronus AI FinanceBench dataset
- Dataset format: JSON Lines
- Original public sample size: 150 questions
- Source filing types: 10-K, 10-Q, 8-K, and earnings materials
- Processed corpus: 168 evidence pages
- Dense-index chunks: 563 passages
- Development set: 118 questions
- Frozen test set: 32 questions

The benchmark file includes a question, reference answer, human justification, evidence passage, company, filing metadata, page number, and source-document link.

### Data preparation

The preparation notebook created three main derived files under `data/processed/`:

- `corpus_pages.jsonl`: the unique evidence pages used for retrieval
- `eval_questions.jsonl`: questions and gold answers for evaluation
- `test_ids.json`: the frozen document-level development/test split

We kept questions from the same source filing out of both splits using a fixed seed of 42. This prevents the development set from giving away answers for the same filing in the frozen test set.

Each filing page was split into 150-word chunks with a 30-word overlap. The chunks retained:

- Company
- Document name
- Document period
- Document type
- GICS sector
- Page number
- Source-document link

Chunking created a trade-off. Larger chunks preserve more context, while smaller chunks are easier for the embedding model to match. The overlap was used to reduce the chance that a sentence or table entry would be split in a way that lost its meaning.

## Model Development

### Retrieval approaches

We first built a TF-IDF baseline using word unigrams and English stop words. This baseline is fast and interpretable, but it is sensitive to exact wording.

We also created a dense retrieval index using:

- `sentence-transformers/all-MiniLM-L6-v2`
- 384-dimensional embeddings
- A 150-word chunk size
- A 30-word overlap
- A FAISS `IndexFlatIP` cosine-similarity index

The dense retriever embeds each question and retrieves semantically similar passages. The development results were:

| Retrieval setup | Hit@5 | MRR@10 |
|-----------------|------:|-------:|
| TF-IDF keyword search | 53.4% | 35.7% |
| Dense FAISS search | 77.1% | 57.2% |
| Hybrid reciprocal-rank fusion | 74.6% | 53.7% |
| Hybrid with cross-encoder reranking | 65.3% | 48.4% |

Dense retrieval was selected for the final pipeline because it provided the strongest development retrieval performance. The reranked setup was slower and returned more difficult trade-offs around abstention, so it was not used in the frozen-test answer generation run.

We also tested a hybrid configuration that combined:
- TF-IDF and dense retrieval through reciprocal-rank fusion
- Reranked using cross-encoder/ms-marco-MiniLM-L-6-v2
- Scores each question–passage pair for semantic relevance.

### Answer generation

The answer-generation component uses `Qwen2.5-3B-Instruct` from Hugging Face. It receives the top five retrieved passages and a prompt requiring it to:

- Use only the retrieved passages
- Explain calculations step by step
- Cite every material fact or number
- Use `[DocName, Page X]` citation syntax
- Begin a yes/no answer with “Yes” or “No”
- End with a “Final answer:” line
- Abstain when the documents do not contain enough evidence

Generation uses deterministic settings: `temperature=0.0` and `do_sample=False`. The code can route the model to CUDA, Apple MPS, or CPU. The minimum evidence threshold is 0.28.

## Results and Key Findings

### Frozen test retrieval

The frozen test contains 32 questions and was evaluated only once after development tuning was complete.

| Metric | Result |
|--------|-------:|
| Hit@5 | 75.0% (24/32) |
| TF-IDF baseline Hit@5 | 62.5% (20/32) |
| Improvement over TF-IDF | 12.5 percentage points |
| Answer accuracy (automatic match) | 9.4% (3/32), target ≥ 55% |
| Abstention rate | 34.38% (11/32) |
| Mean end-to-end latency | 17.334 seconds |
| Model calls per question | 2 |

The final retrieval setup met the project target of at least 70% Hit@5 and improved on the keyword baseline by more than 10 percentage points.

Answer accuracy did not meet the 55% target. The automatic score (`score_32Results.py`) uses strict number and text matching, so it undercounts correct free-text answers that are worded differently from the gold answer. Even so, the human review below confirms that answer quality, not retrieval, is the main gap.

The answer-generation evaluation also found areas that need improvement:

- 21 questions were answered rather than abstained
- 9 of 21 answers were judged fully supported
- 12 of 21 answered responses contained unsupported material
- 25 of 44 human-reviewed citations were supported
- 19 of 44 citations were unsupported

These results mean the system is better at locating relevant evidence than consistently grounding the final response and citations. The unsupported-answer rate and citation correctness did not meet the project's initial targets. The main failure categories were retrieval misses, false abstentions, calculation mistakes, misread table values, and citation formatting or support errors. Some of these failures, such as calculation mistakes and misread table values, may improve with a stronger generation model. Others, such as retrieval misses, need better table-aware retrieval rather than a bigger model.

![TF-IDF, dense, hybrid, and reranked search](images/graphs.png)

## Next Steps

The main limitation is answer grounding. A stronger table-aware retrieval and citation process should be the first priority, followed by testing a larger generation model.

Future work could include:

- Table-specific parsing that preserves row and column context
- Better reranking with calibrated abstention thresholds
- Human evaluation using a larger and more balanced set of questions
- Multi-document reasoning
- Testing a larger or domain-tuned generation model
- Monitoring for latency and unsupported outputs in a deployed setting

Before production use, answers should receive human review, especially for material financial decisions or regulatory reporting.

## License

We have not chosen a license yet.

## References

- Patronus AI, [FinanceBench dataset](https://huggingface.co/datasets/PatronusAI/financebench)
- FinanceBench [reference repository and source PDFs](https://github.com/patronus-ai/financebench)
- Hugging Face, [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- Sentence Transformers
- FAISS documentation for dense vector similarity search

## Acknowledgements

We thank our Challenge Advisor, SaiSandeep Kantareddy, our AI Coach, Alexandra Ladyzhensky, host company representatives, and the Break Through Tech program team for their guidance and support throughout the project.
