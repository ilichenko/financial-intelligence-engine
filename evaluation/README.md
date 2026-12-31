# Evaluation

The evaluation suite measures retrieval and answer behavior using labeled questions. The repository includes synthetic fixtures, question sets and recorded experiments. Original company PDFs and full-text corpora are kept outside Git.

## Run locally

From the project root, run the model-free retrieval check.

```bash
AI_PROVIDER=extractive RETRIEVAL_PROVIDER=bm25 python -m scripts.evaluate_retrieval evaluation/retrieval_cases.json --k 3
```

For experiments using real filings, obtain the specified editions from the issuers or SEC EDGAR and place them at the paths in the relevant datasets. Physical PDF page numbers can vary between editions. Use each script's `--help` for options.

## Results

- [Portfolio verification](reports/portfolio_verification.md)
- [Financial extraction coverage](reports/financial_extraction_coverage_2026-12-03.json)
- [Hybrid retrieval comparison](reports/vector_search_pilot_2026-12-04_expanded_comparison.json)

Recorded experiments reflect the code, models and settings used at the time. Some development questions informed later changes and are unsuitable as independent benchmarks. The regression suite uses synthetic fixtures by default and runs optional real-filing cases when the local corpus is available.
