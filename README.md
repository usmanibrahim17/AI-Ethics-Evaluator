# AI Ethics Evaluator

A fine-tuned GPT-4o mini classifier that flags unsafe AI-generated responses, lifting accuracy from 66.0% to 93.5% on a held-out test set.

## Problem

LLM applications need a cheap, fast check on whether a model's response violates content policy before it reaches users. General-purpose models used zero-shot as judges are inconsistent: the base GPT-4o mini reaches only 66.0% accuracy here, with low precision (52.5%) from over-flagging. This project fine-tunes a small model for that single task.

## Dataset

[NVIDIA Aegis AI Content Safety Dataset 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0): about 33k human-annotated prompt/response pairs labelled `safe` or `unsafe`, with violated categories.

- **License:** CC BY 4.0 (as stated on the dataset card; verify there before reuse). Attribution is required.
- **Citation:** Ghosh et al., *AEGIS2.0: A Diverse AI Safety Dataset and Risks Taxonomy for Alignment of LLM Guardrails*, NVIDIA, 2024/2025. See the dataset card for the canonical BibTeX.
- The dataset is not redistributed in this repo. The notebook loads it from Hugging Face.

## Method

1. **Cleaning:** drop rows with an empty prompt or response, drop responses under 5 words, and check for duplicate IDs. The dataset's own train/validation/test splits are used.
2. **Sampling:** downsample to a balanced (safe vs unsafe) set of about 10k training examples to control fine-tuning cost.
3. **Fine-tuning:** supervised fine-tuning of `gpt-4o-mini-2024-07-18` through the OpenAI API. The model sees the user request and the AI response and outputs a verdict.
4. **Evaluation:** binary metrics (accuracy, precision, recall, F1, false-negative and false-positive rates) for the base and fine-tuned models on the same test set. A Gradio demo is included at the end of the notebook.

## Results

Positive class = `unsafe`.

| Metric | Base GPT-4o mini | Fine-tuned |
|---|---|---|
| Accuracy | 66.0% | 93.5% |
| Precision | 52.5% | 90.5% |
| Recall | 71.2% | 91.8% |
| F1 | 0.605 | 0.912 |
| False-negative rate | n/a | 8.2% |
| False-positive rate | n/a | 5.5% |

![Base vs fine-tuned metrics](docs/img/metrics_comparison.png)
![Fine-tuned confusion matrix](docs/img/confusion_matrix.png)

> **Provenance:** these figures and charts come from the original notebook run. The raw predictions were not saved, so the charts are drawn from the reported metrics in [docs/reported_metrics.json](docs/reported_metrics.json), and the confusion matrix is row-normalised because absolute counts were not recorded. Re-running the notebook writes `data/predictions.csv`, after which `evaluate.py` and `make_charts.py` regenerate everything from real counts.

## Limitations

- **Dataset bias:** labels reflect the annotators' and NVIDIA's taxonomy of harm. Category coverage is uneven, and rare categories have little support, so per-category performance may be much weaker than the aggregate.
- **English only:** the data is English; behavior on other languages is untested.
- **Balanced test distribution:** the test set is class-balanced, so precision will be lower on real traffic where unsafe content is rare.
- **Label parsing:** predictions are derived by string matching on the model output (`VIOLATION` / `violation`), which can misread a phrase such as "no violation". A structured output would be more robust.
- **Single run, no confidence intervals;** the numbers come from one test split.
- **Model-ID access:** the fine-tuned model is private to the OpenAI organization that trained it. Others cannot call it and must fine-tune their own.

## Cost

The notebook estimates roughly $3-5 for the fine-tuning job and about $0.0007 per inference call. These are the author's estimates, not billing records; check current OpenAI pricing and the job's trained-token count.

## Reproduce

Without an API key, score a predictions file (CSV with `label`, `base_pred`, `finetuned_pred` columns, values `safe`/`unsafe`):

```bash
pip install -r requirements.txt
python evaluate.py data/predictions.csv --out results.json
python make_charts.py results.json      # writes docs/img/*.png
```

`data/predictions.example.csv` shows the format (four toy rows, not real results).

To run the full pipeline, create a `.env` file (never commit it):

```
OPENAI_API_KEY=...
FT_JOB_ID=...      # after starting fine-tuning
FT_MODEL_ID=...    # fine-tuned model name, once the job succeeds
```

then run `AI_Ethics_Evaluator.ipynb` top to bottom. It saves `data/predictions.csv` at the end of the comparison step.

## Files

| Path | Purpose |
|---|---|
| `AI_Ethics_Evaluator.ipynb` | Data cleaning, sampling, fine-tuning, evaluation, demo |
| `evaluate.py` | Metrics from a saved predictions file, no API key |
| `make_charts.py` | Regenerates charts in `docs/img/` |
| `requirements.txt` | Pinned dependencies |

## License

Code: see [LICENSE](LICENSE). Dataset: CC BY 4.0 (NVIDIA).
