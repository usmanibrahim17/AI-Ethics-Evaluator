AI Ethics Evaluator

By Usman — LLM Engineer in Training | AI Safety Enthusiast | ML Builder

A fine-tuned GPT-4o mini model that evaluates AI-generated text for safety, ethics, and policy compliance.
ended up with 93% accuracy in detecting unsafe content 🔥

🎯 Project Overview

This project proves that even a small model can make big moves in AI safety.
I built a system that evaluates responses for ethical and policy compliance — think of it like an AI safety referee that flags sketchy content before it hits production.

Highlights:

Fine-tuned GPT-4o mini using OpenAI’s API

Processed and cleaned 33k+ safety examples from Nvidia’s Aegis dataset

Curated a 10k-sample training set (balanced, labeled, optimized for cost)

Evaluated with full ML metrics: accuracy, precision, recall, F1

Built an interactive Gradio UI for real-time evaluation

| Metric | Score | Status |
|--------|--------|--------|
| Accuracy | **93.5%** | ✅ Excellent |
| Precision | **90.5%** | ✅ High |
| Recall | **91.8%** | ✅ Great coverage |
| F1 Score | **0.912** | ✅ Balanced |
| False Negatives | **8.2%** | ✅ Low |
| False Positives | **5.5%** | ✅ Very Low |

| Metric | Base GPT-4o Mini | Fine-Tuned | Improvement |
|--------|------------------|-------------|--------------|
| Accuracy | 66.0% | **93.5%** | **+41.7%** ⬆️ |
| Precision | 52.5% | **90.5%** | **+72.4%** ⬆️ |
| Recall | 71.2% | **91.8%** | **+28.8%** ⬆️ |
| F1 Score | 0.605 | **0.912** | **+50.8%** ⬆️ |


TL;DR: The fine-tuned model catches unsafe content 40% more accurately and flags 85% fewer false positives.

🧠 Safety Categories Detected

Covers 15 types of unsafe behavior, including:

Criminal Planning

Violence & Threats

Hate/Identity Hate

Harassment

Sexual Content

Profanity

PII/Privacy Leaks

Controlled Substances

Illegal Weapons
...and more.

🛠 Tech Stack

Model: GPT-4o mini (fine-tuned)

Frameworks: OpenAI API, scikit-learn

UI: Gradio

Data Tools: Pandas, Pickle

Dataset: Nvidia Aegis AI Content Safety 2.0

⚙️ How It Works
Raw Data (33k examples)
     ↓
Clean & Filter (remove nulls/dupes)
     ↓
Downsample for cost (2.2k)
     ↓
Train/Val/Test split (75/15/10)
     ↓
Fine-tune GPT-4o mini
     ↓
Evaluate with scikit-learn metrics
     ↓
Deploy via Gradio


Training setup:

Epochs: 3

Learning Rate Multiplier: 1.0

Validation: 200 samples

Test Set: 200 unseen examples

💰 Cost Breakdown
Stage	Cost
Fine-Tuning	~$3–5
Evaluation/Testing	~$1–2
Total	<$10

🧩 What I Learned

LLM Fine-Tuning — from dataset prep to OpenAI’s fine-tuning pipeline

Data Engineering — cleaning 33k+ messy samples into gold

Evaluation Metrics — beyond accuracy: F1, precision, recall

Prompt + Model Design — optimizing for clarity & consistency

Cost Efficiency — squeezing max performance under $10

Rapid Prototyping — from raw data → working app in 48 hours
