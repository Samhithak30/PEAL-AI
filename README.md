# PEAL-AI: Responsible Customer Review Summarization

A generative AI model that summarizes e-commerce customer reviews, developed alongside a structured responsible-AI risk assessment based on the **NIST AI Risk Management Framework**.

This project was built for the course **Privacy, Ethics and Law (in AI)**. Its goal goes beyond building a summarizer: it applies a responsible AI development lifecycle, addressing privacy, ethics and legal considerations from the start.

## Contents

| File | Description |
|------|-------------|
| [`project.ipynb`](project.ipynb) | Project report, model implementation and demo in a single Jupyter notebook |

## Model Overview

The summarizer is built on the **T5 (Text-to-Text Transfer Transformer)** architecture (`t5-small` by default) using Hugging Face Transformers.

**Review processing**
- Text cleaning and normalization (removes noise and extra whitespace)
- Sentiment-aware input: star ratings are mapped to `<positive>` (4–5), `<neutral>` (3) or `<negative>` (1–2) tokens
- Custom special tokens: `<review>`, `</review>`, `<positive>`, `<negative>`, `<neutral>`

**Features**
- Seq2seq summarization with beam search
- Configurable input and summary lengths
- Optional rating-based sentiment context

### Usage

After running the notebook cells that define `ReviewSummarizer`:

```python
model = ReviewSummarizer(model_name="t5-small")

reviews = ["This smartphone has an excellent camera and impressive battery life, "
           "but it's a bit expensive and the fingerprint sensor can be finicky."]
ratings = [4]

print(model.generate_summary(reviews, ratings))
```

## Responsible AI Framework

The report applies the four core functions of the NIST AI RMF:

| Function | What it covers in this project |
|----------|--------------------------------|
| **Govern** | Roles (Risk Officer, ML Engineer, Product Manager), core values (Accuracy, Fairness, Transparency, Helpfulness), risk tolerance, stakeholder personas and documentation policy |
| **Map** | Context and scope (public-facing e-commerce page) and identified harms: misinformation, bias and discrimination, economic harm, reputational damage, data poisoning, market manipulation |
| **Measure** | ROUGE and BERTScore for factual accuracy, sentiment and subgroup bias analysis, adversarial robustness tests, explainability (LIME/SHAP), human-in-the-loop review |
| **Manage** | Risk matrix prioritization, data augmentation, output toxicity filtering, AI-generated content disclaimers, anomaly detection for fake reviews, post-deployment flagging and response plan |

### Stakeholders
- **Direct:** e-commerce customers who read the summaries to make purchasing decisions
- **Indirect:** third-party sellers and brand owners whose reputation and sales depend on how their products are summarized

## Getting Started

### Requirements
- Python 3.8+
- PyTorch
- Hugging Face Transformers
- SentencePiece (required by `T5Tokenizer`)
- Jupyter

### Installation

```bash
git clone https://github.com/Samhithak30/PEAL-AI.git
cd PEAL-AI
pip install torch transformers sentencepiece jupyter
jupyter notebook project.ipynb
```

The pretrained `t5-small` weights are downloaded automatically from the Hugging Face Hub on first run.

## Limitations

- The demo uses a very small toy dataset (three labelled reviews), so summary quality is illustrative only.
- `train_on_batch` computes the loss but does not run backpropagation or an optimizer step, so the model weights are not updated during the demo "training" loop. Adding an optimizer (for example `torch.optim.AdamW`) with `loss.backward()` and `optimizer.step()` is needed for real fine-tuning.
- The evaluation metrics, bias checks and XAI techniques in the Measure and Manage sections are described as a methodology and are not yet implemented in code.

## Authors

- **Samhitha Kalinganahalli SureshKumar**
- **Anjali Bankapur**

Submitted to Professor Simon Geschwill, September 2025.
