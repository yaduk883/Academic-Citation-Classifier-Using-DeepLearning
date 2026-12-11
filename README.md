# Academic Citation Intent Classifier

A Streamlit web application for analyzing in-text citations in academic papers and detecting sentences in drafts that are missing citations. It uses SciBERT-based PyTorch models—with no LLM calls—to classify citation intents with word-level attention highlights and recommend supporting papers via Semantic Scholar and OpenAlex.

## Features

- **PDF & Raw Text Paper Analysis (`Upload PDF` / `Paste paper text`)**
  - Extracts text from selectable PDFs using `pypdf` (with hyphenated line-break cleanup) or accepts pasted paper text, including a built-in sample paper.
  - Segments papers into normalized sections (`introduction`, `related_work`, `method`, `experiments`, `results`, `discussion`, `other`) while stopping before `References`, `Bibliography`, and `Acknowledgments`.
  - Automatically detects numeric citations (e.g., `[1]`, `[1, 2]`), narrative author-year citations (e.g., `Beltagy et al. (2019)`), and parenthetical author-year citations (e.g., `(Kingma and Ba, 2015)`).
  - Matches numeric citation markers back to bibliography entries parsed from the `References` section.
  - Classifies each citation into **Background**, **Method**, or **Result Comparison**, displays per-word self-attention highlights and probability breakdowns, supports filtering by intent/section/confidence, and exports results to `citation_intents.csv`.

- **Single Citation Classifier (`Single citation`)**
  - Classifies an individual citation sentence paired with a selected paper section, rendering the predicted intent, class probability bars, and token attention highlights.

- **Missing Citation Detection & Paper Search (`Citation needed`)**
  - Scans uncited body sentences in uploaded draft PDFs or pasted drafts (including a built-in sample draft) to estimate the likelihood that each sentence needs a citation.
  - Provides interactive sensitivity threshold filtering, section filtering, sorting (most likely first or document order), suggested citation intent types, and CSV export (`citation_needed.csv`).
  - Generates keyword search queries for flagged sentences and searches the **Semantic Scholar Graph API** (falling back to the **OpenAlex API**) to retrieve candidate papers and formatted references.

- **Model Benchmarks & Charts**
  - Displays SciCite evaluation metrics and plots (`model_comparison.png`, `confusion_matrix.png`) and, when the citation-needed model is loaded, ACL-cite metrics and its precision-recall curve (`needed_pr_curve.png`).

## Model Architecture

### 1. Citation Intent Classifier (`HybridSciBERTBiLSTM`)
Defined in `app.py`:
- **Encoder:** Pretrained Transformer (`AutoModel` specified by `citation_artifacts/meta.json`).
- **Sequence Modeling:** Single-layer bidirectional LSTM (`hidden_size=192` per direction).
- **Explainable Pooling:** Learned self-attention layer (`Linear -> Tanh -> Linear`) masked to exclude padding and special tokens (`[CLS]`, `[SEP]`), providing normalized word-level attention weights.
- **Section Fusion:** 32-dimensional learned section embedding concatenated with the attention-pooled representation and passed through a `LayerNorm -> Dropout -> Linear -> GELU -> Dropout -> Linear` head over 3 classes (`background`, `method`, `result`).

### 2. Citation-Needed Detector (`CitationNeededModel`)
Defined in `app.py` and configured in `citation_needed_meta.json`:
- **Base Model:** `allenai/scibert_scivocab_uncased` (`max_len=96`), encoding `(cleaned_section_heading, sentence)` pairs and classifying from the `[CLS]` token via `Dropout(0.1)` + `Linear`.
- **Training Dataset:** `ACL-cite` (Gosangi et al., NAACL 2021, CC BY 4.0) — 300,000 training sentences.
- **Test Metrics (`citation_needed_meta.json`):**
  - Precision: `0.716`
  - Recall: `0.668`
  - F1: `0.691`
  - ROC-AUC: `0.930`
  - Average Precision: `0.774`
  - Default threshold: `0.81`

## Project Structure & Required Artifacts

`app.py` expects all model weights, metadata, and evaluation plots inside a `citation_artifacts/` directory in the working directory:

```text
.
├── app.py
├── README.md
└── citation_artifacts/
    ├── meta.json                    # Required: Citation intent model config & SciCite metrics
    ├── hybrid_scibert_bilstm.pt     # Required: Citation intent classifier weights
    ├── model_comparison.png         # Required: Baseline vs. proposed model chart
    ├── confusion_matrix.png         # Required: SciCite confusion matrix chart
    ├── citation_needed.pt           # Optional: Enables the "Citation needed" tab
    ├── citation_needed_meta.json    # Optional: Enables the "Citation needed" tab
    └── needed_pr_curve.png          # Optional: Citation-needed precision-recall curve
```

> **Note:** In this directory, `citation_needed.pt`, `citation_needed_meta.json`, and `needed_pr_curve.png` are located at the root alongside `app.py`. Move or copy them into `citation_artifacts/` together with `meta.json`, `hybrid_scibert_bilstm.pt`, `model_comparison.png`, and `confusion_matrix.png` before launching the app.

## Installation & Setup

### Prerequisites
- Python 3
- Third-party libraries imported by `app.py`:
  - `streamlit`
  - `torch`
  - `transformers`
  - `pypdf`
  - `pandas`
  - `numpy`
  - `requests`

Install dependencies in a virtual environment:

```bash
pip install streamlit torch transformers pypdf pandas numpy requests
```

### Running the App

Make sure the `citation_artifacts/` directory is populated in the project root, then run:

```bash
streamlit run app.py
```

The first run will download the Hugging Face tokenizer and base SciBERT weights (`allenai/scibert_scivocab_uncased` / the encoder listed in `meta.json`) if they are not already cached locally.

### Optional API Keys for Paper Search

Paper recommendations query Semantic Scholar first and fall back to OpenAlex. Both work without authentication, though rate limits may apply. You can optionally supply keys via environment variables before starting Streamlit:

- `SEMANTIC_SCHOLAR_API_KEY`
- `OPENALEX_API_KEY`
