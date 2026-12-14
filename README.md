# Academic Citation Classifier Using Deep Learning

This project is an academic citation intent classifier that reads a research paper (PDF or text), detects every in-text citation, and classifies why it was cited as Background, Method, or Result Comparison. It uses a hybrid SciBERT + BiLSTM model with attention and section-aware fusion, reaching a Macro-F1 of about 0.84 on SciCite, and shows its reasoning through a Streamlit app with highlighted key words..

### Try it on Streamlit- https://academic-citation-classifier-using-deeplearning.streamlit.app/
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
academic-citation-classifier-using-deeplearning/
├── app.py
├── requirements.txt
└── citation_artifacts/
    ├── meta.json
    ├── confusion_matrix.png
    └── model_comparison.png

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


```bash
streamlit run app.py
```

The first run will download the Hugging Face tokenizer and base SciBERT weights (`allenai/scibert_scivocab_uncased` / the encoder listed in `meta.json`) if they are not already cached locally.
