import io
import os
import sys
import subprocess
import streamlit as st

if __name__ == "__main__" and not st.runtime.exists() and not os.environ.get("_ACC_STREAMLIT_BOOTSTRAPPED"):
    env = os.environ.copy()
    env["_ACC_STREAMLIT_BOOTSTRAPPED"] = "1"
    try:
        code = subprocess.call(
            [sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__), *sys.argv[1:]],
            env=env,
        )
    except KeyboardInterrupt:
        code = 0
    raise SystemExit(code)

import re
import json
import html
import hashlib
import tempfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import requests
from pypdf import PdfReader
from transformers import AutoConfig, AutoModel, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_SUB_DIR = os.path.join(BASE_DIR, "citation_artifacts")
ARTIFACTS_DIR = _SUB_DIR if os.path.exists(os.path.join(_SUB_DIR, "meta.json")) else BASE_DIR
MODEL_URL = "https://github.com/yaduk883/Academic-Citation-Classifier-Using-DeepLearning/releases/download/v1.0/hybrid_scibert_bilstm.pt"
NEEDED_MODEL_URL = "https://github.com/yaduk883/Academic-Citation-Classifier-Using-DeepLearning/releases/download/v1.0/citation_needed.pt"

st.set_page_config(page_title="Academic Citation Classifier", page_icon="📚", layout="wide")

APP_CSS = """
<style>
.stApp { background: #f4f6fb; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px; }
header[data-testid="stHeader"] { background: transparent; }
.hero { background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 58%, #0ea5e9 100%); border-radius: 20px; padding: 30px 34px; margin-bottom: 22px; box-shadow: 0 14px 34px rgba(37,99,235,.26); }
.hero h1 { margin: 0 0 8px 0; font-size: 31px; font-weight: 800; color: #ffffff !important; letter-spacing: -.01em; }
.hero p { margin: 0; font-size: 15px; color: #e0ecff !important; line-height: 1.55; max-width: 780px; }
.stat { background: #ffffff; border: 1px solid #e5e9f2; border-top: 4px solid var(--c); border-radius: 14px; padding: 16px 18px; box-shadow: 0 2px 10px rgba(15,23,42,.05); }
.stat .v { font-size: 32px; font-weight: 800; color: var(--c); line-height: 1.1; }
.stat .l { font-size: 11.5px; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; color: #64748b; margin-top: 4px; }
.dist { display: flex; height: 10px; border-radius: 999px; overflow: hidden; background: #e2e8f0; margin: 14px 0 6px 0; }
.dist div { height: 100%; }
.legend { font-size: 12.5px; color: #475569; margin-bottom: 8px; }
.legend i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin: 0 5px 0 12px; }
.card { background: #ffffff; border: 1px solid #e5e9f2; border-left: 6px solid var(--c); border-radius: 14px; padding: 16px 20px 14px 20px; margin: 14px 0 4px 0; box-shadow: 0 2px 10px rgba(15,23,42,.05); transition: box-shadow .15s ease, transform .15s ease; }
.card:hover { box-shadow: 0 8px 22px rgba(15,23,42,.12); transform: translateY(-1px); }
.card-top { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 10px; }
.badge { color: #ffffff; font-weight: 700; font-size: 12.5px; border-radius: 999px; padding: 4px 12px; background: var(--c); }
.meta { font-size: 12.5px; color: #64748b; font-weight: 600; }
.idx { margin-left: auto; font-size: 12.5px; color: #94a3b8; font-weight: 700; }
.chips { margin-bottom: 10px; }
.chip { display: inline-block; background: #f1f5f9; color: #334155; border: 1px solid #e2e8f0; border-radius: 8px; padding: 2px 9px; font-size: 12.5px; font-family: ui-monospace, Menlo, Consolas, monospace; margin: 0 6px 6px 0; }
.sent { font-size: 15px; line-height: 2.0; color: #0f172a; }
.hl { padding: 2px 5px; border-radius: 5px; cursor: help; display: inline-block; margin: 1px 0; }
.result-box { background: #ffffff; border: 1px solid #e5e9f2; border-left: 7px solid var(--c); border-radius: 16px; padding: 20px 24px; box-shadow: 0 6px 20px rgba(15,23,42,.07); margin: 10px 0 14px 0; }
.result-box h3 { margin: 0 0 4px 0; color: var(--c) !important; font-size: 24px; font-weight: 800; }
.result-box p { margin: 0; color: #475569; font-size: 14.5px; }
.prow { display: flex; align-items: center; gap: 12px; margin: 7px 0; font-size: 13.5px; color: #0f172a; }
.prow .n { width: 140px; font-weight: 600; }
.prow .bar { flex: 1; height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
.prow .bar div { height: 100%; border-radius: 999px; }
.prow .p { width: 56px; text-align: right; font-weight: 700; }
.refbox { background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 10px; padding: 10px 14px; font-size: 13px; color: #334155; margin-top: 10px; }
.section-title { font-size: 19px; font-weight: 800; color: #0f172a; margin: 22px 0 4px 0; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #dbe2ee; }
.stTabs [data-baseweb="tab"] { height: 44px; padding: 0 18px; border-radius: 10px 10px 0 0; font-weight: 600; }
div[data-testid="stExpander"] { background: #ffffff; border-radius: 12px; border: 1px solid #e5e9f2; }
.stButton > button[kind="primary"] { background: linear-gradient(135deg, #2563eb, #0ea5e9); border: 0; border-radius: 10px; font-weight: 700; padding: .5rem 1.4rem; }
.stButton > button { border-radius: 10px; font-weight: 600; }
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


def normalize_section(sec):
    s = str(sec or "").lower().strip()
    if any(k in s for k in ["intro", "background", "overview"]):
        return "introduction"
    if any(k in s for k in ["related", "prior", "literature", "previous"]):
        return "related_work"
    if any(k in s for k in ["method", "approach", "model", "algorithm", "material", "implement", "design", "architect", "framework"]):
        return "method"
    if any(k in s for k in ["experim", "eval", "setup", "dataset", "test", "ablation"]):
        return "experiments"
    if any(k in s for k in ["result", "finding", "performance", "analysis"]):
        return "results"
    if any(k in s for k in ["discuss", "conclu", "future", "limit"]):
        return "discussion"
    return "other"

SECTION_HEADER_RE = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+)?("
    r"abstract|introduction|background|related\s+work|literature\s+review|prior\s+work|"
    r"method(?:ology|s)?|proposed\s+(?:method|approach|system|model)|approach|materials?\s+and\s+methods?|"
    r"experiments?|experimental\s+(?:setup|results|evaluation)|evaluation|"
    r"results?(?:\s+and\s+discussion)?|discussion|conclusions?(?:\s+and\s+future\s+work)?|"
    r"acknowledg(?:e)?ments?|references|bibliography"
    r")\s*$",
    re.IGNORECASE,
)

STOP_SECTIONS = {"references", "bibliography", "acknowledgments", "acknowledgements"}

NUMERIC_CITE_RE = re.compile(r"\[\s*\d+(?:\s*(?:[-–,;\s]+)\s*\d+)*\s*\]")
PAREN_AUTHOR_YEAR_RE = re.compile(r"\([^()]{2,160}?(?:19|20)\d{2}[a-z]?[^()]{0,40}?\)")
NARRATIVE_AUTHOR_YEAR_RE = re.compile(
    r"\b[A-Z][A-Za-z'\-]+(?:\s+(?:et\s+al\.|(?:and|&)\s+[A-Z][A-Za-z'\-]+))?\s*\(\s*(?:19|20)\d{2}[a-z]?\s*\)"
)

ABBREV_PROTECT = [
    "et al.", "Fig.", "Figs.", "Eq.", "Eqs.", "Sec.", "Tab.", "Table.",
    "e.g.", "i.e.", "vs.", "Dr.", "Prof.", "No.", "Vol.", "pp.", "cf.", "Ref."
]

def split_sentences_academic(text: str):
    protected = text
    for i, abbr in enumerate(ABBREV_PROTECT):
        protected = re.sub(re.escape(abbr), f"__ABBR{i}__", protected, flags=re.IGNORECASE)
    protected = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", protected)
    raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[\(])", protected)
    sents = []
    for s in raw_sents:
        s = s.replace("__DOT__", ".")
        for i, abbr in enumerate(ABBREV_PROTECT):
            s = s.replace(f"__ABBR{i}__", abbr)
        s = re.sub(r"\s+", " ", s).strip()
        if len(s) >= 35:
            sents.append(s)
    return sents

def find_citation_markers(sentence: str):
    markers = []
    for m in NUMERIC_CITE_RE.finditer(sentence):
        markers.append(m.group(0))
    for m in NARRATIVE_AUTHOR_YEAR_RE.finditer(sentence):
        markers.append(m.group(0))
    for m in PAREN_AUTHOR_YEAR_RE.finditer(sentence):
        txt = m.group(0)
        if re.search(r"[A-Z][a-z]{1,}", txt):
            if not any(txt in existing for existing in markers):
                markers.append(txt)
    seen, unique = set(), []
    for mk in markers:
        if mk not in seen:
            seen.add(mk)
            unique.append(mk)
    return unique

def parse_references_map(ref_text: str):
    ref_map = {}
    if not ref_text.strip():
        return ref_map
    entries = re.split(r"\n(?=\s*\[\d+\])", ref_text)
    for ent in entries:
        m = re.match(r"^\s*\[(\d+)\]\s*(.+)", ent, re.DOTALL)
        if m:
            ref_map[m.group(1)] = re.sub(r"\s+", " ", m.group(2)).strip()[:260]
    return ref_map

def read_pdf_bytes(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(txt)
    return "\n".join(pages)

def split_into_sections(raw_text: str):
    text = re.sub(r"-\s*\n\s*", "", raw_text)
    lines = text.splitlines()

    current_raw_sec = "Introduction"
    section_blocks, buf, ref_lines = [], [], []
    in_refs = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            buf.append("")
            continue
        m = SECTION_HEADER_RE.match(stripped)
        if m and len(stripped) <= 65:
            heading_name = m.group(1).strip().lower()
            if in_refs:
                ref_lines.append(stripped)
                continue
            if buf:
                section_blocks.append((current_raw_sec, "\n".join(buf)))
                buf = []
            if any(st_kw in heading_name for st_kw in STOP_SECTIONS):
                in_refs = True
                continue
            current_raw_sec = stripped
        else:
            if in_refs:
                ref_lines.append(stripped)
            else:
                buf.append(stripped)

    if buf and not in_refs:
        section_blocks.append((current_raw_sec, "\n".join(buf)))

    return section_blocks, ref_lines


def extract_citations_from_paper(raw_text: str):
    section_blocks, ref_lines = split_into_sections(raw_text)
    ref_map = parse_references_map("\n".join(ref_lines))
    extracted, seen_sents = [], set()

    for raw_sec, block in section_blocks:
        para_text = re.sub(r"(?<!\n)\n(?!\n)", " ", block)
        sec_norm = normalize_section(raw_sec)
        for sent in split_sentences_academic(para_text):
            markers = find_citation_markers(sent)
            if markers and sent not in seen_sents:
                seen_sents.add(sent)
                matched_refs = []
                for mk in markers:
                    for num in re.findall(r"\d+", mk):
                        if num in ref_map and ref_map[num] not in matched_refs:
                            matched_refs.append(f"[{num}] {ref_map[num]}")
                extracted.append({
                    "markers": markers,
                    "sentence": sent,
                    "raw_section": raw_sec,
                    "section": sec_norm,
                    "matched_refs": matched_refs,
                })
    return extracted, len(ref_map)

class HybridSciBERTBiLSTM(nn.Module):
    def __init__(self, model_name, n_sec=7, lstm_hidden=192, n_classes=3, cls_id=102, sep_id=103):
        super().__init__()
        self.cls_id = cls_id
        self.sep_id = sep_id
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name))
        enc_dim = self.encoder.config.hidden_size
        self.bilstm = nn.LSTM(enc_dim, lstm_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Sequential(nn.Linear(lstm_hidden * 2, 128), nn.Tanh(), nn.Linear(128, 1))
        self.sec_emb = nn.Embedding(n_sec, 32)
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_hidden * 2 + 32),
            nn.Dropout(0.25),
            nn.Linear(lstm_hidden * 2 + 32, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, input_ids, attention_mask, section):
        seq_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        lstm_out, _ = self.bilstm(seq_out)
        content_mask = attention_mask.bool() & (input_ids != self.cls_id) & (input_ids != self.sep_id)
        empty_rows = ~content_mask.any(dim=1)
        if empty_rows.any():
            content_mask[empty_rows] = attention_mask[empty_rows].bool()
        scores = self.attn(lstm_out).squeeze(-1).masked_fill(~content_mask, -1e4)
        attn_weights = torch.softmax(scores, dim=-1)
        pooled = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)
        logits = self.classifier(torch.cat([pooled, self.sec_emb(section)], dim=-1))
        return logits, attn_weights

def resolve_artifact_url(key, fallback=""):
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return env_val
    try:
        secret_val = str(st.secrets.get(key, "")).strip()
        if secret_val:
            return secret_val
    except Exception:
        pass
    return fallback.strip()


def ensure_weights_file(local_path, url, label):
    """Return local weights path, downloading from Release URL once if missing."""
    if os.path.exists(local_path):
        return local_path
    if not url:
        return None
    filename = os.path.basename(local_path)
    target_dir = os.path.dirname(local_path)
    try:
        os.makedirs(target_dir, exist_ok=True)
        probe = os.path.join(target_dir, f".{filename}.writecheck")
        with open(probe, "wb"):
            pass
        os.remove(probe)
        dest_path = local_path
    except OSError:
        cache_dir = os.path.join(tempfile.gettempdir(), "academic_citation_classifier")
        os.makedirs(cache_dir, exist_ok=True)
        dest_path = os.path.join(cache_dir, filename)
        if os.path.exists(dest_path):
            return dest_path

    tmp_path = dest_path + ".tmp"
    with st.spinner(f"Downloading {label} (first-run setup)..."):
        try:
            with requests.get(url, stream=True, timeout=180) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            os.replace(tmp_path, dest_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
    return dest_path


def load_checkpoint_into(model, weights_path):
    """Map trained weights directly from disk to minimize startup RAM on CPU hosts."""
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state_dict, assign=True)
    model.eval()


@st.cache_resource
def load_system(weights_path):
    with open(os.path.join(ARTIFACTS_DIR, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    tok = AutoTokenizer.from_pretrained(meta["model_name"])
    model = HybridSciBERTBiLSTM(
        meta["model_name"],
        n_sec=len(meta["sections"]),
        n_classes=len(meta["labels"]),
        cls_id=meta.get("cls_id", tok.cls_token_id),
        sep_id=meta.get("sep_id", tok.sep_token_id),
    )
    load_checkpoint_into(model, weights_path)
    return meta, tok, model


try:
    _main_weights = ensure_weights_file(
        os.path.join(ARTIFACTS_DIR, "hybrid_scibert_bilstm.pt"),
        resolve_artifact_url("CITATION_MODEL_URL", MODEL_URL),
        "citation classifier weights",
    )
except requests.RequestException as exc:
    st.error(
        f"Failed to download `hybrid_scibert_bilstm.pt`: {exc}. "
        "Verify that your GitHub Release asset link is valid and that the repository is Public."
    )
    st.stop()

if not _main_weights:
    st.error(
        "Missing model weights: `hybrid_scibert_bilstm.pt` was not found alongside the app and "
        "`CITATION_MODEL_URL` is not configured. Add `CITATION_MODEL_URL` (the direct GitHub Release "
        "asset URL) in Streamlit Cloud **App settings -> Secrets** or set `MODEL_URL` in `app.py`, then reboot."
    )
    st.stop()

meta, tok, model = load_system(_main_weights)
SEC2ID = {s: i for i, s in enumerate(meta["sections"])}


INTENT_INFO = {
    "background": {"name": "Background", "color": "#2563eb", "desc": "Provides prior context, domain definitions, or general literature foundation."},
    "method": {"name": "Method", "color": "#059669", "desc": "Adopts an algorithm, dataset, protocol, or tool from the cited paper."},
    "result": {"name": "Result Comparison", "color": "#d97706", "desc": "Compares, supports, or contrasts experimental findings against the cited study."},
}

SAMPLE_PAPER = """1. Introduction
Pretrained language models trained on scientific corpora have significantly improved automated literature analysis and citation understanding (Beltagy et al., 2019).
Early bibliometric studies established that raw citation counts overlook the rhetorical purpose behind each reference [1, 2].
Understanding whether a citation reflects background context, adopted methodology, or direct result comparison helps researchers prioritize key papers [2].

2. Methodology
Following the optimization protocol introduced by Kingma and Ba (2015), we train our hybrid network using AdamW with cosine learning rate warmup.
We initialize token representations using SciBERT [3] and pass the contextual sequence through a Bidirectional LSTM with learned self-attention pooling.
To mitigate class imbalance across scientific domains, we adopt the structural section-scaffold strategy proposed by Cohan et al. (2019).

3. Experiments and Results
Our hybrid architecture reaches 85.4% Macro-F1 on the SciCite benchmark, significantly outperforming the standalone BiLSTM baseline reported by Cohan et al. (2019).
Compared to general-domain BERT [4], scientific pretraining reduces misclassification between Method and Background citations by 6.2%.

References
[1] Garfield, E. (1964). Can citation indexing be automated? Statistical Association Methods for Mechanized Documentation.
[2] Teufel, S., Siddharthan, A., and Tidhar, D. (2006). Automatic classification of citation function. EMNLP.
[3] Beltagy, I., Lo, K., and Cohan, A. (2019). SciBERT: A Pretrained Language Model for Scientific Text. EMNLP.
[4] Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL.
"""

def predict_with_explanation(sentence: str, section: str):
    sec_key = section if section in SEC2ID else "other"
    enc = tok(sentence, truncation=True, max_length=meta["max_len"], return_tensors="pt")
    sec_t = torch.tensor([SEC2ID[sec_key]], dtype=torch.long)
    with torch.no_grad():
        logits, attn = model(enc["input_ids"], enc["attention_mask"], sec_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
        weights = attn.squeeze(0).numpy()

    tokens = tok.convert_ids_to_tokens(enc["input_ids"].squeeze(0).tolist())
    words, w_scores = [], []
    for t, w in zip(tokens, weights):
        if t in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        if t.startswith("##") and words:
            words[-1] += t[2:]
            w_scores[-1] += float(w)
        else:
            words.append(t)
            w_scores.append(float(w))

    max_w = max(w_scores) if w_scores else 1.0
    norm_scores = [s / max(max_w, 1e-6) for s in w_scores]
    return probs, words, norm_scores


NEEDED_META_PATH = os.path.join(ARTIFACTS_DIR, "citation_needed_meta.json")
NEEDED_WEIGHTS_PATH = os.path.join(ARTIFACTS_DIR, "citation_needed.pt")
NEEDED_COLOR = "#7c3aed"

SAMPLE_DRAFT = """1. Introduction
Pretrained language models have become the dominant approach for many natural language processing tasks. Scientific text poses additional challenges because it contains dense terminology and long sentences. Several studies have shown that domain-specific pretraining improves performance on scientific benchmarks. In this paper we study how citations are used to support claims in research articles.

2. Related Work
Citation analysis has a long history in bibliometrics and information retrieval. Early work relied on hand-crafted features and shallow classifiers, while recent systems use deep neural encoders. Transformer encoders such as SciBERT (Beltagy et al., 2019) are widely used for scientific text. Automatic citation recommendation can help authors find relevant literature faster.

3. Method
We fine-tune a SciBERT encoder with a linear classification head. The model receives the section heading and the sentence as a pair of inputs. Optimization uses the Adam optimizer (Kingma and Ba, 2015) with a linear learning-rate schedule.

4. Results
Our model outperforms a BiLSTM baseline on the held-out test set. The improvement is largest for sentences in the related work section. Transformer models are known to be sensitive to the choice of learning rate.

References
[1] Beltagy, I., Lo, K., Cohan, A. SciBERT: A pretrained language model for scientific text. EMNLP 2019.
[2] Kingma, D., Ba, J. Adam: A method for stochastic optimization. ICLR 2015.
"""



class CitationNeededModel(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name))
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        return self.head(self.drop(hidden[:, 0]))


@st.cache_resource
def load_needed_system(weights_path):
    with open(NEEDED_META_PATH, encoding="utf-8") as f:
        nmeta = json.load(f)
    ntok = AutoTokenizer.from_pretrained(nmeta["model_name"])
    nmodel = CitationNeededModel(nmeta["model_name"])
    load_checkpoint_into(nmodel, weights_path)
    return nmeta, ntok, nmodel


def load_needed_metadata():
    if not os.path.exists(NEEDED_META_PATH):
        return None
    with open(NEEDED_META_PATH, encoding="utf-8") as f:
        return json.load(f)


NEEDED_META = load_needed_metadata()
NEEDED_READY = NEEDED_META is not None and (
    os.path.exists(NEEDED_WEIGHTS_PATH)
    or bool(resolve_artifact_url("CITATION_NEEDED_MODEL_URL", NEEDED_MODEL_URL))
)


def get_needed_system():
    try:
        weights_path = ensure_weights_file(
            NEEDED_WEIGHTS_PATH,
            resolve_artifact_url("CITATION_NEEDED_MODEL_URL", NEEDED_MODEL_URL),
            "citation-needed detector weights",
        )
    except requests.RequestException as exc:
        st.error(f"Failed to download `citation_needed.pt`: {exc}.")
        st.stop()
    if not weights_path:
        st.error("Missing `citation_needed.pt` and `CITATION_NEEDED_MODEL_URL` is not configured.")
        st.stop()
    return load_needed_system(weights_path)


def clean_heading(heading):
    s = re.sub(r"^\s*(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+", "", str(heading or "")).strip().lower()
    s = " ".join(s.split()[:8])
    return s or "unknown"


def is_body_sentence(sentence):
    letters = sum(ch.isalpha() for ch in sentence)
    return len(sentence.split()) >= 6 and letters / max(len(sentence), 1) >= 0.6


def extract_uncited_sentences(raw_text):
    section_blocks, _ = split_into_sections(raw_text)
    items, seen = [], set()
    for raw_sec, block in section_blocks:
        para_text = re.sub(r"(?<!\n)\n(?!\n)", " ", block)
        sec_norm = normalize_section(raw_sec)
        for sent in split_sentences_academic(para_text):
            if sent in seen or find_citation_markers(sent) or not is_body_sentence(sent):
                continue
            seen.add(sent)
            items.append({"sentence": sent, "raw_section": raw_sec, "section": sec_norm})
    return items


def score_needed(sentences, raw_sections, batch_size=32):
    nmeta, ntok, nmodel = get_needed_system()
    sections = [clean_heading(s) for s in raw_sections]
    probs = []
    for i in range(0, len(sentences), batch_size):
        enc = ntok(
            sections[i:i + batch_size],
            sentences[i:i + batch_size],
            truncation="only_second",
            max_length=nmeta["max_len"],
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: enc[k] for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc}
        with torch.no_grad():
            logits = nmodel(**inputs)
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
    return probs


@st.cache_data(show_spinner=False)
def find_citation_gaps(raw_text):
    items = extract_uncited_sentences(raw_text)
    if not items:
        return []
    probs = score_needed([it["sentence"] for it in items], [it["raw_section"] for it in items])
    for n, (it, p) in enumerate(zip(items, probs), 1):
        it["id"] = n
        it["prob"] = float(p)
    return items


@st.cache_data(show_spinner=False)
def suggest_citation_type(sentence, section):
    probs, _, _ = predict_with_explanation(sentence, section)
    top = int(np.argmax(probs))
    return meta["labels"][top], float(probs[top])


STOPWORDS = set(
    "the and for with that this from are was were have has had been can will which their these those such also into than then "
    "more most other using used use show shown shows however while between based paper work results approach method methods "
    "propose proposed present new study studies our they its not but one two many several often well both each among within "
    "over under about due may might could would should although since because through across different various recent recently "
    "large high number first second further here there where when what how why who whose them being does did doing done make "
    "made makes many much very just only even still yet".split()
)


def build_search_query(sentence, max_terms=8):
    words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", sentence.lower())
    unique = []
    for w in words:
        if w not in STOPWORDS and w not in unique:
            unique.append(w)
    keep = set(sorted(unique, key=len, reverse=True)[:max_terms])
    return " ".join(w for w in unique if w in keep)


def search_semantic_scholar(query):
    resp = requests.get(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params={"query": query, "limit": 5, "fields": "title,authors,year,venue,citationCount,url"},
        timeout=15,
    )
    resp.raise_for_status()
    return [
        {
            "title": p.get("title") or "",
            "authors": [a.get("name", "") for a in (p.get("authors") or [])],
            "year": p.get("year"),
            "venue": p.get("venue") or "",
            "citations": p.get("citationCount"),
            "url": p.get("url") or "",
        }
        for p in resp.json().get("data", [])
    ]


def search_openalex(query):
    params = {
        "search": query,
        "per-page": 5,
        "select": "id,display_name,publication_year,authorships,cited_by_count,doi,primary_location",
    }
    resp = requests.get("https://api.openalex.org/works", params=params, timeout=15)
    resp.raise_for_status()
    papers = []
    for w in resp.json().get("results", []):
        source = (w.get("primary_location") or {}).get("source") or {}
        papers.append({
            "title": w.get("display_name") or "",
            "authors": [(a.get("author") or {}).get("display_name", "") for a in (w.get("authorships") or [])],
            "year": w.get("publication_year"),
            "venue": source.get("display_name") or "",
            "citations": w.get("cited_by_count"),
            "url": w.get("doi") or w.get("id") or "",
        })
    return papers


def search_papers(query):
    cache = st.session_state.setdefault("paper_cache", {})
    if query in cache:
        return cache[query]
    errors = []
    for name, fn in (("Semantic Scholar", search_semantic_scholar), ("OpenAlex", search_openalex)):
        try:
            papers = [p for p in fn(query) if p["title"]]
        except (requests.RequestException, ValueError) as exc:
            errors.append(f"{name}: {exc.__class__.__name__}")
            continue
        if papers:
            result = {"papers": papers, "source": name, "error": ""}
            cache[query] = result
            return result
        errors.append(f"{name}: no results")
    return {"papers": [], "source": "", "error": "; ".join(errors)}


def format_reference(p):
    names = [n for n in p["authors"] if n]
    who = f"{names[0]} et al." if len(names) > 3 else (", ".join(names) or "Unknown authors")
    venue = f" {p['venue']}." if p["venue"] else ""
    return f"{who} ({p['year'] or 'n.d.'}). {p['title'].rstrip('.')}.{venue}"


def hex_to_rgb(hex_color):
    h = hex_color.lstrip("#")
    return ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))


def highlight_html(words, scores, color):
    rgb = hex_to_rgb(color)
    spans = []
    for word, score in zip(words, scores):
        safe = html.escape(word)
        if score > 0.25:
            alpha = round(min(0.8, score * 0.8), 2)
            spans.append(f"<span class='hl' style='background:rgba({rgb},{alpha})' title='Attention weight: {score:.2f}'>{safe}</span>")
        else:
            spans.append(safe)
    return " ".join(spans)


def prob_bars_html(probs):
    rows = []
    for key, p in zip(meta["labels"], probs):
        info = INTENT_INFO[key]
        rows.append(
            f"<div class='prow'><div class='n'>{info['name']}</div>"
            f"<div class='bar'><div style='width:{p * 100:.1f}%;background:{info['color']}'></div></div>"
            f"<div class='p'>{p * 100:.1f}%</div></div>"
        )
    return "".join(rows)


def stat_card(value, label, color):
    return f"<div class='stat' style='--c:{color}'><div class='v'>{value}</div><div class='l'>{label}</div></div>"


def citation_card_html(r, show_highlights):
    info = INTENT_INFO[r["intent_key"]]
    chips = "".join(f"<span class='chip'>{html.escape(m)}</span>" for m in r["markers"])
    if show_highlights:
        sentence = highlight_html(r["words"], r["scores"], info["color"])
    else:
        sentence = html.escape(r["sentence"])
    return (
        f"<div class='card' style='--c:{info['color']}'>"
        f"<div class='card-top'>"
        f"<span class='badge'>{info['name']}</span>"
        f"<span class='meta'>{r['confidence'] * 100:.1f}% confidence</span>"
        f"<span class='meta'>Section: {html.escape(r['section'].replace('_', ' ').title())}</span>"
        f"<span class='idx'>#{r['id']}</span></div>"
        f"<div class='chips'>{chips}</div>"
        f"<div class='sent'>{sentence}</div></div>"
    )


@st.cache_data(show_spinner=False)
def read_pdf_cached(pdf_bytes):
    return read_pdf_bytes(pdf_bytes)


@st.cache_data(show_spinner=False)
def classify_document(raw_text):
    extracted, n_refs = extract_citations_from_paper(raw_text)
    results = []
    for i, item in enumerate(extracted):
        probs, words, scores = predict_with_explanation(item["sentence"], item["section"])
        top = int(np.argmax(probs))
        results.append({
            "id": i + 1,
            "markers": item["markers"],
            "section": item["section"],
            "raw_section": item["raw_section"],
            "intent_key": meta["labels"][top],
            "confidence": float(probs[top]),
            "probs": [float(p) for p in probs],
            "sentence": item["sentence"],
            "words": words,
            "scores": [float(s) for s in scores],
            "matched_refs": item["matched_refs"],
        })
    return results, n_refs


def render_results(raw_text, key):
    with st.spinner("Detecting and classifying citations..."):
        results, n_refs = classify_document(raw_text)

    if not results:
        st.warning("No in-text citations (for example [1], (Author, 2020) or Author et al. (2021)) were detected in this text.")
        return

    counts = {k: sum(1 for r in results if r["intent_key"] == k) for k in meta["labels"]}
    total = len(results)

    cols = st.columns(4)
    cols[0].markdown(stat_card(total, "Citations detected", "#0f172a"), unsafe_allow_html=True)
    for col, k in zip(cols[1:], ["background", "method", "result"]):
        col.markdown(stat_card(counts.get(k, 0), INTENT_INFO[k]["name"], INTENT_INFO[k]["color"]), unsafe_allow_html=True)

    segments = "".join(
        f"<div style='width:{counts.get(k, 0) / total * 100:.2f}%;background:{INTENT_INFO[k]['color']}'></div>"
        for k in ["background", "method", "result"]
    )
    legend = "".join(
        f"<i style='background:{INTENT_INFO[k]['color']}'></i>{INTENT_INFO[k]['name']} {counts.get(k, 0) / total * 100:.0f}%"
        for k in ["background", "method", "result"]
    )
    st.markdown(f"<div class='dist'>{segments}</div><div class='legend'>{legend}</div>", unsafe_allow_html=True)
    if n_refs:
        st.caption(f"Matched against {n_refs} bibliography entries parsed from the References section.")

    st.markdown("<div class='section-title'>Detected citations</div>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns([2.2, 1.4, 1.2])
    intent_choice = f1.radio(
        "Intent",
        ["All"] + [INTENT_INFO[k]["name"] for k in ["background", "method", "result"]],
        horizontal=True,
        key=f"{key}_intent",
    )
    sections = ["All sections"] + sorted({r["section"] for r in results})
    section_choice = f2.selectbox("Section", sections, key=f"{key}_section")
    min_conf = f3.slider("Min. confidence (%)", 0, 100, 0, key=f"{key}_conf")
    show_hl = st.toggle("Show attention highlights (hover a word to see its weight)", value=True, key=f"{key}_hl")

    filtered = [
        r for r in results
        if (intent_choice == "All" or INTENT_INFO[r["intent_key"]]["name"] == intent_choice)
        and (section_choice == "All sections" or r["section"] == section_choice)
        and r["confidence"] * 100 >= min_conf
    ]

    if not filtered:
        st.info("No citations match the current filters.")
    else:
        limit = 30
        show_all = True
        if len(filtered) > limit:
            show_all = st.checkbox(f"Show all {len(filtered)} matching citations (showing first {limit})", key=f"{key}_all")
        visible = filtered if show_all else filtered[:limit]
        st.caption(f"Showing {len(visible)} of {total} citations. Open the details panel on any card for the full probability breakdown.")
        for r in visible:
            st.markdown(citation_card_html(r, show_hl), unsafe_allow_html=True)
            with st.expander(f"Details for citation #{r['id']}"):
                st.markdown(INTENT_INFO[r["intent_key"]]["desc"])
                st.markdown(prob_bars_html(r["probs"]), unsafe_allow_html=True)
                if r["matched_refs"]:
                    refs = "<br>".join(html.escape(x) for x in r["matched_refs"])
                    st.markdown(f"<div class='refbox'><b>Matched reference</b><br>{refs}</div>", unsafe_allow_html=True)

    export_df = pd.DataFrame([
        {
            "citation_id": r["id"],
            "citation_marker": ", ".join(r["markers"]),
            "detected_section": r["section"],
            "predicted_intent": INTENT_INFO[r["intent_key"]]["name"],
            "confidence": round(r["confidence"], 4),
            "sentence": r["sentence"],
            "matched_references": " ; ".join(r["matched_refs"]),
        }
        for r in results
    ])
    st.download_button(
        "Download all results (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="citation_intents.csv",
        mime="text/csv",
        key=f"{key}_csv",
    )


def needed_card_html(item, intent_key, intent_conf):
    info = INTENT_INFO[intent_key]
    return (
        f"<div class='card' style='--c:{NEEDED_COLOR}'>"
        f"<div class='card-top'>"
        f"<span class='badge'>Needs citation · {item['prob'] * 100:.0f}%</span>"
        f"<span class='badge' style='background:{info['color']}'>Suggested type: {info['name']}</span>"
        f"<span class='meta'>Section: {html.escape(item['section'].replace('_', ' ').title())}</span>"
        f"<span class='idx'>#{item['id']}</span></div>"
        f"<div class='sent'>{html.escape(item['sentence'])}</div></div>"
    )


def render_paper_results(result):
    if not result["papers"]:
        st.warning(f"No papers could be retrieved ({result['error']}). Try refining the search query or trying again shortly.")
        return
    st.caption(f"Top matches from {result['source']}. Check that each paper really supports the claim before citing it.")
    for p in result["papers"]:
        authors = ", ".join(n for n in p["authors"][:3] if n) + (" et al." if len(p["authors"]) > 3 else "")
        meta_line = " · ".join(str(x) for x in [authors, p["year"], p["venue"]] if x)
        cites = f" · {p['citations']:,} citations" if isinstance(p["citations"], int) else ""
        title = html.escape(p["title"])
        if p["url"].startswith("http"):
            title = f"<a href='{html.escape(p['url'], quote=True)}' target='_blank' rel='noopener'>{title}</a>"
        st.markdown(
            f"<div class='refbox' style='border-style:solid;margin-top:8px'><b>{title}</b><br>"
            f"<span style='color:#64748b'>{html.escape(meta_line)}{cites}</span></div>",
            unsafe_allow_html=True,
        )
        st.code(format_reference(p), language=None)


def render_needed_results(raw_text, key):
    with st.spinner("Scanning for sentences that need a citation..."):
        items = find_citation_gaps(raw_text)
    if not items:
        st.warning("No uncited body sentences were found. Check that the text includes normal paragraphs.")
        return

    default_t = min(0.95, max(0.05, round(float(NEEDED_META["threshold"]), 2)))
    f1, f2, f3 = st.columns([1.6, 1.4, 1.6])
    threshold = f1.slider("Sensitivity threshold (lower flags more sentences)", 0.05, 0.95, default_t, 0.01, key=f"{key}_thr")
    sections = ["All sections"] + sorted({it["section"] for it in items})
    section_choice = f2.selectbox("Section", sections, key=f"{key}_sec")
    order = f3.radio("Order", ["Most likely first", "Document order"], horizontal=True, key=f"{key}_order")

    flagged = [it for it in items if it["prob"] >= threshold and (section_choice == "All sections" or it["section"] == section_choice)]
    flagged.sort(key=(lambda it: -it["prob"]) if order == "Most likely first" else (lambda it: it["id"]))

    avg = sum(it["prob"] for it in flagged) / len(flagged) if flagged else 0.0
    cols = st.columns(4)
    cols[0].markdown(stat_card(len(items), "Uncited sentences checked", "#0f172a"), unsafe_allow_html=True)
    cols[1].markdown(stat_card(len(flagged), "Need a citation", NEEDED_COLOR), unsafe_allow_html=True)
    cols[2].markdown(stat_card(f"{len(flagged) / len(items) * 100:.0f}%", "Share flagged", "#2563eb"), unsafe_allow_html=True)
    cols[3].markdown(stat_card(f"{avg * 100:.0f}%", "Avg. likelihood", "#d97706"), unsafe_allow_html=True)

    if not flagged:
        st.info("No sentences are flagged at this threshold. Try lowering the sensitivity.")
        return

    limit = 20
    show_all = True
    if len(flagged) > limit:
        show_all = st.checkbox(f"Show all {len(flagged)} flagged sentences (showing first {limit})", key=f"{key}_all")
    visible = flagged if show_all else flagged[:limit]

    st.markdown("<div class='section-title'>Where to add a citation</div>", unsafe_allow_html=True)
    st.caption("Open Find papers on any card to search for real papers that could support the sentence.")
    for it in visible:
        intent_key, intent_conf = suggest_citation_type(it["sentence"], it["section"])
        st.markdown(needed_card_html(it, intent_key, intent_conf), unsafe_allow_html=True)
        uid = hashlib.md5(it["sentence"].encode("utf-8")).hexdigest()[:10]
        with st.expander(f"Find papers for sentence #{it['id']}"):
            st.markdown(f"**Suggested citation type:** {INTENT_INFO[intent_key]['name']} ({intent_conf * 100:.0f}% confidence). {INTENT_INFO[intent_key]['desc']}")
            query = st.text_input("Search query (edit to refine)", value=build_search_query(it["sentence"]), key=f"q_{uid}")
            if st.button("Search papers", key=f"b_{uid}"):
                with st.spinner("Searching..."):
                    st.session_state[f"r_{uid}"] = search_papers(query.strip())
            if f"r_{uid}" in st.session_state:
                render_paper_results(st.session_state[f"r_{uid}"])

    export_rows = []
    for it in flagged:
        intent_key, intent_conf = suggest_citation_type(it["sentence"], it["section"])
        export_rows.append({
            "sentence_id": it["id"],
            "section": it["section"],
            "needs_citation_probability": round(it["prob"], 4),
            "suggested_citation_type": INTENT_INFO[intent_key]["name"],
            "suggested_search_query": build_search_query(it["sentence"]),
            "sentence": it["sentence"],
        })
    st.download_button(
        "Download flagged sentences (CSV)",
        data=pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8"),
        file_name="citation_needed.csv",
        mime="text/csv",
        key=f"{key}_csv",
    )


st.markdown(
    "<div class='hero'><h1>Academic Citation Classifier</h1>"
    "<p>Upload a research paper or paste its text. Every in-text citation is detected automatically and "
    "classified as Background, Method, or Result Comparison, with attention highlights showing which words drove the decision. You can also find the sentences that are missing a citation and get real papers to cite.</p>"
    "</div>",
    unsafe_allow_html=True,
)

tab_pdf, tab_text, tab_single, tab_needed = st.tabs(["Upload PDF", "Paste paper text", "Single citation", "Citation needed"])

with tab_pdf:
    uploaded = st.file_uploader("Drop a research paper (.pdf) here", type=["pdf"])
    if uploaded is not None:
        with st.spinner("Reading PDF..."):
            pdf_text = read_pdf_cached(uploaded.getvalue())
        if len(pdf_text.strip()) < 50:
            st.error("No selectable text found in this PDF. It may be a scanned image.")
        else:
            st.success(f"Loaded {uploaded.name} ({len(pdf_text):,} characters).")
            render_results(pdf_text, "pdf")
    else:
        st.info("Upload a PDF to begin. Text-based PDFs work best.")

with tab_text:
    if "paper_text" not in st.session_state:
        st.session_state["paper_text"] = ""
    b1, b2, _ = st.columns([1.3, 1.3, 4])
    if b1.button("Load sample paper"):
        st.session_state["paper_text"] = SAMPLE_PAPER
    if b2.button("Clear"):
        st.session_state["paper_text"] = ""
        st.session_state.pop("scan_text", None)
    pasted = st.text_area("Paste the full paper text, including section headings and references:", key="paper_text", height=240)
    if st.button("Scan paper", type="primary") and pasted.strip():
        st.session_state["scan_text"] = pasted
    if st.session_state.get("scan_text"):
        render_results(st.session_state["scan_text"], "text")

with tab_single:
    left, right = st.columns([3, 1])
    single_sent = left.text_area(
        "Citation sentence",
        value="Following the experimental protocol introduced by Kingma and Ba (2015), we optimize all network parameters using Adam.",
        height=120,
    )
    single_sec = right.selectbox("Paper section", meta["sections"], index=meta["sections"].index("method"))
    if st.button("Classify citation", type="primary") and single_sent.strip():
        probs, words, scores = predict_with_explanation(single_sent, single_sec)
        st.session_state["single_result"] = (probs.tolist(), words, scores)
    if "single_result" in st.session_state:
        probs, words, scores = st.session_state["single_result"]
        top = int(np.argmax(probs))
        info = INTENT_INFO[meta["labels"][top]]
        st.markdown(
            f"<div class='result-box' style='--c:{info['color']}'><h3>{info['name']} · {probs[top] * 100:.1f}%</h3>"
            f"<p>{info['desc']}</p></div>",
            unsafe_allow_html=True,
        )
        st.markdown(prob_bars_html(probs), unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Attention highlights</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='card' style='--c:{info['color']}'><div class='sent'>{highlight_html(words, scores, info['color'])}</div></div>",
            unsafe_allow_html=True,
        )

with tab_needed:
    if not NEEDED_READY:
        st.info(
            "The citation-needed model is not installed yet. Run Citation_Needed_Training.ipynb in Google Colab, "
            "then copy citation_needed.pt and citation_needed_meta.json into the citation_artifacts folder and restart the app."
        )
    else:
        source = st.radio("Paper source", ["Upload PDF", "Paste text"], horizontal=True, key="needed_source")
        if source == "Upload PDF":
            needed_pdf = st.file_uploader("Drop a draft paper (.pdf) here", type=["pdf"], key="needed_pdf")
            if needed_pdf is not None:
                with st.spinner("Reading PDF..."):
                    needed_text = read_pdf_cached(needed_pdf.getvalue())
                if len(needed_text.strip()) < 50:
                    st.error("No selectable text found in this PDF. It may be a scanned image.")
                else:
                    render_needed_results(needed_text, "needed_pdf_res")
            else:
                st.info("Upload your draft to find sentences that are missing citations.")
        else:
            if "needed_input" not in st.session_state:
                st.session_state["needed_input"] = ""
            n1, n2, _ = st.columns([1.3, 1.3, 4])
            if n1.button("Load sample draft", key="needed_sample"):
                st.session_state["needed_input"] = SAMPLE_DRAFT
            if n2.button("Clear", key="needed_clear"):
                st.session_state["needed_input"] = ""
                st.session_state.pop("needed_scan", None)
            needed_pasted = st.text_area("Paste your draft, including section headings:", key="needed_input", height=240)
            if st.button("Find missing citations", type="primary", key="needed_go") and needed_pasted.strip():
                st.session_state["needed_scan"] = needed_pasted
            if st.session_state.get("needed_scan"):
                render_needed_results(st.session_state["needed_scan"], "needed_txt_res")

with st.expander("Model benchmarks and evaluation charts"):
    m1, m2, m3 = st.columns(3)
    m1.metric("BiLSTM baseline Macro-F1", f"{meta['bilstm_baseline']['macro_f1']:.4f}")
    m2.metric(
        "Hybrid SciBERT + BiLSTM Macro-F1",
        f"{meta['hybrid_proposed']['macro_f1']:.4f}",
        delta=f"+{meta['hybrid_proposed']['macro_f1'] - meta['bilstm_baseline']['macro_f1']:.4f}",
    )
    m3.metric("Hybrid accuracy", f"{meta['hybrid_proposed']['accuracy']:.4f}")
    c1, c2 = st.columns(2)
    c1.image(os.path.join(ARTIFACTS_DIR, "model_comparison.png"), caption="Baseline vs. proposed model on the SciCite test set")
    c2.image(os.path.join(ARTIFACTS_DIR, "confusion_matrix.png"), caption="Confusion matrix on the SciCite test set")
    if NEEDED_META:
        st.markdown("**Citation-needed detector (ACL-cite test set)**")
        nm = NEEDED_META["metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Precision", f"{nm['precision']:.3f}")
        k2.metric("Recall", f"{nm['recall']:.3f}")
        k3.metric("F1", f"{nm['f1']:.3f}")
        k4.metric("ROC-AUC", f"{nm['roc_auc']:.3f}")
        needed_pr_curve = os.path.join(ARTIFACTS_DIR, "needed_pr_curve.png")
        if os.path.exists(needed_pr_curve):
            st.image(needed_pr_curve, caption="Precision-recall curve for citation-needed detection")
