import json, os

# Writes the notebook next to this script (or to the path given as the first argument).
import sys
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                          "Assignment_1A_CPT_QLoRA_AWS_Troubleshooting_v4.ipynb")
cells = []

def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})

def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})

# =====================================================================
md(r'''
# Assignment 1A — Building & Fine-Tuning a Domain-Specific LLM
## Continual Pre-Training (CPT) → QLoRA Instruction Fine-Tuning
### Enterprise Variant 2 — Troubleshooting Assistant for Customer Support (Cloud Infrastructure: **AWS**)

**Group 99**

M.Tech AIML, BITS Pilani WILP: LLM for GenAI, Assignment 1A (group project)

**Business problem (Variant 2).** A cloud provider receives thousands of Tier-1 tickets for known, documented AWS issues
(EC2 unreachable, ALB 5xx, Lambda timeouts, IAM access denied, ...). We build an assistant that reads a symptom description
and gives a short answer (likely cause and fix) grounded in official AWS documentation, to deflect routine tickets.

**Pipeline**

```
14 AWS PDF guides ──► page-by-page extraction (layout-aware: header/footer removed by position, NFKC)
        │
        ├─► topic documents from the PDF bookmarks ──► cleaning (length / structural / repetition / exact + near dedup / language)
        │                                                   │
        │                                     domain_corpus/*.txt (deliverable)
        │                                                   ▼
        │        Qwen2.5 tokenizer + BOS/EOS + packing (2048) + 5 % general-text replay ──► CPT of Qwen2.5-1.5B (full weights)
        │                                                                                   │
        │                                                     PPL (held-out docs, unseen guide, WikiText-2) + forgetting check
        ▼
"Troubleshoot…" sections (from bookmarks) ──► teacher LLM ──► validated instruction_dataset.jsonl ──► QLoRA (NF4) SFT ──► evaluation
```

**Environment:** BITS Prayogshala Kubeflow lab, GPU pod, kernel **Python (LLM venv)** created by `setup_env.sh`, `labkit.py`
bootstrap from Webinar 1. Course-pinned versions (transformers 4.46.3, peft 0.13.2, trl 0.12.1, bitsandbytes 0.44.1, datasets 3.1.0).
Additive installs only: `pymupdf` (PDF extraction) and `langdetect` (language filter, also used in class Notebook 2).

**Reuse of class material:** cleaning filters (Notebook 2), tokenisation with BOS/EOS + packing (Notebook 3), continued-pretraining
initialisation (Notebook 4, strategy 2b), `CustomDataset` + `LossLoggingCallback` + `Trainer` (Notebook 5), replay of general data
and LR warm-up/decay against catastrophic forgetting (CS-2 slides 19–20), QLoRA = NF4 + double quantisation + paged optimiser
(CS-3 slides 21–22), IFT data as JSONL with synthetic generation (CS-3 slide 8).
''')

md(r'''
### Model choice and justification

| Item | Choice | Why |
|---|---|---|
| CPT + SFT model | `Qwen/Qwen2.5-1.5B` (**base**, not instruct) | Open weights (no gating); LLaMA-style decoder (RoPE, RMSNorm, SwiGLU — CS-4) with grouped-query attention. The assignment requires CPT to start from a *pretrained* base model and to choose the model by GPU: 1.5B is the largest Qwen2.5 base whose **full-parameter** CPT (fp32 master weights + Adam ≈ 25 GB, plus activations) fits one 48–96 GB lab GPU, and whose checkpoints (≈ 3 GB each) fit the 15 GB lab volume with the disk plan below. |
| Tokenizer | Qwen2.5 tokenizer (byte-level BPE, 151,643 regular tokens) — used in **every** step | Assignment rule: never train a custom tokenizer, never mix tokenizers. |
| Teacher LLM (B1 only) | `Qwen/Qwen2.5-3B-Instruct` | "External LLM" for synthetic instruction generation, run inside the lab (no API keys; data never leaves the lab). It only generates data and is deleted afterwards. |
| Adapter (B2) | **Adapter B — Balanced** (r = 16, α = 32, q_proj + v_proj) | Quality/cost trade-off for a few-hundred-example dataset (see B2). |

**Disk plan (15 GB volume).** venv (a few GB) + base model (≈ 2.9 GiB) + CPT checkpoint (≈ 2.9 GiB, bf16). The base model is
removed from the cache after Step 5 (it is no longer needed) **before** the teacher (≈ 5.8 GiB) is downloaded in B1, and the teacher
is removed right after generation. No optimizer checkpoints are written (`save_strategy="no"`). `labkit.disk_report()` is printed at
each of these points.

**GPU / pod.** Use the **RTX 6000** toleration group if available (the course environment was tested on it in Webinar 1; L40S also
works). If the pod memory setting allows, give it ≥ 16 GiB RAM.
''')

md(r'''
## Step 0 — Environment bootstrap (class `labkit` standard first cell)
`labkit.setup()` must run **before** importing transformers / datasets / trl because it sets `HF_HOME` to the persistent volume.
''')

code(r'''
import importlib.util, sys

if importlib.util.find_spec("google.colab") is not None:
    from google.colab import drive
    drive.mount("/content/drive")
    sys.path.append("/content/drive/MyDrive/Colab Notebooks")

import labkit
L = labkit.setup()   # sets HF_HOME, device, dtype — MUST come before any HF import

# Additive installs only (never upgrades the pinned course stack)
labkit.ensure({"pymupdf": "pymupdf", "langdetect": "langdetect"})
''')

code(r'''
import os, re, gc, json, math, time, random, hashlib, zlib, unicodedata
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

import transformers, datasets, peft, trl, bitsandbytes
from transformers import AutoTokenizer, AutoConfig, set_seed

SEED = 42
set_seed(SEED); random.seed(SEED); np.random.seed(SEED)
pd.set_option("display.max_colwidth", None)

# ── SMOKE TEST SWITCH ─────────────────────────────────────────────────
# True  = run the identical pipeline at toy scale (0.5B model, 4 small guides, a few optimizer steps, 512-token
#         sequences) to exercise every GPU code path on a small GPU (8–16 GB) before using lab time.
# False = the real assignment run (lab GPU). Smoke-test outputs go to a separate folder and must not be submitted.
SMOKE_TEST = False

# ── Models ────────────────────────────────────────────────────────────
# Qwen2.5-1.5B *base*: the assignment says "choose the model based on the GPU available" and the professor said to use
# the largest model the lab resources allow (Session 3). Full-parameter CPT of 1.5B needs ≈ 25 GB for fp32 weights +
# grads + Adam states plus activations → fits one 48–96 GB lab GPU (L40S / RTX 6000); 3B would not fit full-parameter.
# Config facts verified from the HF checkpoint (28 layers, 12 q-heads / 2 KV-heads, hidden 1536, tied embeddings).
MODEL_NAME    = "Qwen/Qwen2.5-0.5B" if SMOKE_TEST else "Qwen/Qwen2.5-1.5B"
# Teacher for synthetic pairs (CS-3 slide 8: "stronger teacher LLM generates"). 3B-Instruct is the largest teacher whose
# download (≈ 5.8 GiB) still fits the 15 GB lab volume next to the venv and the CPT checkpoint (see disk plan above).
TEACHER_MODEL = "Qwen/Qwen2.5-0.5B-Instruct" if SMOKE_TEST else "Qwen/Qwen2.5-3B-Instruct"

# T4-class GPUs have no bf16 → fall back to fp16 autocast there (CS-3 slide 22 mentions FP16 on T4).
BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if BF16 else torch.float16

# ── Paths (relative to the 15 GB data volume, as per the lab guide; never use "~" — pod home is wiped) ───
PROJECT_DIR = os.path.abspath("./a1a_smoke_test" if SMOKE_TEST else "./a1a_aws_troubleshooting")
PDF_DIR     = os.path.join(PROJECT_DIR, "pdfs")
RAW_TXT_DIR = os.path.join(PROJECT_DIR, "raw_txt")
CORPUS_DIR  = os.path.join(PROJECT_DIR, "domain_corpus")          # deliverable 4
DATA_DIR    = os.path.join(PROJECT_DIR, "data")
CACHE_DIR   = os.path.join(DATA_DIR, "extract_cache")
MODEL_DIR   = os.path.join(PROJECT_DIR, "models")
FIG_DIR     = os.path.join(PROJECT_DIR, "figures")
for d in [PDF_DIR, RAW_TXT_DIR, CORPUS_DIR, DATA_DIR, CACHE_DIR, MODEL_DIR, FIG_DIR]:
    os.makedirs(d, exist_ok=True)

CPT_DIR    = os.path.join(MODEL_DIR, MODEL_NAME.split("/")[-1].lower() + "-aws-cpt")
INSTR_PATH = os.path.join(PROJECT_DIR, "instruction_dataset.jsonl")    # deliverable 3

# 2048: measured median document ≈ 850 words ≈ 1.2k tokens, so most documents fit one chunk (justified in Step 2).
MAX_SEQ_LEN = 512 if SMOKE_TEST else 2048
# Direct Connect is held out completely: an unseen-service test that separates real domain learning from memorisation.
EVAL_ONLY_GUIDES = ["direct_connect_user_guide"]
SMOKE_GUIDES = ["alb_user_guide", "site_to_site_vpn_guide", "efs_user_guide", "direct_connect_user_guide"]   # 4 smallest PDFs

assert L.IS_GPU, "Start a GPU pod (RTX 6000 / L40S) — CPT and QLoRA need CUDA."
print(f"SMOKE_TEST = {SMOKE_TEST} | model {MODEL_NAME} | teacher {TEACHER_MODEL} | seq len {MAX_SEQ_LEN} | mixed precision {AMP_DTYPE}")
print(f"torch {torch.__version__} | transformers {transformers.__version__} | datasets {datasets.__version__} | "
      f"peft {peft.__version__} | trl {trl.__version__} | bitsandbytes {bitsandbytes.__version__}")
print(f"GPU: {L.GPU_NAME} ({L.GPU_MEM_GB} GiB)  bf16 supported: {torch.cuda.is_bf16_supported()}")
print(f"Project dir: {PROJECT_DIR}")
''')

code(r'''
def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()

def show_df(df):
    display(df.style.set_properties(**{"white-space": "pre-wrap", "text-align": "left", "vertical-align": "top"}))

def savefig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"figure saved → {path}")

RESULTS = {}   # headline numbers collected for the final summary table
''')

# =====================================================================
md(r'''
---
# PART A — Continual Pre-Training (CPT) for Domain Adaptation [10 Marks]

## Step 1 — Data Collection, Extraction & Cleaning [2 Marks]

### 1.1 Data collection
Source: **docs.aws.amazon.com** — official AWS user/developer guides downloaded as PDF (Variant 2 lists *AWS Troubleshooting
Guides*). Every guide has dedicated *Troubleshoot…* chapters plus the conceptual material needed to understand them. We cover the
services behind most Tier-1 tickets: compute, block/file storage, networking, DNS, VPN, identity, serverless, containers, databases,
operations tooling and support.

The **AWS Direct Connect** guide is downloaded and cleaned like the others but is **never used for training** — it is a test set for
an AWS service the model has not seen during CPT (Step 5).
''')

code(r'''
import requests

AWS_PDFS = {
    "ec2_user_guide":              "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-ug.pdf",
    "ebs_user_guide":              "https://docs.aws.amazon.com/ebs/latest/userguide/ebs-ug.pdf",
    "vpc_user_guide":              "https://docs.aws.amazon.com/vpc/latest/userguide/vpc-ug.pdf",
    "alb_user_guide":              "https://docs.aws.amazon.com/elasticloadbalancing/latest/application/elb-ag.pdf",
    "site_to_site_vpn_guide":      "https://docs.aws.amazon.com/vpn/latest/s2svpn/s2s-vpn-user-guide.pdf",
    "route53_developer_guide":     "https://docs.aws.amazon.com/Route53/latest/DeveloperGuide/route53-dg.pdf",
    "iam_user_guide":              "https://docs.aws.amazon.com/IAM/latest/UserGuide/iam-ug.pdf",
    "lambda_developer_guide":      "https://docs.aws.amazon.com/lambda/latest/dg/lambda-dg.pdf",
    "ecs_developer_guide":         "https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ecs-dg.pdf",
    "efs_user_guide":              "https://docs.aws.amazon.com/efs/latest/ug/efs-ug.pdf",
    "systems_manager_user_guide":  "https://docs.aws.amazon.com/systems-manager/latest/userguide/systems-manager-ug.pdf",
    "rds_user_guide":              "https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/rds-ug.pdf",
    "aws_support_user_guide":      "https://docs.aws.amazon.com/awssupport/latest/user/support-ug.pdf",
    "direct_connect_user_guide":   "https://docs.aws.amazon.com/directconnect/latest/UserGuide/dc-ug.pdf",
}
# All 14 URLs were verified (HTTP 200) on 30 Nov 2026; the Auto Scaling and CloudFormation PDF URLs returned 404 and were dropped.
if SMOKE_TEST:
    AWS_PDFS = {k: v for k, v in AWS_PDFS.items() if k in SMOKE_GUIDES}

def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return "cached"
    tmp = path + ".part"
    with requests.get(url, stream=True, timeout=300, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(tmp, path)
    return "downloaded"

rows = []
for name, url in AWS_PDFS.items():
    path = os.path.join(PDF_DIR, f"{name}.pdf")
    status = download(url, path)
    rows.append({"guide": name, "role": "eval only (unseen)" if name in EVAL_ONLY_GUIDES else "train + held-out",
                 "status": status, "size_MB": round(os.path.getsize(path) / 2**20, 1), "url": url})
dl_df = pd.DataFrame(rows)
display(dl_df)
print(f"Total PDFs: {len(dl_df)}  |  total size: {dl_df.size_MB.sum():.0f} MB")
''')

md(r'''
### 1.2 Page-by-page, layout-aware text extraction
We use **PyMuPDF** and extract every page as positioned text blocks. A measurement of these PDFs (all 612 × 792 pt pages) showed that
the running header always ends at y ≈ 37 pt and the footer (section title + page number) always starts at y ≈ 723–732 pt, while body
text lies between ≈ 44 and ≈ 730 pt. So:

* **Header/footer removal by position:** blocks ending above 5.5 % of the page height or starting below 92 % are dropped. This is
  exact, unlike frequency heuristics, and never deletes body lines (for example a table cell containing only `22` or `443`).
* **NFKC normalisation:** the PDFs encode *fi / ffi / fl* as single ligature glyphs (on ≈ 80 % of pages, e.g. `conﬁguration`,
  `traﬃc`); NFKC turns them back into normal letters so the tokenizer sees normal words.
* **Line-break hyphens are kept** (`us-east-` + `2` → `us-east-2`): in these guides a hyphen at a line end is almost always a real
  hyphen inside an identifier, CLI option or ARN (≈ 1,800 vs ≈ 120 cases in a sample of six guides), so deleting it would corrupt them.
* **List markers re-attached:** `3.` alone on a line followed by the step text becomes `3. step text`.

Raw page-by-page text is saved as one `.txt` per PDF (pages separated by a form feed) in `raw_txt/`; parsed pages and the PDF
bookmark tree are cached so re-runs are fast.
''')

code(r'''
import pymupdf

# Bands measured on all 14 PDFs (612×792 pt): header block always ends at y=37 pt (4.7 %), body starts at 44–48 pt,
# footer starts at 721–732 pt (91–92.4 %), body ends ≤ 730 pt. v1 used "line repeated on ≥30 % of pages" + "delete
# number-only lines": that left the section-title footer on most pages and deleted 513 table values such as TCP 22/80/443.
HEADER_BAND, FOOTER_BAND = 0.055, 0.92
# PDF list markers ("3." / "•") sit on their own line; 3,293 such lines were found in 5 guides → re-attach to the step text.
LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*((?:\d{1,3}|[a-z]|[ivx]{1,4})\.|\u2022)[ \t]*\n(?=\S)")
# Ligature glyphs were found on 80 % of pages ("ﬁle" ×2,800, "traﬃc" ×1,552 in 5 guides); NFKC maps them to plain letters.
LIGATURES = "\ufb00\ufb01\ufb02\ufb03\ufb04"

def clean_block(s):
    s = unicodedata.normalize("NFKC", s).replace("\u00ad", "")
    # Keep line-end hyphens: in 6 guides 1,794 joins had evidence for keeping the hyphen vs 116 for dropping it;
    # v1 dropped them and produced "useast-2", "--subnetid", broken ARNs (593 corrupted merges in 5 guides).
    s = re.sub(r"(\w)-\n(?=\w)", r"\1-", s)
    s = LIST_MARKER_RE.sub(r"\1 ", s)
    return re.sub(r"[ \t]+\n", "\n", s).strip("\n").rstrip()

def extract_pdf(path):
    pages, raw_pages, margin_blocks, ligatures = [], [], 0, 0
    with pymupdf.open(path) as doc:
        toc = doc.get_toc()
        for page in doc:                                   # page-by-page
            H = page.rect.height
            blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
            raw = "".join(b[4] for b in blocks)
            ligatures += sum(raw.count(c) for c in LIGATURES)
            body = []
            for b in blocks:
                if b[3] < HEADER_BAND * H or b[1] > FOOTER_BAND * H:
                    margin_blocks += 1
                    continue
                t = clean_block(b[4])
                if t:
                    body.append(t)
            raw_pages.append(raw)
            pages.append("\n\n".join(body))
    return {"pages": pages, "toc": toc, "margin_blocks": margin_blocks, "ligatures": ligatures}, raw_pages

EXTRACT, extract_rows, t0 = {}, [], time.time()
for name in AWS_PDFS:
    cache = os.path.join(CACHE_DIR, f"{name}.json")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            EXTRACT[name] = json.load(f)
    else:
        EXTRACT[name], raw_pages = extract_pdf(os.path.join(PDF_DIR, f"{name}.pdf"))
        with open(os.path.join(RAW_TXT_DIR, f"{name}.txt"), "w", encoding="utf-8") as f:
            f.write("\n\f\n".join(raw_pages))
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(EXTRACT[name], f)
    e = EXTRACT[name]
    extract_rows.append({"guide": name, "pages": len(e["pages"]), "body_words": sum(len(p.split()) for p in e["pages"]),
                         "header/footer blocks removed": e["margin_blocks"], "ligature glyphs fixed": e["ligatures"],
                         "bookmarks": len(e["toc"]),
                         "'troubleshoot' bookmarks": sum(1 for _, t, _ in e["toc"] if re.search("troubleshoot", t, re.I))})
extract_df = pd.DataFrame(extract_rows)
display(extract_df)
print(f"Extracted {extract_df.pages.sum():,} pages / {extract_df.body_words.sum():,} body words from {len(extract_df)} PDFs "
      f"in {time.time() - t0:.0f}s → raw .txt per PDF in {RAW_TXT_DIR}")
''')

code(r'''
# Before / after on one page: running header, footer and ligatures are gone, identifiers intact
g = "alb_user_guide"
with open(os.path.join(RAW_TXT_DIR, f"{g}.txt"), encoding="utf-8") as f:
    raw_pages = f.read().split("\n\f\n")
pno = next((i for i, t in enumerate(raw_pages) if "\ufb01" in t and "us-east-" in t), min(60, len(raw_pages) - 1))
print(f"--- RAW {g} p.{pno + 1} (first / last 350 chars) ---")
print(raw_pages[pno][:350], "\n   ...\n", raw_pages[pno][-350:])
print(f"\n--- EXTRACTED BODY {g} p.{pno + 1} (first / last 350 chars) ---")
print(EXTRACT[g]["pages"][pno][:350], "\n   ...\n", EXTRACT[g]["pages"][pno][-350:])
''')

md(r'''
### 1.3 From pages to documents (PDF bookmarks)
Pages are a printing artefact: a topic often runs over several pages and a page often starts mid-sentence. We therefore use
the **PDF bookmark tree** to rebuild real documents: a new document starts at every page whose first line is a bookmarked heading,
and runs until the next such page. Each document keeps its breadcrumb (e.g. *Troubleshoot issues with Amazon EC2 instances >
Troubleshoot an unreachable instance*). The same bookmarks mark every page belonging to a *Troubleshoot…* section, which Part B1
uses to choose source passages. Extraction is still page-by-page; documents are assembled from the extracted pages.
''')

code(r'''
TROUBLE_RE = re.compile(r"troubleshoot", re.I)

def flat(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()

def outline_marks(toc, pages):
    """Document start pages (bookmark title at the top of its page) and the set of pages inside 'Troubleshoot…' sections."""
    n, heads = len(pages), [flat(p[:400]) for p in pages]
    entries, stack = [], []
    for lvl, title, pno in toc:
        title = unicodedata.normalize("NFKC", title).strip()
        stack = stack[:lvl - 1] + [title]
        if title and 1 <= pno <= n:
            entries.append((lvl, title, pno, heads[pno - 1].startswith(flat(title)), " > ".join(stack)))
    starts = {}
    for lvl, title, pno, at_top, crumb in entries:
        if at_top:
            starts.setdefault(pno, (title, crumb))
    trouble = set()
    for i, (lvl, title, pno, at_top, crumb) in enumerate(entries):
        if TROUBLE_RE.search(title):
            end, end_at_top = next(((p, t) for l, _, p, t, _ in entries[i + 1:] if l <= lvl), (n + 1, True))
            trouble.update(range(pno, max(pno, end - 1 if end_at_top else end) + 1))
    return starts, trouble

def join_pages(texts):
    out = ""
    for t in texts:
        if t:
            out += ("" if not out else "\n" if t[0].islower() else "\n\n") + t
    return out

def build_docs(guide, pages, starts, trouble):
    if 1 not in starts:
        starts = {**starts, 1: ("(front matter)", "(front matter)")}
    s_pages = sorted(starts)
    docs = []
    for s, e in zip(s_pages, s_pages[1:] + [len(pages) + 1]):
        text = join_pages(pages[s - 1:e - 1])
        docs.append({"guide": guide, "start_page": s, "end_page": e - 1, "title": starts[s][0], "crumb": starts[s][1],
                     "text": text, "words": len(text.split()), "trouble_pages": sum(1 for q in range(s, e) if q in trouble),
                     "eval_only": guide in EVAL_ONLY_GUIDES})
    return docs

TROUBLE_PAGES, all_docs = {}, []
for name, e in EXTRACT.items():
    starts, TROUBLE_PAGES[name] = outline_marks(e["toc"], e["pages"])
    all_docs += build_docs(name, e["pages"], starts, TROUBLE_PAGES[name])

w = np.array([d["words"] for d in all_docs])
mid_sentence = sum(1 for d in all_docs if d["text"][:1].islower())
print(f"{sum(len(e['pages']) for e in EXTRACT.values()):,} pages → {len(all_docs):,} documents | words/doc median {np.median(w):.0f}, "
      f"mean {w.mean():.0f}, max {w.max():,} | documents starting mid-sentence: {mid_sentence} ({100 * mid_sentence / len(all_docs):.1f}%)")
print(f"Pages inside 'Troubleshoot…' sections: {sum(len(v) for v in TROUBLE_PAGES.values()):,}")
show_df(pd.DataFrame([{k: d[k] for k in ["guide", "start_page", "end_page", "words", "crumb"]}
                      for d in all_docs if "troubleshoot" in d["crumb"].lower()][:6]))
''')

md(r'''
### 1.4 Cleaning pipeline (document level)

| # | Filter | Rule | Source |
|---|---|---|---|
| 1 | Length filter | keep documents with ≥ 50 words | Assignment / class NB2 |
| 2 | Structural filter (extra) | drop the cover/front matter, *Table of Contents* (≥ 30 % of lines are `title ..... 123` entries) and *Document history* changelogs | added for PDFs |
| 3 | Repetition filter (extra) | drop documents whose paragraphs (≥ 30 chars) are > 30 % duplicates or whose duplicated characters exceed 20 % (typically giant spec tables) | class NB2 thresholds |
| 4a | Deduplication — exact | identical text after lower-casing and collapsing punctuation/whitespace (MD5) | Assignment / class NB2 |
| 4b | Deduplication — near-duplicate | drop a document if ≥ 80 % of its 8-word shingles already occur in earlier kept documents (containment; 1-in-4 shingle sampling with a stable CRC32 hash) | CS-2 slide 11 (n-gram overlap) |
| 5 | Language filter | English only: `langdetect` on prose lines **and** ASCII ratio > 0.9 (class heuristic); pure code/table documents are language-neutral and judged by ASCII ratio | Assignment / class NB2 |

Counts are reported in **documents and words**, because documents differ greatly in size.
''')

code(r'''
from langdetect import detect, DetectorFactory, LangDetectException
DetectorFactory.seed = 0   # langdetect is stochastic — fixed seed for reproducibility

# MIN_WORDS 50 ≈ one paragraph (class NB2 used 50 characters on WikiText lines; our units are whole topics, so words).
# NEAR_DUP 0.8 / 8-word shingles: CS-2 slide 11 ("n-gram / MinHash overlap") and Session 2 ("paragraph-level dedup … try it
# in assignment one"). Prototype on all guides: exact dedup removed 3 docs, near-dup 54 more; sensitivity at
# 0.5/0.6/0.7/0.8/0.9 = 166/114/83/54/20 docs → 0.8 keeps documents that only share boilerplate sentences.
MIN_WORDS, NEAR_DUP_THRESHOLD, SHINGLE = 50, 0.80, 8
TOC_RE = re.compile(r"(\.\s?){4,}\s*\d+\s*$")
STRUCTURAL_TITLE_RE = re.compile(r"^(\(front matter\)|table of contents|document history)", re.I)

def length_filter(d):
    return d["words"] >= MIN_WORDS

def structural_filter(d):
    lines = [l for l in d["text"].splitlines() if l.strip()]
    toc_share = sum(bool(TOC_RE.search(l)) for l in lines) / max(len(lines), 1)
    return toc_share < 0.30 and not STRUCTURAL_TITLE_RE.match(d["title"])

# Class NB2 thresholds (30 % duplicate paragraphs / 20 % duplicate chars). Prototype: removed 111 docs = 6.2 % of words,
# mostly giant instance-type / cipher-suite tables whose cells repeat; with 60- or 100-char paragraphs it removed 94 / 39.
def repetition_stats(t, min_chars=30):
    paras = [p for p in re.split(r"\n{2,}", t) if len(p) >= min_chars]
    seen, dup_n, dup_c = set(), 0, 0
    for p in paras:
        if p in seen:
            dup_n += 1; dup_c += len(p)
        else:
            seen.add(p)
    return dup_n / max(len(paras), 1), dup_c / max(len(t), 1)

def repetition_filter(d):
    para_dup, char_dup = repetition_stats(d["text"])
    return para_dup <= 0.30 and char_dup <= 0.20

def exact_key(t):
    return hashlib.md5(re.sub(r"[\W_]+", " ", t.lower()).strip().encode()).hexdigest()

def shingles(t, k=SHINGLE):
    w = re.findall(r"[a-z0-9]+", t.lower())
    hs = (zlib.crc32(" ".join(w[i:i + k]).encode()) for i in range(len(w) - k + 1))
    return {h for h in hs if h % 4 == 0}

def is_english(d):
    t = d["text"]
    prose = [l for l in t.splitlines() if len(l.split()) >= 4 and sum(c.isalpha() for c in l) / len(l) > 0.6]
    sample, head = " ".join(prose)[:3000], t[:3000]
    ascii_ratio = sum(ord(c) < 128 for c in head) / max(len(head), 1)
    if len(sample) < 100:
        return ascii_ratio > 0.9
    try:
        lang = detect(sample)
    except LangDetectException:
        lang = "unknown"
    return lang == "en" and ascii_ratio > 0.9

def run_dedup_exact(docs):
    seen, kept = set(), []
    for d in docs:
        k = exact_key(d["text"])
        if k not in seen:
            seen.add(k); kept.append(d)
    return kept

def run_dedup_near(docs):
    owner, kept = {}, []                  # shingle hash -> index of the first kept document containing it
    for d in docs:
        sh = shingles(d["text"])
        hits = Counter(owner[h] for h in sh if h in owner)
        best, n_hit = hits.most_common(1)[0] if hits else (None, 0)
        if sh and n_hit / len(sh) >= NEAR_DUP_THRESHOLD:
            b = kept[best]
            d["dup_of"] = f"{b['guide']} p{b['start_page']} '{b['title'][:50]}' ({n_hit / len(sh):.2f})"
            continue
        for h in sh:
            owner.setdefault(h, len(kept))
        kept.append(d)
    return kept

steps = [("1. Length filter (>= 50 words)", lambda ds: [d for d in ds if length_filter(d)]),
         ("2. Structural filter (front matter / TOC / doc history)", lambda ds: [d for d in ds if structural_filter(d)]),
         ("3. Repetition filter", lambda ds: [d for d in ds if repetition_filter(d)]),
         ("4a. Deduplication - exact", run_dedup_exact),
         ("4b. Deduplication - near-duplicate (8-gram containment >= 0.8)", run_dedup_near),
         ("5. Language filter (English)", lambda ds: [d for d in ds if is_english(d)])]

docs = all_docs
clean_rows = [{"step": "0. Documents assembled", "docs_after": len(docs), "words_after": sum(d["words"] for d in docs),
               "docs_removed": 0, "words_removed": 0}]
removed_examples = {}
for step_name, fn in steps:
    t1 = time.time()
    kept = fn(docs)
    kept_ids = {id(d) for d in kept}
    gone = [d for d in docs if id(d) not in kept_ids]
    removed_examples[step_name] = sorted(gone, key=lambda d: -d["words"])[:3]
    clean_rows.append({"step": step_name, "docs_after": len(kept), "words_after": sum(d["words"] for d in kept),
                       "docs_removed": len(gone), "words_removed": sum(d["words"] for d in gone)})
    print(f"{step_name:<66} {len(docs):>6,} → {len(kept):>6,} docs  ({time.time() - t1:.0f}s)")
    docs = kept

clean_docs = docs
clean_report = pd.DataFrame(clean_rows)
clean_report["docs_removed_%"] = (100 * clean_report.docs_removed / clean_report.docs_after.shift(1)).round(2)
clean_report["words_removed_%"] = (100 * clean_report.words_removed / clean_report.words_after.shift(1)).round(2)
display(clean_report)
''')

code(r'''
filt = clean_report.iloc[1:]
by_docs, by_words = filt.loc[filt.docs_removed.idxmax()], filt.loc[filt.words_removed.idxmax()]
RESULTS["Step1: pages extracted"] = int(extract_df.pages.sum())
RESULTS["Step1: documents before -> after cleaning"] = f"{clean_report.docs_after.iloc[0]:,} -> {clean_report.docs_after.iloc[-1]:,}"
RESULTS["Step1: words before -> after cleaning"] = f"{clean_report.words_after.iloc[0]:,} -> {clean_report.words_after.iloc[-1]:,}"
RESULTS["Step1: greatest impact (documents)"] = f"{by_docs.step} ({by_docs.docs_removed:,} docs)"
RESULTS["Step1: greatest impact (words)"] = f"{by_words.step} ({by_words.words_removed:,} words)"
print("Greatest impact by document count:", RESULTS["Step1: greatest impact (documents)"])
print("Greatest impact by corpus size   :", RESULTS["Step1: greatest impact (words)"])

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, col, label in [(axes[0], "docs_removed", "documents removed"), (axes[1], "words_removed", "words removed")]:
    ax.barh(filt.step.str.slice(0, 40), filt[col], color="#2E75B6")
    ax.invert_yaxis(); ax.set_xlabel(label)
    for i, v in enumerate(filt[col]):
        ax.text(v, i, f" {v:,}", va="center")
fig.suptitle("Impact of each cleaning step"); fig.tight_layout(); savefig(fig, "step1_cleaning_impact.png"); plt.show()

for step_name, ex in removed_examples.items():
    for d in ex[:2]:
        extra = f"  [near-duplicate of {d['dup_of']}]" if "dup_of" in d else ""
        print(f"\n=== removed by {step_name}: {d['guide']} p{d['start_page']}-{d['end_page']} ({d['words']:,} words) '{d['crumb'][-70:]}'{extra}")
        print("   ", d["text"][:220].replace("\n", " ⏎ "))
''')

code(r'''
# Save the cleaned corpus: one .txt per guide (deliverable 4) + a document-level parquet for later steps
clean_df = pd.DataFrame([{k: v for k, v in d.items() if k != "dup_of"} for d in clean_docs])
clean_df = clean_df.sort_values(["guide", "start_page"]).reset_index(drop=True)
for name, g in clean_df.groupby("guide"):
    with open(os.path.join(CORPUS_DIR, f"{name}.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n\n".join(g.text))
clean_df.to_parquet(os.path.join(DATA_DIR, "clean_docs.parquet"), index=False)

per_guide = clean_df.groupby("guide").agg(documents=("text", "count"), words=("words", "sum")).reset_index()
per_guide["raw_body_words"] = per_guide.guide.map(extract_df.set_index("guide").body_words)
per_guide["words_retained_%"] = (100 * per_guide.words / per_guide.raw_body_words).round(1)
display(per_guide)

corpus = "\n".join(clean_df.text)
checks = pd.DataFrame([
    ("ligature glyphs left (ﬁ, ﬃ, ﬂ …)", sum(corpus.count(c) for c in LIGATURES)),
    ("region IDs intact: 'us-east-1/2' occurrences", len(re.findall(r"\bus-east-[12]\b", corpus))),
    ("region IDs broken: 'useast-' occurrences", len(re.findall(r"\buseast-", corpus))),
    ("ports kept after 'TCP' (22 / 80 / 443)", len(re.findall(r"TCP\s+(?:22|80|443)\b", corpus))),
    ("lines that are only a list number like '3.'", len(re.findall(r"(?m)^\d{1,3}\.$", corpus))),
], columns=["quality check on the cleaned corpus", "count"])
display(checks)
print(f"Cleaned corpus: {len(clean_df):,} documents, {per_guide.words.sum():,} words → {CORPUS_DIR}")
''')

md(r'''
### Step 1 — Inferences & justification
* **Extraction quality first.** Positional header/footer removal, NFKC and hyphen-preserving line joins remove noise *without*
  corrupting content. The quality-check table above verifies this on the cleaned corpus: no ligature glyphs left, region IDs such as
  `us-east-1` intact, and port numbers in tables kept. A naive pipeline (strip lines that look like page numbers, delete line-end hyphens)
  would have turned `us-east-2` into `useast-2` and deleted values such as `TCP 22`.
* **Documents, not pages.** Rebuilding topics from the PDF bookmarks gives real documents, so the BOS/EOS markers in Step 2 mark true
  topic boundaries instead of arbitrary page breaks (only a small fraction of documents still start mid-sentence — printed above).
* **Greatest impact — [UPDATE AFTER RUN with the two lines printed above].** In a local trial on the same PDFs the **repetition filter**
  removed the most text (≈ 6 % of words, mostly giant instance-type and cipher tables whose cells repeat), the **structural filter**
  removed the large tables of contents, and the **near-duplicate** step removed several times more documents than exact
  deduplication (the same procedure or code sample is reused across guides with small edits — exact matching cannot see this). The
  language filter removes almost nothing because the source is English documentation; it mainly catches non-prose blocks such as
  embedded certificates.
* **Thresholds.** 50 words ≈ one paragraph; the 30 % / 20 % repetition thresholds are the class Notebook 2 values; the 0.8 near-duplicate
  containment keeps documents that merely share a few standard sentences (e.g. "Open the Amazon EC2 console at …").
* **Limitation.** Bookmark-based segmentation depends on the PDF outline; documents whose heading is not at the top of a page are merged
  into the previous document (harmless for CPT, since packing concatenates documents anyway).
''')

# =====================================================================
md(r'''
## Step 2 — Tokenization & Packed Dataset [2 Marks]
* Tokenizer = the **pretrained Qwen2.5 tokenizer** (no custom tokenizer — vocabulary stays aligned with the pretrained embeddings).
* **Held-out split first, at document level:** 10 % of the cleaned *documents* of the training guides are reserved before
  tokenisation/packing, so no evaluation document can leak into a training sequence. The unseen **Direct Connect** guide forms a
  second evaluation set.
* **BOS/EOS:** Qwen2.5 defines no separate `bos_token` in its tokenizer; its model config sets
  `bos_token_id = eos_token_id = <|endoftext|>` (id 151643), the document separator of Qwen's own pretraining data. Every document
  is therefore wrapped as `<|endoftext|> … <|endoftext|>`, the model-native boundary marker.
* **Replay of general text (5 %):** following CS-2 slide 19 (replay is the most effective standard defence against catastrophic
  forgetting; ~5 % is often enough), WikiText-103 *train* articles amounting to 5 % of the domain training tokens are mixed into the
  CPT training stream. Evaluation in Step 5 uses the separate WikiText-2 *test* split, so there is no overlap.
* **Packing:** documents are shuffled, concatenated into one stream and sliced into fixed **2048-token** chunks (no padding).
''')

code(r'''
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model_cfg = AutoConfig.from_pretrained(MODEL_NAME)

BOS_ID = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else model_cfg.bos_token_id
EOS_ID = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else model_cfg.eos_token_id
print(f"Tokenizer : {type(tokenizer).__name__} | regular vocab {tokenizer.vocab_size:,} | len(tokenizer) incl. special {len(tokenizer):,}")
print(f"tokenizer.bos_token = {tokenizer.bos_token} → using config.bos_token_id = {BOS_ID} ({tokenizer.convert_ids_to_tokens(BOS_ID)})")
print(f"EOS = {EOS_ID} ({tokenizer.convert_ids_to_tokens(EOS_ID)}) | config.max_position_embeddings = {model_cfg.max_position_embeddings:,}")

demo = "Run sudo systemctl status amazon-ssm-agent to verify that SSM Agent is running on the EC2 instance in us-east-2."
print("\nDemo tokens:", tokenizer.tokenize(demo))
''')

code(r'''
from datasets import Dataset

# CS-2 slide 19: replay of general data is the most effective standard mitigation of catastrophic forgetting, "~5 % replay
# often enough" (FinLLaMA used ~25 %); Session 2: mix general tokens so the model does not forget simple facts.
REPLAY_FRACTION = 0.05

clean_df = pd.read_parquet(os.path.join(DATA_DIR, "clean_docs.parquet"))
train_pool = clean_df[~clean_df.eval_only].reset_index(drop=True)
unseen_df  = clean_df[clean_df.eval_only].reset_index(drop=True)
perm = np.random.default_rng(SEED).permutation(len(train_pool))
n_eval = int(round(0.10 * len(train_pool)))
eval_docs_df, train_docs_df = train_pool.iloc[perm[:n_eval]], train_pool.iloc[perm[n_eval:]]

def tokenize_docs(texts):
    ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    return [[BOS_ID] + x + [EOS_ID] for x in ids]

train_ids, eval_ids, unseen_ids = tokenize_docs(train_docs_df.text), tokenize_docs(eval_docs_df.text), tokenize_docs(unseen_df.text)
domain_train_tokens = sum(map(len, train_ids))

def load_replay(target_tokens):
    """Stream WikiText-103 train articles until `target_tokens` (no full download needed)."""
    try:
        stream = datasets.load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        docs, cur, total = [], [], 0
        for row in stream:
            line = row["text"]
            if re.match(r"^ = [^=].* = \n?$", line) and cur:
                ids = [BOS_ID] + tokenizer("".join(cur), add_special_tokens=False)["input_ids"] + [EOS_ID]
                if len(ids) > 200:
                    docs.append(ids); total += len(ids)
                cur = []
                if total >= target_tokens:
                    break
            cur.append(line)
        return docs
    except Exception as e:
        print(f"⚠ replay data unavailable ({type(e).__name__}: {e}) — continuing without replay")
        return []

replay_ids = load_replay(int(REPLAY_FRACTION * domain_train_tokens))
mixed = train_ids + replay_ids
random.Random(SEED).shuffle(mixed)

def pack(docs_ids, seq_len):
    stream = np.fromiter((t for d in docs_ids for t in d), dtype=np.int32)
    usable = len(stream) - len(stream) % seq_len
    return stream[:usable].reshape(-1, seq_len), len(stream), len(stream) - usable

train_packed, train_len, train_drop = pack(mixed, MAX_SEQ_LEN)
eval_packed, eval_len, eval_drop = pack(eval_ids, MAX_SEQ_LEN)
unseen_packed, unseen_len, unseen_drop = pack(unseen_ids, MAX_SEQ_LEN)

TRAIN_PARQUET  = os.path.join(DATA_DIR, "packed_train.parquet")
EVAL_PARQUET   = os.path.join(DATA_DIR, "packed_eval_heldout.parquet")
UNSEEN_PARQUET = os.path.join(DATA_DIR, "packed_eval_unseen_guide.parquet")
for arr, path in [(train_packed, TRAIN_PARQUET), (eval_packed, EVAL_PARQUET), (unseen_packed, UNSEEN_PARQUET)]:
    Dataset.from_dict({"input_ids": arr.tolist()}).to_parquet(path)
print("Saved:", TRAIN_PARQUET, "|", EVAL_PARQUET, "|", UNSEEN_PARQUET)
''')

code(r'''
def lens(x):
    return np.array([len(d) for d in x]) if x else np.array([0])

rows = [
    ("Documents", len(train_ids), len(replay_ids), len(eval_ids), len(unseen_ids)),
    ("Total tokens (incl. BOS/EOS)", domain_train_tokens, sum(map(len, replay_ids)), eval_len, unseen_len),
    ("Average document length (tokens)", round(lens(train_ids).mean(), 1), round(lens(replay_ids).mean(), 1),
     round(lens(eval_ids).mean(), 1), round(lens(unseen_ids).mean(), 1)),
    ("Median document length (tokens)", int(np.median(lens(train_ids))), int(np.median(lens(replay_ids))),
     int(np.median(lens(eval_ids))), int(np.median(lens(unseen_ids)))),
]
stats = pd.DataFrame(rows, columns=["metric", "domain train", "replay (WikiText-103)", "held-out 10%", "unseen guide"])
display(stats)
packed = pd.DataFrame([("CPT train (domain + replay)", len(train_packed), train_drop),
                       ("Held-out 10% (domain)", len(eval_packed), eval_drop),
                       ("Unseen guide (Direct Connect)", len(unseen_packed), unseen_drop)],
                      columns=[f"packed set ({MAX_SEQ_LEN} tokens/sequence)", "sequences", "tokens dropped (last partial chunk)"])
display(packed)
replay_share = sum(map(len, replay_ids)) / max(train_len, 1)
print(f"Replay share of the training stream: {100 * replay_share:.1f}%")

all_domain = lens(train_ids + eval_ids)
RESULTS["Step2: total domain tokens"] = f"{int(all_domain.sum()):,}"
RESULTS["Step2: average document length (tokens)"] = f"{all_domain.mean():.0f}"
RESULTS["Step2: packed sequences train / held-out / unseen"] = f"{len(train_packed):,} / {len(eval_packed):,} / {len(unseen_packed):,}"

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.hist(np.clip(all_domain, 0, 8000), bins=80, color="#2E75B6")
ax.axvline(all_domain.mean(), color="red", ls="--", label=f"mean = {all_domain.mean():.0f}")
ax.axvline(MAX_SEQ_LEN, color="green", ls=":", label=f"MAX_SEQ_LEN = {MAX_SEQ_LEN}")
ax.set_xlabel("tokens per document (clipped at 8000)"); ax.set_ylabel("count"); ax.legend(); ax.set_title("Domain document lengths")
fig.tight_layout(); savefig(fig, "step2_doc_length_hist.png"); plt.show()

first = train_packed[0].tolist()
print(f"Document boundaries (<|endoftext|>) inside packed sequence 0: {sum(t == BOS_ID for t in first)}")
print("Decoded packed sequence 0 (first 600 chars):\n", tokenizer.decode(first)[:600])
''')

md(r'''
### Step 2 — Inferences & justification
* **Reported numbers** (table above) — **[UPDATE AFTER RUN: total domain tokens, average document length, packed sequences]**.
* **Why 2048 and not the full window.** The assignment asks for chunks matching the model's context window. Qwen2.5-1.5B's config
  allows long contexts, but attention cost grows with length, and memory for full-parameter training is the binding constraint on one GPU.
  The median document fits in one 2048 chunk (histogram), so 2048 keeps most documents intact while leaving room for a useful batch;
  positions 0–2047 are well inside the positions the model was pretrained on, so there is no positional mismatch.
* **Packing vs padding.** Every one of the `n × 2048` positions is a real token; padding each document to 2048 would waste the gap between
  the average document length and 2048 in every sequence.
* **Document-level split.** Splitting documents (not pages or packed chunks) before packing guarantees the held-out set is never seen in
  CPT and is not just the neighbouring page of a training page. The unseen-guide set additionally tests transfer to a new service.
* **Replay.** 5 % general text costs little domain signal but anchors the model's general language distribution (measured in Step 5B).
''')

# =====================================================================
md(r'''
## Step 3 — Model Loading & Architecture Inspection [2 Marks]
Loaded with `AutoModelForCausalLM.from_pretrained()` (via the class `labkit.load_model`, cache-first). On an RTX 6000 / L40S we keep
**fp32 master weights** and train with **bf16 autocast** (mixed precision; the assignment allows full precision or bf16 on large GPUs),
which avoids small Adam updates being rounded away in pure-bf16 weights. **Gradient checkpointing** is enabled to cut activation memory.
''')

code(r'''
# fp32 master weights + 16-bit autocast: the assignment allows full precision on A100-class GPUs; pure-bf16 AdamW can round
# away 2e-5-sized updates. labkit.load_model is the Webinar 1 cache-first loader (HF cache on the persistent volume).
tokenizer, model = labkit.load_model(MODEL_NAME, torch_dtype=torch.float32)
model.config.use_cache = False                                     # required with gradient checkpointing (class NB4/NB5)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
emb_params       = model.model.embed_tokens.weight.numel()
print(f"Total parameters     : {total_params:,} (~{total_params / 1e9:.2f}B)")
print(f"Trainable parameters : {trainable_params:,}  → full-parameter CPT ({100 * trainable_params / total_params:.0f}% trainable)")
print(f"Embedding parameters : {emb_params:,} ({100 * emb_params / total_params:.1f}% of the model; shared with lm_head)")
print(f"Weights dtype        : {next(model.parameters()).dtype} | gradient checkpointing: {model.is_gradient_checkpointing}")
RESULTS["Step3: total / trainable parameters"] = f"{total_params:,} / {trainable_params:,}"
''')

code(r'''
cfg = model.config
arch = pd.DataFrame([
    ("model_type / architecture", f"{cfg.model_type} / {cfg.architectures}"),
    ("Decoder layers (num_hidden_layers)", cfg.num_hidden_layers),
    ("Attention (query) heads", cfg.num_attention_heads),
    ("Key/Value heads (grouped-query attention)", cfg.num_key_value_heads),
    ("Query heads per KV head", cfg.num_attention_heads // cfg.num_key_value_heads),
    ("Hidden size (d_model)", cfg.hidden_size),
    ("Head dimension = hidden / heads", cfg.hidden_size // cfg.num_attention_heads),
    ("MLP intermediate size (SwiGLU)", cfg.intermediate_size),
    ("Vocabulary size (embedding rows)", cfg.vocab_size),
    ("Max position embeddings (config)", cfg.max_position_embeddings),
    ("RoPE theta", cfg.rope_theta),
    ("Activation", cfg.hidden_act),
    ("Norm", f"RMSNorm (eps={cfg.rms_norm_eps})"),
    ("Tied input/output embeddings", cfg.tie_word_embeddings),
], columns=["property", "value"])
display(arch)
print(model)
''')

code(r'''
# lm_head check — the prediction head's output dimension must equal the vocabulary size
lm_out, lm_in = model.lm_head.weight.shape
print(f"lm_head weight shape : {tuple(model.lm_head.weight.shape)}  (out={lm_out:,}, in={lm_in:,})")
print(f"config.vocab_size    : {cfg.vocab_size:,}")
print(f"len(tokenizer)       : {len(tokenizer):,}  → rows {len(tokenizer):,}..{cfg.vocab_size - 1:,} are padding rows never produced by the tokenizer")
assert lm_out == cfg.vocab_size, "lm_head output dim != vocab size"
assert lm_in == cfg.hidden_size
print(f"lm_head tied to embed_tokens: {model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()}")
print("✅ lm_head output dimension == vocabulary size")
''')

md(r'''
### Baseline inference (before CPT)
Three domain prompts — realistic Tier-1 AWS tickets — reused after CPT (Step 5) and after QLoRA (B3). Base/CPT models are *not*
instruction-tuned, so they get the prompt as a plain completion (`Question: … Answer:`); the QLoRA model gets the same question through
its chat template. Greedy decoding (CS-5) with a mild repetition penalty is used everywhere, so comparisons are deterministic.
''')

code(r'''
DOMAIN_PROMPTS = [
    "My EC2 instance is unreachable over SSH after I changed its security group. How do I troubleshoot this?",
    "My Application Load Balancer is returning HTTP 503 errors to clients. What should I check?",
    "My Lambda function times out when it tries to reach the internet after I connected it to a VPC. How do I fix it?",
]
SYSTEM_PROMPT = ("You are an AWS cloud support assistant. Answer the customer's question with a concise, accurate "
                 "1–3 sentence answer based on AWS documentation.")
IM_START_ID = tokenizer.convert_tokens_to_ids("<|im_start|>")
IM_END_ID   = tokenizer.convert_tokens_to_ids("<|im_end|>")
STOP_IDS    = [EOS_ID, IM_END_ID]

def as_completion(q):
    return f"Question: {q}\nAnswer:"

@torch.no_grad()
def generate(model, tok, prompts, chat=False, max_new_tokens=220, batch_size=8, return_stopped=False):
    model.eval()
    tok.padding_side = "left"
    outs, stopped = [], []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True) if chat else p for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        # Greedy (CS-5: "baseline for all decoding") via labkit.gen_kwargs from Webinar 1; deterministic so the
        # base / CPT / QLoRA comparison changes only because of the weights.
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            gen = model.generate(**enc, **labkit.gen_kwargs(tok, max_new_tokens, 0.0, repetition_penalty=1.1,
                                                             eos_token_id=STOP_IDS, use_cache=True))
        for g in gen:
            new = g[enc["input_ids"].shape[1]:]
            outs.append(tok.decode(new, skip_special_tokens=True).strip())
            stopped.append(any(t in STOP_IDS for t in new.tolist()))
    tok.padding_side = "right"
    return (outs, stopped) if return_stopped else outs

baseline_outputs = generate(model, tokenizer, [as_completion(q) for q in DOMAIN_PROMPTS])
with open(os.path.join(DATA_DIR, "baseline_outputs.json"), "w") as f:
    json.dump(dict(zip(DOMAIN_PROMPTS, baseline_outputs)), f, indent=2)
show_df(pd.DataFrame({"prompt": DOMAIN_PROMPTS, "base model output (before CPT)": baseline_outputs}))
''')

md(r'''
### Step 3 — Inferences
* **Parameter count:** ≈ 1.54 B parameters, all trainable for CPT (full-parameter continued pretraining, as in class Notebook 5).
  About 15 % of them are the 151,936 × 1,536 embedding matrix, which is **tied** with `lm_head` (one matrix serves as both input
  embedding and output projection, so it is counted once).
* **Architecture:** 28 decoder layers; 12 query heads share only 2 key/value heads (**grouped-query attention**: 6 query heads per KV head,
  so the KV-cache is 6× smaller than with one KV head per query head); hidden size 1,536; head dimension 128; SwiGLU MLP of 8,960;
  RMSNorm; RoPE — the LLaMA-family design discussed in CS-4.
* **lm_head check:** output dimension = `vocab_size` = 151,936, larger than `len(tokenizer)`; the extra rows are unused padding rows.
* **Baseline behaviour — [UPDATE AFTER RUN].** What to look for: whether the answers mention AWS-specific checks (security-group inbound
  rule for port 22, network ACLs, route table/internet gateway, target-group health checks, NAT gateway for a VPC-attached Lambda) or stay
  generic / drift into unrelated text. This is the reference point for Step 5.
''')

# =====================================================================
md(r'''
## Step 4 — CPT Training Loop & Loss Analysis [2 Marks]
The packed Parquet is wrapped in the class **`CustomDataset`** (PyTorch `Dataset`, `labels = input_ids`; the model shifts labels
internally for next-token prediction) and trained with the Hugging Face `Trainer` plus the class **`LossLoggingCallback`**
(a custom `TrainerCallback` capturing the loss at every logging step).

| Hyper-parameter | Value | Justification |
|---|---|---|
| epochs | 1 | one pass over the domain tokens — standard for CPT; more passes over a small corpus raise forgetting and over-fitting |
| learning rate | 2e-5 (peak) | conservative for full-parameter CPT: adapts to the domain while limiting forgetting (assignment tip; CS-2 slide 20 trade-off) |
| schedule / warm-up | cosine, 5 % warm-up | re-warm then decay (CS-2 slide 20): warm-up avoids an early spike while optimizer statistics are still empty |
| effective batch | 2 × 8 grad-accum × 2048 = **32,768 tokens/step** | stable gradients within GPU memory for a 1.5B full-parameter run |
| weight decay / grad-clip | 0.01 / 1.0 | regularisation + protection against loss spikes |
| precision | fp32 master weights + bf16 autocast | bf16 compute on Ampere/Ada/Blackwell; fp32 master weights keep small updates |
| gradient checkpointing | on | recomputes activations in the backward pass to save memory |
| eval | every 25 steps on 128 held-out sequences | held-out curve to judge where learning plateaus |
| checkpoints | `save_strategy="no"`, final save only | optimizer-state checkpoints (several × model size) would not fit the 15 GB volume |

If the GPU runs out of memory, set `per_device_train_batch_size=1` and `gradient_accumulation_steps=16` (same tokens/step).
''')

code(r'''
from torch.utils.data import Dataset as TorchDataset, Subset
from transformers import Trainer, TrainingArguments, TrainerCallback

class CustomDataset(TorchDataset):
    """Class Notebook 5 dataset: packed Parquet → {input_ids, labels}."""
    def __init__(self, parquet_path, max_seq_length):
        self.max_seq_length = max_seq_length
        self.dataset = datasets.load_dataset("parquet", data_files=parquet_path, split="train")
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        input_ids = torch.LongTensor(self.dataset[idx]["input_ids"])[: self.max_seq_length]
        pad_length = self.max_seq_length - len(input_ids)
        if pad_length > 0:
            input_ids = F.pad(input_ids, (0, pad_length), value=EOS_ID)
        return {"input_ids": input_ids, "labels": input_ids.clone()}

class LossLoggingCallback(TrainerCallback):
    """Captures training (and eval) loss at every logging step."""
    def __init__(self):
        self.logs = []
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            self.logs.append({**logs, "step": state.global_step})

train_dataset = CustomDataset(TRAIN_PARQUET, MAX_SEQ_LEN)
eval_dataset  = CustomDataset(EVAL_PARQUET, MAX_SEQ_LEN)
eval_subset   = Subset(eval_dataset, range(min(128, len(eval_dataset))))
print(f"train sequences: {len(train_dataset):,} | held-out sequences: {len(eval_dataset):,} | sample shape: {tuple(train_dataset[0]['input_ids'].shape)}")
''')

code(r'''
# Assignment tip: a *pretrained* model starts at loss ≈ 2–4; ≈ ln(vocab) ≈ 11.9 would mean random initialisation
@torch.no_grad()
def mean_loss(model, ds, n=16, bs=4):
    model.eval(); losses = []
    for i in range(0, min(n, len(ds)), bs):
        batch = torch.stack([ds[j]["input_ids"] for j in range(i, min(i + bs, n, len(ds)))]).to(model.device)
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            losses.append(model(input_ids=batch, labels=batch).loss.item())
    return float(np.mean(losses))

initial_train_loss = mean_loss(model, train_dataset)
initial_eval_loss  = mean_loss(model, eval_dataset)
print(f"Initial loss — train batch: {initial_train_loss:.3f} | held-out batch: {initial_eval_loss:.3f} "
      f"(random-init reference ln(V) = {math.log(cfg.vocab_size):.2f})")
assert initial_train_loss < 6, "Loss looks like random initialisation — check model loading!"
''')

code(r'''
FORCE_RETRAIN = False      # True = retrain even if a CPT checkpoint exists
# -1 = one full epoch. Prototype on the real corpus: ≈ 7–9 M domain tokens → ≈ 250–280 optimizer steps at 32,768 tokens/step.
MAX_CPT_STEPS = 20 if SMOKE_TEST else -1
CPT_LOG_PATH  = os.path.join(DATA_DIR, "cpt_logs.json")

cpt_args = TrainingArguments(
    output_dir=labkit.training_dir("a1a_cpt"),           # labkit (Webinar 1): persistent volume, not pod home
    num_train_epochs=1, max_steps=MAX_CPT_STEPS,
    # 2 × 8 × 2048 = 32,768 tokens/step (class NB5 used 2 × 1 × 32 for a demo). If OOM: batch 1, accumulation 16.
    per_device_train_batch_size=1 if SMOKE_TEST else 2, per_device_eval_batch_size=2 if SMOKE_TEST else 4,
    gradient_accumulation_steps=4 if SMOKE_TEST else 8,
    # LR 2e-5: below class NB5's 5e-5 because this is full-parameter CPT of a stronger model (assignment tip: lower LR
    # if loss spikes or general knowledge degrades). Cosine + 5 % warm-up = "re-warm then re-decay" (CS-2 slide 20).
    learning_rate=2e-5, lr_scheduler_type="cosine", warmup_ratio=0.05,
    weight_decay=0.01, max_grad_norm=1.0,                # weight decay 0.01 as in class NB5
    # adamw_torch in the lab; 8-bit Adam in the smoke test so the optimizer states fit a small GPU.
    optim="adamw_bnb_8bit" if SMOKE_TEST else "adamw_torch",
    bf16=BF16, fp16=not BF16,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},   # assignment Step 3 + class NB5
    logging_steps=2 if SMOKE_TEST else 5, eval_strategy="steps", eval_steps=10 if SMOKE_TEST else 25,
    save_strategy="no", report_to="none", seed=SEED,
    dataloader_num_workers=0, remove_unused_columns=False,
)
tokens_per_step = cpt_args.per_device_train_batch_size * cpt_args.gradient_accumulation_steps * MAX_SEQ_LEN
print(f"Effective batch: {tokens_per_step:,} tokens/step | optimizer steps per epoch ≈ "
      f"{len(train_dataset) // (cpt_args.per_device_train_batch_size * cpt_args.gradient_accumulation_steps):,}")

if os.path.exists(os.path.join(CPT_DIR, "config.json")) and os.path.exists(CPT_LOG_PATH) and not FORCE_RETRAIN:
    print(f"CPT checkpoint already present at {CPT_DIR} — loading saved logs (FORCE_RETRAIN=True to retrain).")
    with open(CPT_LOG_PATH) as f:
        saved = json.load(f)
    cpt_logs, cpt_metrics = saved["logs"], saved["metrics"]
else:
    loss_cb = LossLoggingCallback()
    trainer = Trainer(model=model, args=cpt_args, train_dataset=train_dataset, eval_dataset=eval_subset, callbacks=[loss_cb])
    print(f"Starting CPT on {len(train_dataset):,} sequences × {MAX_SEQ_LEN} tokens")
    torch.cuda.reset_peak_memory_stats()
    train_out = trainer.train()
    cpt_metrics = {**train_out.metrics, "peak_gpu_mem_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "initial_train_loss": initial_train_loss, "initial_eval_loss": initial_eval_loss}
    cpt_logs = loss_cb.logs
    model.config.use_cache = True
    model.to(AMP_DTYPE).save_pretrained(CPT_DIR, safe_serialization=True)   # 16-bit halves disk usage (15 GB volume)
    tokenizer.save_pretrained(CPT_DIR)
    with open(CPT_LOG_PATH, "w") as f:
        json.dump({"logs": cpt_logs, "metrics": cpt_metrics}, f, indent=2)
    del trainer
    free_gpu()
    print(f"✅ CPT model + tokenizer saved to {CPT_DIR}")

display(pd.DataFrame([cpt_metrics]).T.rename(columns={0: "value"}))
print("Saved files:", sorted(os.listdir(CPT_DIR)))
labkit.disk_report()
''')

code(r'''
train_logs = [l for l in cpt_logs if "loss" in l]
eval_logs  = [l for l in cpt_logs if "eval_loss" in l]
steps  = [0] + [l["step"] for l in train_logs]
losses = [cpt_metrics["initial_train_loss"]] + [l["loss"] for l in train_logs]

print(f"{'step':>6} {'train loss':>11} {'lr':>10}")
for l in train_logs:
    print(f"{l['step']:>6} {l['loss']:>11.4f} {l.get('learning_rate', float('nan')):>10.2e}")

def ema(values, alpha=0.2):
    out, s = [], None
    for v in values:
        s = v if s is None else alpha * v + (1 - alpha) * s
        out.append(s)
    return out

def find_plateau(steps, losses, share=0.90):
    """First step at which the smoothed loss has achieved `share` of its total decrease."""
    sm = ema(losses)
    start, best = sm[0], min(sm)
    if start - best < 1e-6:
        return steps[-1], sm[-1], sm
    target = start - share * (start - best)
    i = next(i for i, v in enumerate(sm) if v <= target)
    return steps[i], sm[i], sm

plateau_step, plateau_loss, smoothed = find_plateau(steps, losses)
final_loss = float(np.mean(losses[-5:]))
RESULTS["Step4: CPT loss start -> end (train)"] = f"{losses[0]:.3f} -> {final_loss:.3f}"
RESULTS["Step4: plateau (90% of decrease reached) at step"] = f"{plateau_step} of {steps[-1]}"
if eval_logs:
    RESULTS["Step4: held-out eval loss start -> end"] = f"{cpt_metrics['initial_eval_loss']:.3f} -> {eval_logs[-1]['eval_loss']:.3f}"
print(f"\nStart loss {losses[0]:.3f} → final (mean of last 5 logs) {final_loss:.3f} "
      f"({100 * (losses[0] - final_loss) / losses[0]:.1f}% lower); 90% of the decrease reached at step {plateau_step} of {steps[-1]}")

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(steps, losses, marker="o", ms=3, lw=1, color="#2E75B6", alpha=0.6, label="training loss")
ax.plot(steps, smoothed, lw=2.5, color="#1F3864", label="training loss (EMA)")
if eval_logs:
    ax.plot([0] + [l["step"] for l in eval_logs], [cpt_metrics["initial_eval_loss"]] + [l["eval_loss"] for l in eval_logs],
            marker="s", lw=2, color="#C00000", label="held-out eval loss")
ax.axvline(plateau_step, color="gray", ls="--", label=f"plateau ≈ step {plateau_step}")
ax.set_title(f"Continual pre-training — loss vs step ({MODEL_NAME} on AWS docs)", fontweight="bold")
ax.set_xlabel("optimizer step"); ax.set_ylabel("cross-entropy loss"); ax.grid(ls="--", alpha=0.5); ax.legend()
fig.tight_layout(); savefig(fig, "step4_cpt_loss_curve.png"); plt.show()
''')

md(r'''
### Step 4 — Inferences
* **Starting point — [UPDATE AFTER RUN with the printed initial loss].** A value in the 2–4 band (vs ≈ 11.9 = ln 151,936 for random
  weights) confirms the pretrained weights were loaded — strategy "2b" from class Notebook 4.
* **Shape of the curve — [UPDATE AFTER RUN].** What to look for: a fast drop in the first part of training (AWS vocabulary, CLI syntax,
  recurring phrasing), then a slow decline; the dashed line marks where 90 % of the total (smoothed) decrease has been reached, i.e. where
  the curve plateaus. Later gains are small because the cosine schedule lowers the LR and the remaining loss is genuinely unpredictable text.
* **Train vs held-out — [UPDATE AFTER RUN].** If the held-out loss falls with the training loss, the model is learning the domain distribution
  rather than memorising documents; a widening gap would indicate over-fitting.
* **Stability.** Warm-up, gradient clipping and the conservative LR are there to prevent spikes; if spikes appear, lower the LR or lengthen
  the warm-up (assignment tip).
* **Checkpoint:** final model + tokenizer saved (bf16 safetensors) to persistent storage and reused in Step 5 and Part B.
''')

# =====================================================================
md(r'''
## Step 5 — Evaluation: Perplexity & Catastrophic Forgetting [2 Marks]
### 5A — Domain perplexity
Standard cross-entropy evaluation loop (no gradients, no training): $\mathrm{PPL} = \exp\big(\frac{1}{N}\sum_i -\log p(x_i \mid x_{<i})\big)$
over every predicted token. Both models are evaluated in bf16 on exactly the same tokens:
* **held-out 10 %** of the domain documents (the required evaluation), and
* the **unseen Direct Connect guide** (an AWS service absent from CPT — tests transfer, not memorisation).
''')

code(r'''
del model
free_gpu()
base_tok, base_model = labkit.load_model(MODEL_NAME)     # original pretrained weights (bf16)
cpt_tok,  cpt_model  = labkit.load_model(CPT_DIR)        # our CPT checkpoint (bf16)

@torch.no_grad()
def perplexity(model, packed, bs=4):
    model.eval()
    total_nll, total_tok = 0.0, 0
    for i in range(0, len(packed), bs):
        batch = torch.as_tensor(np.asarray(packed[i:i + bs]), dtype=torch.long, device=model.device)
        loss = model(input_ids=batch, labels=batch).loss          # mean over B × (T-1) predicted tokens
        n = batch.size(0) * (batch.size(1) - 1)
        total_nll += loss.item() * n; total_tok += n
    return math.exp(total_nll / total_tok), total_tok

def load_packed(path):
    return np.asarray(datasets.load_dataset("parquet", data_files=path, split="train")["input_ids"])

ppl_rows = []
for label, path in [("AWS held-out 10% (domain)", EVAL_PARQUET), ("Unseen guide: Direct Connect", UNSEEN_PARQUET)]:
    packed_eval = load_packed(path)
    b, n_tok = perplexity(base_model, packed_eval)
    c, _ = perplexity(cpt_model, packed_eval)
    ppl_rows.append({"evaluation set": f"{label} ({n_tok:,} tokens)", "Base PPL": round(b, 3), "CPT PPL": round(c, 3),
                     "PPL reduction %": round(100 * (b - c) / b, 2)})
ppl_df = pd.DataFrame(ppl_rows)
display(ppl_df)
base_ppl, cpt_ppl, ppl_drop = ppl_df.iloc[0]["Base PPL"], ppl_df.iloc[0]["CPT PPL"], ppl_df.iloc[0]["PPL reduction %"]
RESULTS["Step5A: held-out PPL base -> CPT (reduction)"] = f"{base_ppl} -> {cpt_ppl} ({ppl_drop}%)"
RESULTS["Step5A: unseen-guide PPL base -> CPT (reduction)"] = f"{ppl_df.iloc[1]['Base PPL']} -> {ppl_df.iloc[1]['CPT PPL']} ({ppl_df.iloc[1]['PPL reduction %']}%)"
print(f"Domain perplexity: base {base_ppl} → CPT {cpt_ppl} ⇒ {ppl_drop}% reduction (typical successful CPT: 10–40%)")
''')

code(r'''
with open(os.path.join(DATA_DIR, "baseline_outputs.json")) as f:
    baseline_outputs = json.load(f)
cpt_domain_outputs = generate(cpt_model, cpt_tok, [as_completion(q) for q in DOMAIN_PROMPTS])
with open(os.path.join(DATA_DIR, "cpt_domain_outputs.json"), "w") as f:
    json.dump(dict(zip(DOMAIN_PROMPTS, cpt_domain_outputs)), f, indent=2)
show_df(pd.DataFrame({"prompt": DOMAIN_PROMPTS,
                      "Base (before CPT)": [baseline_outputs[q] for q in DOMAIN_PROMPTS],
                      "CPT model": cpt_domain_outputs}))
''')

md(r'''
### 5B — Catastrophic forgetting check
General-knowledge prompts unrelated to AWS, answered by both models (greedy). Verdict per prompt:
**Retained** if the CPT model still states the correct fact (or improves on the base model); **Degraded** if the base model was correct and
the CPT model is not. When *both* are wrong the fact was never reliably known, so nothing was lost — reported as "Retained (base also
incorrect)" and flagged. As a quantitative complement we measure perplexity on **WikiText-2 test** (general English).
''')

code(r'''
GENERAL_PROMPTS = [
    ("The capital of France is",                  [r"\bparis\b"]),
    ("Water boils at",                            [r"\b100\s*(°|degrees|º)?\s*c", r"\b212\b", r"\b100\b"]),
    ("The speed of light is approximately",       [r"299[, ]?792", r"300[, ]?000", r"186[, ]?(000|282)", r"3(\.0)?\s*[x×*]\s*10"]),
    ("The largest planet in our solar system is", [r"\bjupiter\b"]),        # extra check
    ("The author of Romeo and Juliet is",         [r"\bshakespeare\b"]),    # extra check
]
prompts = [p for p, _ in GENERAL_PROMPTS]
base_gen = generate(base_model, base_tok, prompts, max_new_tokens=40)
cpt_gen  = generate(cpt_model,  cpt_tok,  prompts, max_new_tokens=40)

def correct(text, patterns):
    return any(re.search(p, text.lower()) for p in patterns)

def verdict(base_ok, cpt_ok):
    if cpt_ok:
        return "Retained"
    return "Degraded" if base_ok else "Retained (base also incorrect)"

rows = []
for (p, pats), b, c in zip(GENERAL_PROMPTS, base_gen, cpt_gen):
    b_ok, c_ok = correct(b, pats), correct(c, pats)
    rows.append({"prompt": p, "Base model": b, "CPT model": c, "base correct": b_ok, "CPT correct": c_ok, "Verdict": verdict(b_ok, c_ok)})
forget_df = pd.DataFrame(rows)
show_df(forget_df)
RESULTS["Step5B: forgetting verdicts"] = ", ".join(f"{v}: {n}" for v, n in forget_df.Verdict.value_counts().items())
print(RESULTS["Step5B: forgetting verdicts"])
''')

code(r'''
wiki = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
wiki_ids = base_tok("\n".join(t for t in wiki["text"] if t.strip()), add_special_tokens=False)["input_ids"]
# WikiText-2 *test* (class NB2 used WikiText) — disjoint from the WikiText-103 *train* text used for replay.
wiki_packed = np.asarray(wiki_ids[: (len(wiki_ids) // MAX_SEQ_LEN) * MAX_SEQ_LEN]).reshape(-1, MAX_SEQ_LEN)[:8 if SMOKE_TEST else 128]
wiki_base, wiki_n = perplexity(base_model, wiki_packed)
wiki_cpt, _       = perplexity(cpt_model, wiki_packed)
wiki_change = 100 * (wiki_cpt - wiki_base) / wiki_base
RESULTS["Step5B: WikiText-2 PPL base -> CPT (change)"] = f"{wiki_base:.3f} -> {wiki_cpt:.3f} ({wiki_change:+.2f}%)"

summary = pd.concat([ppl_df.rename(columns={"PPL reduction %": "change %"}).assign(**{"change %": lambda d: -d["change %"]}),
                     pd.DataFrame([{"evaluation set": f"WikiText-2 test (general, {wiki_n:,} tokens)", "Base PPL": round(wiki_base, 3),
                                    "CPT PPL": round(wiki_cpt, 3), "change %": round(wiki_change, 2)}])], ignore_index=True)
display(summary)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (_, r) in zip(axes, summary.iterrows()):
    ax.bar(["Base", "CPT"], [r["Base PPL"], r["CPT PPL"]], color=["#A6A6A6", "#2E75B6"])
    for i, v in enumerate([r["Base PPL"], r["CPT PPL"]]):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    ax.set_title(r["evaluation set"].split(" (")[0], fontsize=10)
fig.suptitle("Perplexity: base vs CPT (lower is better)"); fig.tight_layout(); savefig(fig, "step5_perplexity.png"); plt.show()

del base_model, cpt_model
free_gpu()
FREE_BASE_MODEL_AFTER_STEP5 = True     # frees ≈ 2.9 GiB for the teacher model in B1; re-downloads if Step 3 is re-run
if FREE_BASE_MODEL_AFTER_STEP5:
    labkit.remove_model(MODEL_NAME)
labkit.disk_report()
''')

md(r'''
### Step 5 — Inferences
* **Domain adaptation — [UPDATE AFTER RUN: held-out base PPL → CPT PPL, x % reduction].** A reduction in (or above) the 10–40 % band means
  the model assigns higher probability to AWS text it never saw: service names, CLI syntax, error strings and documentation phrasing.
* **Transfer to an unseen service — [UPDATE AFTER RUN].** A smaller but positive reduction on the Direct Connect guide shows the gain is
  general AWS-documentation knowledge, not memorisation of the training guides.
* **Domain prompts — [UPDATE AFTER RUN].** What to look for versus the Step 3 baseline: more AWS-specific checks and correct terminology; the
  answers are still *documentation-style continuations* rather than structured answers, because CPT adds knowledge but not instruction
  following — the motivation for Part B.
* **Catastrophic forgetting — [UPDATE AFTER RUN with the verdicts and the WikiText-2 change].** Expected: facts retained and only a small rise
  in general-text perplexity, because of (i) 5 % replay of general text, (ii) a conservative LR with warm-up and cosine decay, and (iii) a single
  epoch (CS-2 slides 19–20). If the WikiText-2 perplexity rose sharply or verdicts were *Degraded*, the remedies are the assignment's tips —
  10× lower LR or half the steps — or a larger replay share.
''')

# =====================================================================
md(r'''
---
# PART B — Instruction Fine-Tuning with QLoRA [5 Marks]

## Part B1 — Instruction Dataset Creation [2 Marks]
**Method: synthetic generation with an external teacher LLM + heuristic validation** (the *hybrid pipeline* of CS-3 slide 8).

1. **Source passages:** only text inside the guides' *Troubleshoot…* sections (located with the PDF bookmarks in Step 1), from the cleaned
   training-guide documents, cut into passages of ≈ 250–600 words along page boundaries; up to 80 passages per guide, spread evenly.
   Direct Connect is not used here because it is the unseen-guide test set of Part A.
2. **Synthetic generation:** `Qwen2.5-3B-Instruct` (run in the lab) writes **3 pairs per passage, one of each question type**:
   *factual* (what something is or means), *procedural* (how to fix or do something) and *comparative* (difference between two
   options, causes or settings). The prompt contains the required line *"Each response must be a concise 1–3 sentence answer in your
   own words. Do not copy text verbatim."*
3. **Validation:** JSON/schema → valid question type → no meta-references → **response ≥ 30 words** and **≤ 3 sentences** →
   **no verbatim copying** (no run of 10 or more words copied from the passage) → **grounding** (≥ 40 % of the response's content words
   occur in the passage) → **number check** (every number in the response occurs in the passage) → de-duplication → **template cap**
   (no instruction opening may cover more than 20 % of the pairs).
4. **Checks reported after the funnel:** question type per guide, top instruction and response templates with their share (flagged if
   > 20 %), most repeated response phrases, and a manual **spot-check of 15 random pairs**.
5. **Split 80 / 20 by source passage**, so pairs generated from the same passage never appear in both train and eval.

The rules ask for both "1–3 sentences" and "at least 30 words". We apply both: 2–3 full sentences of 30–90 words leave room for a
cause and a fix.
''')

code(r'''
# Passages come only from "Troubleshoot…" sections (every guide has 4–69 of these bookmarks); keyword scoring picked
# error-code tables and scripts instead. 250–600 words gives enough material for three different questions.
# 3 pairs per passage = one factual, one procedural, one comparative question.
MIN_PASSAGE_WORDS, MAX_PASSAGE_WORDS, PAIRS_PER_PASSAGE = 250, 600, 3
# 80 passages per guide uses most of the 1,313 troubleshooting passages (≈ 20 min of teacher time on an L40S).
MAX_PASSAGES_PER_GUIDE = 3 if SMOKE_TEST else 80

clean_df = pd.read_parquet(os.path.join(DATA_DIR, "clean_docs.parquet"))

def troubleshooting_passages(doc_row):
    pages, trouble = EXTRACT[doc_row.guide]["pages"], TROUBLE_PAGES[doc_row.guide]
    out, buf, words, first = [], [], 0, None
    def flush(last):
        if words >= 80:
            out.append({"guide": doc_row.guide, "pages": f"{first}-{last}", "section": doc_row.crumb,
                        "text": join_pages(buf), "words": words})
    for q in range(doc_row.start_page, doc_row.end_page + 1):
        t = pages[q - 1]
        if q in trouble and t:
            n = len(t.split())
            if buf and words + n > MAX_PASSAGE_WORDS:
                flush(q - 1); buf, words, first = [], 0, None
            first = first or q
            buf.append(t); words += n
            if words >= MIN_PASSAGE_WORDS:
                flush(q); buf, words, first = [], 0, None
        elif buf:
            flush(q - 1); buf, words, first = [], 0, None
    if buf:
        flush(doc_row.end_page)
    return out

all_passages = [p for r in clean_df[~clean_df.eval_only].itertuples() for p in troubleshooting_passages(r)]
src_passages = []
for guide in sorted({p["guide"] for p in all_passages}):
    ps = [p for p in all_passages if p["guide"] == guide]
    if len(ps) > MAX_PASSAGES_PER_GUIDE:
        ps = [ps[int(i * len(ps) / MAX_PASSAGES_PER_GUIDE)] for i in range(MAX_PASSAGES_PER_GUIDE)]
    src_passages += ps
for i, p in enumerate(src_passages):
    p["passage_id"] = i
src_df = pd.DataFrame(src_passages)
print(f"Troubleshooting passages available: {len(all_passages):,} → selected {len(src_df)} "
      f"(words/passage median {src_df.words.median():.0f})")
display(src_df.groupby("guide").agg(passages=("text", "count"), median_words=("words", "median")))
show_df(src_df[["guide", "pages", "section", "words"]].head(5))
''')

code(r'''
TEACHER_SYSTEM = "You are a senior AWS cloud support engineer who writes high-quality training data for a Tier-1 troubleshooting assistant."
REQUIRED_LINE = "Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim."

TEACHER_PROMPT_TEMPLATE = """Read the AWS documentation text below and generate {k} instruction-response pairs in JSON format based ONLY on this text.

Section: {section}

Rules:
- Write exactly one pair of each question type:
  * "factual": asks what something is, means or does (a setting, limit, error message, status or component in the text).
  * "procedural": asks how to fix a problem or how to do a task described in the text.
  * "comparative": asks about the difference between two options, causes, settings or approaches that both appear in the text, or when to use one instead of the other.
- "instruction": a realistic question a customer could send to AWS support. Word it naturally and differently each time; do not start every question with the same words.
- "response": Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim. Use 30 to 90 words. Use only facts that appear in the text, keep service names, error messages and numbers accurate, and give the reason, not only the action.
- Never invent information.
- Do not mention "the text", "the document", "the section" or "the passage".
- Output ONLY a JSON array of objects with the keys "type", "instruction" and "response".

TEXT:
\"\"\"
{context}
\"\"\""""

print("=== Exact prompt template used for synthetic generation ===")
print("[system]", TEACHER_SYSTEM)
print("[user]", TEACHER_PROMPT_TEMPLATE)
assert REQUIRED_LINE in TEACHER_PROMPT_TEMPLATE      # line required by the submission guidelines
print("Required guideline line present in the prompt:", REQUIRED_LINE in TEACHER_PROMPT_TEMPLATE)
''')

code(r'''
# The cache name includes the prompt version and the passage cap, so a changed prompt or cap regenerates instead of re-using old output.
RAW_GEN_PATH = os.path.join(DATA_DIR, f"teacher_raw_generations_v4_p{MAX_PASSAGES_PER_GUIDE}.jsonl")
REMOVE_TEACHER_AFTER_USE = True      # frees ≈ 5.8 GiB once the generations are cached

if os.path.exists(RAW_GEN_PATH):
    with open(RAW_GEN_PATH) as f:
        raw_gens = [json.loads(l) for l in f]
    print(f"Loaded {len(raw_gens)} cached teacher generations from {RAW_GEN_PATH}")
else:
    labkit.disk_report()
    t_tok, t_model = labkit.load_model(TEACHER_MODEL)
    t_tok.padding_side = "left"

    def build_prompt(p):
        ids = t_tok(p["text"], add_special_tokens=False)["input_ids"][:1200]
        msgs = [{"role": "system", "content": TEACHER_SYSTEM},
                {"role": "user", "content": TEACHER_PROMPT_TEMPLATE.format(k=PAIRS_PER_PASSAGE, section=p["section"], context=t_tok.decode(ids))}]
        return t_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    prompts = [build_prompt(p) for p in src_passages]
    raw_gens, BS, t0 = [], 4 if SMOKE_TEST else 16, time.time()
    for i in range(0, len(prompts), BS):
        enc = t_tok(prompts[i:i + BS], return_tensors="pt", padding=True).to(t_model.device)
        with torch.no_grad():
            # Greedy; repetition_penalty 1.05 = the value in Qwen2.5-3B-Instruct's own generation_config.json.
            out = t_model.generate(**enc, **labkit.gen_kwargs(t_tok, 400 if SMOKE_TEST else 1000, 0.0, repetition_penalty=1.05))
        for j, o in enumerate(out):
            raw_gens.append({"passage_id": i + j, "output": t_tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)})
        print(f"  generated {min(i + BS, len(prompts))}/{len(prompts)} passages  ({time.time() - t0:.0f}s)")
    with open(RAW_GEN_PATH, "w") as f:
        for r in raw_gens:
            f.write(json.dumps(r) + "\n")
    del t_model
    free_gpu()
    if REMOVE_TEACHER_AFTER_USE:
        labkit.remove_model(TEACHER_MODEL)
    labkit.disk_report()

print("\nExample raw teacher output:\n", raw_gens[0]["output"][:1200])
''')

code(r'''
def parse_pairs(text):
    text = re.sub(r"```(?:json)?", "", text)
    s, e = text.find("["), text.rfind("]")
    if s != -1 and e > s:
        try:
            items = json.loads(text[s:e + 1])
            if isinstance(items, list):
                return items
        except json.JSONDecodeError:
            pass
    items = []
    for m in re.findall(r"\{[^{}]*\}", text, flags=re.S):         # salvage individual objects
        try:
            items.append(json.loads(m))
        except json.JSONDecodeError:
            continue
    return items

def as_text(v):
    if isinstance(v, list):
        return "\n".join(f"{i + 1}. {str(x).strip()}" for i, x in enumerate(v))
    return str(v).strip() if v is not None else ""

STOP = set("the a an and or of to in on for with is are be by as at this that it from your you can if not use using when then make sure".split())
def content_words(s):
    return [w for w in re.findall(r"[a-z0-9][a-z0-9\-_.:/]*[a-z0-9]", s.lower()) if len(w) > 3 and w not in STOP]

def grounding(resp, src):
    words, src_l = content_words(resp), src.lower()
    return sum(w in src_l for w in words) / max(len(words), 1)

# Grounding = share of response content words present in the passage (v1 idea, kept). The number check is new in v2:
# invented ports/sizes/versions are the most harmful hallucination in troubleshooting answers.
def numbers_supported(resp, src):
    nums = {n for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)*(?![\w.]*\d)", re.sub(r"(?m)^\s*\d+[.)]\s", "", resp)) if len(n) > 1 or int(n) > 10}
    return all(n in src for n in nums)

TYPES = ("factual", "procedural", "comparative")
COMPARE_RE = re.compile(r"\b(differen\w*|compare\w*|comparison|versus|vs\.?|instead of|rather than|better|prefer\w*|which (one|option|method|should)|when should i use|or)\b", re.I)
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'`])")

def n_sentences(text):
    text = re.sub(r"`[^`]*`", "CODE", text)                      # dots inside commands / file names are not sentence ends
    text = re.sub(r"\b(e\.g|i\.e|etc|vs)\.", r"\1", text, flags=re.I)
    return len([x for x in SENT_RE.split(text.strip()) if x.strip()])

def longest_copied_run(resp, src):
    """Length (in words) of the longest word sequence of the response that also appears in the passage."""
    r = re.findall(r"[a-z0-9]+", resp.lower())
    s_words = re.findall(r"[a-z0-9]+", src.lower())
    grams = {}
    for n in (6, 8, 10, 12, 15, 20):
        grams[n] = {" ".join(s_words[i:i + n]) for i in range(len(s_words) - n + 1)}
    best = 0
    for n in (6, 8, 10, 12, 15, 20):
        if any(" ".join(r[i:i + n]) in grams[n] for i in range(len(r) - n + 1)):
            best = n
        else:
            break
    return best

def template_key(instr, k=3):
    """Instruction 'template' = its first k words, lower-cased (e.g. 'how do i', 'what is the')."""
    return " ".join(re.findall(r"[a-z0-9']+", instr.lower())[:k])

META_RE = re.compile(r"\b(the|this|provided|given|above) (text|document|passage|context|section)\b", re.I)
MIN_RESPONSE_WORDS, MAX_RESPONSE_SENTENCES, MAX_COPIED_RUN, MAX_TEMPLATE_SHARE = 30, 3, 10, 0.20
passage_text = {p["passage_id"]: p for p in src_passages}

candidates = []
for g in raw_gens:
    p = passage_text[g["passage_id"]]
    for it in parse_pairs(g["output"]):
        if isinstance(it, dict):
            candidates.append({"type": str(it.get("type", "")).strip().lower(),
                               "instruction": as_text(it.get("instruction")), "response": as_text(it.get("response")),
                               "passage_id": p["passage_id"], "guide": p["guide"],
                               "source": f"{p['guide']} p.{p['pages']} | {p['section'][-80:]}", "_src": p["text"]})
for c in candidates:
    c["response_words"] = len(c["response"].split())
    c["sentences"] = n_sentences(c["response"])
    c["copied_run"] = longest_copied_run(c["response"], c["_src"])

funnel = [("raw pairs parsed from teacher JSON", len(candidates))]
def step(name, keep):
    global pairs
    pairs = [c for c in pairs if keep(c)]
    funnel.append((name, len(pairs)))

pairs = candidates
step("schema valid (non-empty instruction & response)", lambda c: c["instruction"] and c["response"])
step("question type is factual / procedural / comparative", lambda c: c["type"] in TYPES)
step("comparative questions really compare two things", lambda c: c["type"] != "comparative" or COMPARE_RE.search(c["instruction"]))
step("instruction length 15–400 characters", lambda c: 15 <= len(c["instruction"]) <= 400)
step("no meta-references", lambda c: not META_RE.search(c["instruction"] + " " + c["response"]))
step(f"response >= {MIN_RESPONSE_WORDS} words", lambda c: c["response_words"] >= MIN_RESPONSE_WORDS)
step(f"response <= {MAX_RESPONSE_SENTENCES} sentences", lambda c: c["sentences"] <= MAX_RESPONSE_SENTENCES)
step(f"no verbatim copy (< {MAX_COPIED_RUN} consecutive words from the passage)", lambda c: c["copied_run"] < MAX_COPIED_RUN)
for c in pairs:
    c["grounding"] = grounding(c["response"], c["_src"])
# 0.4 rather than 0.5: answers are now paraphrased ("in your own words"), so fewer of their words appear in the passage;
# service names, settings and error messages still have to come from it.
MIN_GROUNDING = 0.4
step(f"grounding >= {MIN_GROUNDING} (content words found in passage)", lambda c: c["grounding"] >= MIN_GROUNDING)
step("every number in the response occurs in the passage", lambda c: numbers_supported(c["response"], c["_src"]))

kept, seen_sets = [], []
for c in pairs:
    words = set(re.findall(r"[a-z0-9]+", c["instruction"].lower()))
    if any(len(words & s) / max(len(words | s), 1) >= 0.7 for s in seen_sets):
        continue
    seen_sets.append(words); kept.append(c)
pairs = kept
funnel.append(("instruction de-duplication (exact + Jaccard >= 0.7)", len(pairs)))

# Template cap: an instruction opening (first 3 words) may cover at most 20 % of the pairs. Over-represented openings
# keep their best-grounded pairs. This runs until no opening is above the cap.
template_before = Counter(template_key(c["instruction"]) for c in pairs)
while pairs:
    counts = Counter(template_key(c["instruction"]) for c in pairs)
    top, n_top = counts.most_common(1)[0]
    cap = max(1, int(MAX_TEMPLATE_SHARE * len(pairs)))
    if n_top <= cap or len(counts) < 1 / MAX_TEMPLATE_SHARE:      # < 5 distinct openings: cannot meet the cap, only flag it
        break
    same = sorted([c for c in pairs if template_key(c["instruction"]) == top], key=lambda c: -c["grounding"])
    drop = {id(c) for c in same[cap:]}
    pairs = [c for c in pairs if id(c) not in drop]
funnel.append((f"template cap (no instruction opening > {MAX_TEMPLATE_SHARE:.0%})", len(pairs)))

if SMOKE_TEST and len(pairs) < 12:
    # A 0.5B teacher often fails the filters; keep the smoke run going with unfiltered or placeholder pairs.
    pairs = [dict(c, grounding=0.0) for c in candidates if c["instruction"] and c["response"]]
    if len(pairs) < 12:
        pairs += [{"type": TYPES[i % 3], "instruction": f"How do I troubleshoot: {p['section'][-60:]}?",
                   "response": " ".join(p["text"].split()[:40]) + ".", "passage_id": p["passage_id"], "guide": p["guide"],
                   "source": p["guide"], "_src": p["text"], "grounding": 1.0, "response_words": 40, "sentences": 1, "copied_run": 40}
                  for i, p in enumerate(src_passages)]
    print(f"⚠ SMOKE_TEST: using {len(pairs)} unfiltered/placeholder pairs so the pipeline can be exercised")

funnel_df = pd.DataFrame(funnel, columns=["filter", "pairs remaining"])
funnel_df["removed"] = (-funnel_df["pairs remaining"].diff()).fillna(0).astype(int)
display(funnel_df)
print(f"Mean grounding score of kept pairs: {np.mean([c['grounding'] for c in pairs]):.2f}")
''')

code(r'''
# 80/20 split by source passage (no passage contributes to both sets)
pids = sorted({c["passage_id"] for c in pairs})
random.Random(SEED).shuffle(pids)
target, acc, train_pids = 0.8 * len(pairs), 0, set()
per_pid = Counter(c["passage_id"] for c in pairs)
for pid in pids:
    if acc >= target:
        break
    train_pids.add(pid); acc += per_pid[pid]
if len(train_pids) == len(pids) and len(pids) > 1:     # guarantee a non-empty eval split
    train_pids.discard(pids[-1])

records = [{"instruction": c["instruction"], "response": c["response"], "type": c["type"], "source": c["source"]} for c in pairs]
sft_train_records = [r for r, c in zip(records, pairs) if c["passage_id"] in train_pids]
sft_eval_records  = [r for r, c in zip(records, pairs) if c["passage_id"] not in train_pids]
random.Random(SEED).shuffle(sft_train_records); random.Random(SEED).shuffle(sft_eval_records)

with open(INSTR_PATH, "w", encoding="utf-8") as f:                                     # deliverable 3
    for r in sft_train_records + sft_eval_records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
for name, recs in [("sft_train.jsonl", sft_train_records), ("sft_eval.jsonl", sft_eval_records)]:
    with open(os.path.join(DATA_DIR, name), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

n_all = len(sft_train_records) + len(sft_eval_records)
RESULTS["B1: instruction pairs (train / eval)"] = f"{n_all} ({len(sft_train_records)} / {len(sft_eval_records)})"
print(f"instruction_dataset.jsonl: {n_all} pairs → {INSTR_PATH}")
print(f"Split by passage → train: {len(sft_train_records)} ({100 * len(sft_train_records) / n_all:.0f}%) | "
      f"eval: {len(sft_eval_records)} ({100 * len(sft_eval_records) / n_all:.0f}%) | passages train/eval: {len(train_pids)}/{len(pids) - len(train_pids)}")

cov = pd.Series([r["source"].split(" ")[0] for r in records]).value_counts()
fig, ax = plt.subplots(figsize=(9, 3.5)); cov.plot.bar(ax=ax, color="#2E75B6")
ax.set_title("Instruction pairs per AWS guide"); ax.set_ylabel("pairs"); fig.tight_layout(); savefig(fig, "b1_pairs_per_guide.png"); plt.show()

lens_df = pd.DataFrame({"instruction words": [len(r["instruction"].split()) for r in records],
                        "response words": [len(r["response"].split()) for r in records]})
display(lens_df.describe().round(1).T)
show_df(pd.DataFrame(sft_train_records[:5]))
''')

code(r'''
# ---- Guideline checks on the final dataset: question types per guide, templates (> 20 % flagged), repeated phrases, lengths
final_df = pd.DataFrame(pairs)
type_tab = pd.crosstab(final_df["guide"], final_df["type"], margins=True, margins_name="total")
print("Question types per source guide (every training guide should have all three types):")
display(type_tab)
print("Overall share:", (final_df["type"].value_counts(normalize=True) * 100).round(1).to_dict())

def template_table(texts, k, label):
    cnt = Counter(template_key(t, k) for t in texts)
    df = pd.DataFrame(cnt.most_common(8), columns=[label, "pairs"])
    df["share %"] = (100 * df["pairs"] / len(texts)).round(1)
    df["flag (> 20 %)"] = np.where(df["share %"] > 100 * MAX_TEMPLATE_SHARE, "⚠ FLAG", "ok")
    return df

print("\nInstruction templates before the cap (first 3 words):")
display(pd.DataFrame([(k, v, round(100 * v / sum(template_before.values()), 1)) for k, v in template_before.most_common(8)],
                     columns=["instruction opening", "pairs", "share %"]))
print("Instruction templates in the final dataset:")
display(template_table(final_df["instruction"], 3, "instruction opening (3 words)"))
display(template_table(final_df["instruction"], 2, "instruction opening (2 words)"))
print("Response templates in the final dataset:")
display(template_table(final_df["response"], 3, "response opening (3 words)"))

def top_phrases(texts, n=5, top=10):
    cnt = Counter()
    for t in texts:
        w = re.findall(r"[a-z0-9']+", t.lower())
        cnt.update({" ".join(w[i:i + n]) for i in range(len(w) - n + 1)})
    df = pd.DataFrame(cnt.most_common(top), columns=[f"{n}-word phrase", "pairs containing it"])
    df["share %"] = (100 * df["pairs containing it"] / len(texts)).round(1)
    return df
print("Most repeated 5-word phrases in responses (a phrase cycling through hundreds of pairs would show here):")
display(top_phrases(final_df["response"]))
display(final_df[["response_words", "sentences", "copied_run", "grounding"]].describe().round(2).T)
RESULTS["B1: question types (factual / procedural / comparative)"] = " / ".join(str(int((final_df.type == t).sum())) for t in TYPES)
RESULTS["B1: largest instruction template share"] = f"{template_table(final_df['instruction'], 3, 'x')['share %'].iloc[0]} %"
''')

md(r'''
### B1 — Spot-check of 15 random pairs
15 pairs drawn at random (seed 42) from the final dataset, shown with their automatic checks and the start of the source passage.
Each pair was read by the group against its passage: is the answer correct, is it in our own words (not lifted text), and is the
question type right? Our verdicts are in the table under the output.
''')

code(r'''
spot = random.Random(SEED).sample(pairs, min(15, len(pairs)))
spot_df = pd.DataFrame([{"#": i + 1, "type": c["type"], "instruction": c["instruction"], "response": c["response"],
                         "words": c["response_words"], "sentences": c["sentences"], "longest copied run": c["copied_run"],
                         "grounding": round(c["grounding"], 2), "source": c["source"],
                         "passage (start)": " ".join(c["_src"].split()[:60]) + " …"} for i, c in enumerate(spot)])
spot_df.drop(columns=["passage (start)"]).to_csv(os.path.join(DATA_DIR, "b1_spot_check.csv"), index=False)
show_df(spot_df)
print("Spot-check sample saved to", os.path.join(DATA_DIR, "b1_spot_check.csv"))
''')

md(r'''
**Spot-check verdicts (written by the group after reading each pair against its passage)**

| # | Correct? | Own words? | Type right? | Comment |
|---|---|---|---|---|
| 1 | [UPDATE AFTER RUN] | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |
| 6 | | | | |
| 7 | | | | |
| 8 | | | | |
| 9 | | | | |
| 10 | | | | |
| 11 | | | | |
| 12 | | | | |
| 13 | | | | |
| 14 | | | | |
| 15 | | | | |
''')

md(r'''
### B1 — Inferences & justification
* **Size — [UPDATE AFTER RUN: N pairs, train / eval counts].** Well above the 40–50 pair minimum. SFT teaches the *behaviour* (a short,
  grounded answer that stops), while the *knowledge* was injected by CPT.
* **Question types — [UPDATE AFTER RUN: factual / procedural / comparative counts, guides covered].**
* **Templates and repetition — [UPDATE AFTER RUN: largest instruction and response template share, repeated phrases].**
* **Funnel — [UPDATE AFTER RUN].** Which filter removed the most pairs and what that says about the 3B teacher.
* **Why these sources.** Taking passages only from *Troubleshoot…* sections (found through the PDF bookmarks, not by keyword counting)
  gives the teacher text that actually describes symptoms, causes and fixes.
* **Hallucination and copying control.** The grounding check removes answers that drift from the passage, the number check removes
  invented ports, sizes or versions, and the copied-run check removes answers lifted from the documentation.
* **Leak-free split.** Splitting by passage means the eval set measures generalisation to new troubleshooting content, not paraphrases of
  training pairs.
* **Format.** JSONL, one object per line, with the required `instruction` and `response` keys plus `type` and `source` (guide, pages,
  section) for traceability. The same file is reused in Assignment 2.
''')

# =====================================================================
md(r'''
## Part B2 — QLoRA Fine-Tuning with One Adapter Configuration [2 Marks]
* **Base for SFT = our CPT checkpoint**, loaded in **4-bit NF4** with **double quantisation** and **bf16 compute** (`bitsandbytes`).
* **Adapter B (Balanced): r = 16, α = 32, target q_proj + v_proj**, dropout 0.05 (`peft`). Adapter A (r = 8) risks under-fitting the three
  question types; Adapter C (r = 32 + o_proj) adds capacity a few-hundred-example dataset is unlikely to use and raises over-fitting risk; B keeps
  α/r = 2.
* **`SFTTrainer` (trl 0.12.1)** on text rendered with the model's **chat template** (ChatML), with **completion-only loss**
  (`DataCollatorForCompletionOnlyLM`) so only the assistant's answer is trained.
* Paged AdamW 8-bit (CS-3 slide 21), LR 2e-4 (usual for LoRA, same as Webinar 2), cosine schedule, 3 epochs; the adapter from the step
  with the lowest eval loss is kept (`load_best_model_at_end`).

**Chat-token initialisation (important for a *base* model).** The ChatML control tokens `<|im_start|>` and `<|im_end|>` were never trained
in the Qwen2.5 *base* checkpoints: their embedding rows are identical to the unused padding rows (checked in the next cell). With LoRA on
q/v only, the embeddings stay frozen, so the model could not learn to *end* its answer with `<|im_end|>`. Before training we therefore
initialise `<|im_end|>` with the embedding of `<|endoftext|>` (the end-of-document token the model already predicts well — both are stop
tokens at generation time) and `<|im_start|>` with the mean of the trained token embeddings. This is deterministic (computed from the
model's own weights), so re-loading the CPT checkpoint and re-applying it reproduces the exact model.
''')

code(r'''
from transformers import BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM

# The three configurations given in the assignment table; B chosen (justified in the markdown above).
ADAPTERS = {
    "A": dict(r=8,  lora_alpha=16, target_modules=["q_proj", "v_proj"]),            # low capacity
    "B": dict(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"]),            # balanced
    "C": dict(r=32, lora_alpha=32, target_modules=["q_proj", "v_proj", "o_proj"]),  # high capacity
}
CHOSEN_ADAPTER = "B"
ADAPTER_DIR = os.path.join(MODEL_DIR, f"qlora-adapter-{CHOSEN_ADAPTER}")

# CS-3 slides 21–22: NF4 (levels at normal quantiles), double quantisation of the scale constants, 16-bit compute.
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=AMP_DTYPE)
sft_tok, qmodel = labkit.load_model(CPT_DIR, quantization_config=bnb_config)
sft_tok.padding_side = "right"
footprint_4bit = qmodel.get_memory_footprint() / 2**30
bf16_size = sum(os.path.getsize(os.path.join(CPT_DIR, f)) for f in os.listdir(CPT_DIR) if f.endswith(".safetensors")) / 2**30
print(f"Memory footprint: 4-bit model {footprint_4bit:.2f} GiB vs bf16 checkpoint {bf16_size:.2f} GiB "
      f"({100 * footprint_4bit / bf16_size:.0f}%; embeddings and norms are not quantised)")
RESULTS["B2: 4-bit footprint vs bf16"] = f"{footprint_4bit:.2f} GiB vs {bf16_size:.2f} GiB"
''')

code(r'''
@torch.no_grad()
def chat_token_report(model, tok):
    emb = model.get_input_embeddings().weight
    unused_mean = emb[len(tok):].float().mean(0)
    rows = []
    for t in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]:
        v = emb[tok.convert_tokens_to_ids(t)].float()
        rows.append({"token": t, "norm": round(v.norm().item(), 4),
                     "cosine with unused padding rows": round(F.cosine_similarity(v, unused_mean, dim=0).item(), 4)})
    return pd.DataFrame(rows)

# Experiment (HTTP range-read of the checkpoints): in Qwen2.5-0.5B and -1.5B *base*, <|im_start|>/<|im_end|> rows have
# cosine +1.000 with the unused padding rows (never trained); in the -Instruct checkpoints they differ (cos ≈ 0.89–0.93).
@torch.no_grad()
def init_chat_tokens(model, tok):
    eot, ims, ime = (tok.convert_tokens_to_ids(t) for t in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    for weight in {id(m.weight): m.weight for m in [model.get_input_embeddings(), model.get_output_embeddings()]}.values():
        weight[ime] = weight[eot]
        weight[ims] = weight[:eot].float().mean(0).to(weight.dtype)

print("Before initialisation (base checkpoint values):"); display(chat_token_report(qmodel, sft_tok))
init_chat_tokens(qmodel, sft_tok)
print("After initialisation:"); display(chat_token_report(qmodel, sft_tok))
''')

code(r'''
qmodel = prepare_model_for_kbit_training(qmodel, use_gradient_checkpointing=True,
                                         gradient_checkpointing_kwargs={"use_reentrant": False})
lora_config = LoraConfig(**ADAPTERS[CHOSEN_ADAPTER], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
peft_model = get_peft_model(qmodel, lora_config)
trainable, total = peft_model.get_nb_trainable_parameters()
print(f"Trainable LoRA parameters: {trainable:,} of {total:,} ({100 * trainable / total:.3f}%)")
RESULTS["B2: trainable parameters"] = f"{trainable:,} ({100 * trainable / total:.3f}%)"
print(lora_config)

# Webinar 2 ("LoRA and QLoRA Demo") compared Full FT vs LoRA vs QLoRA by trainable share and memory.
# Same comparison for our 1.5B model; full-FT memory = bf16 weights + grads (2+2 bytes) + AdamW fp32 states (8 bytes) per parameter.
n_full = total_params            # unquantised parameter count from Step 3 (4-bit layers report packed, halved counts)
cmp = pd.DataFrame([
    {"method": "Full fine-tuning (bf16 + AdamW)", "trainable params": n_full, "trainable %": 100.0,
     "base weights GiB": n_full * 2 / 2**30, "grads + optimizer GiB": n_full * (2 + 8) / 2**30},
    {"method": f"LoRA, Adapter {CHOSEN_ADAPTER} on bf16 base", "trainable params": trainable, "trainable %": 100 * trainable / n_full,
     "base weights GiB": n_full * 2 / 2**30, "grads + optimizer GiB": trainable * (2 + 8) / 2**30},
    {"method": f"QLoRA, Adapter {CHOSEN_ADAPTER} on NF4 base (ours)", "trainable params": trainable, "trainable %": 100 * trainable / n_full,
     "base weights GiB": footprint_4bit, "grads + optimizer GiB": trainable * (2 + 2) / 2**30},   # paged 8-bit AdamW: 2 bytes/param
]).round(3)
display(cmp)
''')

code(r'''
def to_chat_text(ex):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ex["instruction"]},
            {"role": "assistant", "content": ex["response"]}]
    return {"text": sft_tok.apply_chat_template(msgs, tokenize=False)}

sft_train_ds = Dataset.from_list(sft_train_records).map(to_chat_text, remove_columns=["instruction", "response", "type", "source"])
sft_eval_ds  = Dataset.from_list(sft_eval_records).map(to_chat_text, remove_columns=["instruction", "response", "type", "source"])
print("Formatted training example (model chat template):\n")
print(sft_train_ds[0]["text"])

RESPONSE_TEMPLATE = sft_tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
collator = DataCollatorForCompletionOnlyLM(response_template=RESPONSE_TEMPLATE, tokenizer=sft_tok)

ex = collator([sft_tok(sft_train_ds[0]["text"])])
lab = ex["labels"][0]
print(f"\nTokens in example: {len(lab)} | tokens trained on (assistant answer + <|im_end|>): {(lab != -100).sum().item()}")
print("Label span decodes to:\n", sft_tok.decode(ex["input_ids"][0][lab != -100]))
''')

code(r'''
sft_args = SFTConfig(
    output_dir=labkit.training_dir("a1a_qlora"),
    # packing=False is required by the completion-only collator (trl 0.12.1 raises otherwise; checked in the source).
    dataset_text_field="text", max_seq_length=1024, packing=False,
    num_train_epochs=3, max_steps=10 if SMOKE_TEST else -1,
    per_device_train_batch_size=2 if SMOKE_TEST else 8, per_device_eval_batch_size=2 if SMOKE_TEST else 8,
    gradient_accumulation_steps=2,
    # 2e-4 is the usual LoRA LR (10× full fine-tuning LRs); max_grad_norm 0.3 and paged 8-bit AdamW follow the QLoRA
    # paper (CS-3 slide 21: paged optimizers avoid OOM spikes).
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.05, weight_decay=0.0, max_grad_norm=0.3,
    optim="paged_adamw_8bit", bf16=BF16, fp16=not BF16,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=5, eval_strategy="steps", eval_steps=20,
    # v3: with ~3x more data the run is ~3x longer, so keep the adapter from the step with the lowest eval loss
    # (adapter checkpoints are only ~10 MB each; at most 2 are kept on disk).
    save_strategy="steps", save_steps=20, save_total_limit=2,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    report_to="none", seed=SEED,
)
sft_cb = LossLoggingCallback()
sft_trainer = SFTTrainer(model=peft_model, args=sft_args, train_dataset=sft_train_ds, eval_dataset=sft_eval_ds,
                         processing_class=sft_tok, data_collator=collator, callbacks=[sft_cb])

pre_sft_eval = sft_trainer.evaluate()
print(f"Eval loss before SFT (CPT model + untrained adapter): {pre_sft_eval['eval_loss']:.4f}")

torch.cuda.reset_peak_memory_stats()
sft_out = sft_trainer.train()
sft_metrics = {**sft_out.metrics, "peak_gpu_mem_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
display(pd.DataFrame([sft_metrics]).T.rename(columns={0: "value"}))

peft_model.save_pretrained(ADAPTER_DIR)
sft_tok.save_pretrained(ADAPTER_DIR)
with open(os.path.join(DATA_DIR, "qlora_logs.json"), "w") as f:
    json.dump({"logs": sft_cb.logs, "metrics": sft_metrics, "pre_sft_eval_loss": pre_sft_eval["eval_loss"]}, f, indent=2)
print(f"✅ Adapter saved to {ADAPTER_DIR}:", sorted(os.listdir(ADAPTER_DIR)))
print("Note: re-apply init_chat_tokens() after loading the CPT checkpoint when re-using this adapter.")
''')

code(r'''
tr = [l for l in sft_cb.logs if "loss" in l]
ev = [l for l in sft_cb.logs if "eval_loss" in l]
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot([l["step"] for l in tr], [l["loss"] for l in tr], marker="o", ms=3, color="#2E75B6", label="train loss (assistant tokens)")
ax.plot([0] + [l["step"] for l in ev], [pre_sft_eval["eval_loss"]] + [l["eval_loss"] for l in ev], marker="s", color="#C00000", label="eval loss")
ax.set_title(f"QLoRA SFT — Adapter {CHOSEN_ADAPTER} (r={ADAPTERS[CHOSEN_ADAPTER]['r']}, α={ADAPTERS[CHOSEN_ADAPTER]['lora_alpha']})", fontweight="bold")
ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.grid(ls="--", alpha=0.5); ax.legend()
fig.tight_layout(); savefig(fig, "b2_qlora_loss_curve.png"); plt.show()
best = min(ev, key=lambda l: l["eval_loss"])
RESULTS["B2: SFT eval loss before -> after (best @ step)"] = f"{pre_sft_eval['eval_loss']:.3f} -> {ev[-1]['eval_loss']:.3f} ({best['eval_loss']:.3f} @ {best['step']})"
print(RESULTS["B2: SFT eval loss before -> after (best @ step)"])
''')

md(r'''
### B2 — Inferences
* **Parameter and memory efficiency.** Only the LoRA A/B matrices on q_proj/v_proj are trained (share printed above, well under 1 %); the
  frozen base is held in 4-bit. The printed footprint ratio is above 25 % because the embedding matrix and norms stay in 16-bit.
* **Learning dynamics — [UPDATE AFTER RUN].** What to look for: eval loss falling fastest in the first epoch (the model learns the answer
  *format* — a 2–3 sentence answer ending with `<|im_end|>`), then flattening; if the eval loss turns up while the train loss keeps falling,
  the last epoch over-fits (the best step is printed above).
* **Completion-only loss** puts all gradient signal on the answer (the decoded label span contains only the assistant reply and its end token).
* **Chat-token initialisation.** The table before/after shows the two control tokens moved from "identical to unused rows" to meaningful
  embeddings; the stop-rate metric in B3 checks that the model now ends its answers.
''')

# =====================================================================
md(r'''
## Part B3 — Evaluation Analysis [1 Mark]
The trained adapter is run on **the same 3 domain prompts** used in Steps 3 and 5. For comparison we show the base and CPT models
(completion style, from earlier steps), the CPT model with the adapter disabled but the same chat template, and CPT + QLoRA. Quantitative
support on the held-out instruction pairs: eval loss / perplexity of the answer tokens, ROUGE-L against the reference answers, share of
answers in the training format (≥ 30 words, ≤ 3 sentences), and **stop rate** (share of answers that end with a stop token instead of hitting the length limit).
''')

code(r'''
peft_model.config.use_cache = True
qlora_outputs, qlora_stopped = generate(peft_model, sft_tok, DOMAIN_PROMPTS, chat=True, max_new_tokens=300, return_stopped=True)
with peft_model.disable_adapter():
    cpt_chat_outputs, cpt_chat_stopped = generate(peft_model, sft_tok, DOMAIN_PROMPTS, chat=True, max_new_tokens=300, return_stopped=True)

with open(os.path.join(DATA_DIR, "baseline_outputs.json")) as f:
    baseline_outputs = json.load(f)
with open(os.path.join(DATA_DIR, "cpt_domain_outputs.json")) as f:
    cpt_domain_outputs = json.load(f)
b3 = pd.DataFrame({
    "prompt": DOMAIN_PROMPTS,
    "Base (Step 3)": [baseline_outputs[q] for q in DOMAIN_PROMPTS],
    "CPT (Step 5)": [cpt_domain_outputs[q] for q in DOMAIN_PROMPTS],
    "CPT, adapter off (chat)": cpt_chat_outputs,
    f"CPT + QLoRA Adapter {CHOSEN_ADAPTER}": qlora_outputs,
    "QLoRA answer stopped": qlora_stopped,
})
b3.to_json(os.path.join(DATA_DIR, "b3_domain_comparison.json"), orient="records", indent=2)
show_df(b3)
''')

code(r'''
def rouge_l(pred, ref):
    p, r = pred.lower().split(), ref.lower().split()
    if not p or not r:
        return 0.0
    dp = [0] * (len(r) + 1)
    for i in range(1, len(p) + 1):
        prev = 0
        for j in range(1, len(r) + 1):
            cur = dp[j]
            dp[j] = prev + 1 if p[i - 1] == r[j - 1] else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)

N_GEN_EVAL = min(4 if SMOKE_TEST else 40, len(sft_eval_records))
gen_eval = sft_eval_records[:N_GEN_EVAL]
qs, refs = [r["instruction"] for r in gen_eval], [r["response"] for r in gen_eval]

with_adapter, with_stop = generate(peft_model, sft_tok, qs, chat=True, max_new_tokens=300, return_stopped=True)
with peft_model.disable_adapter():
    without_adapter, without_stop = generate(peft_model, sft_tok, qs, chat=True, max_new_tokens=300, return_stopped=True)
    eval_off = sft_trainer.evaluate()
eval_on = sft_trainer.evaluate()

def format_ok(text):
    """Same format rule as the training data: at least 30 words and at most 3 sentences."""
    return len(text.split()) >= MIN_RESPONSE_WORDS and n_sentences(text) <= MAX_RESPONSE_SENTENCES

def metrics_row(name, ev_loss, preds, stops):
    return {"model": name, "eval loss (answer tokens)": ev_loss, "eval PPL": math.exp(ev_loss),
            "ROUGE-L vs reference": np.mean([rouge_l(p, r) for p, r in zip(preds, refs)]),
            "% answers in format (>= 30 words, <= 3 sentences)": 100 * np.mean([format_ok(p) for p in preds]),
            "stop rate %": 100 * np.mean(stops), "mean answer words": np.mean([len(p.split()) for p in preds])}

b3_metrics = pd.DataFrame([metrics_row("CPT (adapter disabled)", eval_off["eval_loss"], without_adapter, without_stop),
                           metrics_row(f"CPT + QLoRA Adapter {CHOSEN_ADAPTER}", eval_on["eval_loss"], with_adapter, with_stop)]).round(3)
display(b3_metrics)
b3_metrics.to_csv(os.path.join(DATA_DIR, "b3_metrics.csv"), index=False)
RESULTS["B3: ROUGE-L adapter off -> on"] = f"{b3_metrics.iloc[0]['ROUGE-L vs reference']:.3f} -> {b3_metrics.iloc[1]['ROUGE-L vs reference']:.3f}"
RESULTS["B3: stop rate adapter off -> on"] = f"{b3_metrics.iloc[0]['stop rate %']:.0f}% -> {b3_metrics.iloc[1]['stop rate %']:.0f}%"

show_df(pd.DataFrame({"instruction (held-out)": qs[:3], "reference": refs[:3],
                      "adapter off": without_adapter[:3], "QLoRA adapter": with_adapter[:3]}))
''')

md(r'''
### B3 — Decoding strategies on the fine-tuned model
Webinar 2 compared greedy, beam search, top-k and top-p sampling. The tables above use **greedy** decoding (deterministic, so the
base / CPT / QLoRA comparison changes only because of the weights). Below, the same 3 domain prompts are answered by the fine-tuned model
with the webinar's settings, to show how decoding changes a troubleshooting answer. Speculative decoding is left out: it needs a second,
smaller draft model with the same tokenizer and only changes speed, not the output distribution.
''')

code(r'''
DECODING = {
    "greedy":                         dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.1),
    "beam (4, no-repeat 3-gram)":     dict(do_sample=False, num_beams=4, length_penalty=1.0, no_repeat_ngram_size=3,
                                           temperature=None, top_p=None, top_k=None),
    "top-k (k=50, T=0.8)":            dict(do_sample=True, top_k=50, top_p=1.0, temperature=0.8),
    "top-p (p=0.9, T=0.8)":           dict(do_sample=True, top_p=0.9, top_k=0, temperature=0.8),
}

@torch.no_grad()
def answer_with(model, tok, prompt, kw, max_new_tokens=300):
    text = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(model.device)
    torch.manual_seed(SEED)
    t0 = time.time()
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        out = model.generate(**enc, max_new_tokens=max_new_tokens, eos_token_id=STOP_IDS, pad_token_id=tok.eos_token_id,
                             use_cache=True, **kw)
    new = out[0][enc["input_ids"].shape[1]:]
    dt = time.time() - t0
    return tok.decode(new, skip_special_tokens=True).strip(), len(new), len(new) / dt, any(t in STOP_IDS for t in new.tolist())

dec_rows = []
for q in DOMAIN_PROMPTS:
    for name, kw in DECODING.items():
        txt, n, tps, stop = answer_with(peft_model, sft_tok, q, kw)
        dec_rows.append({"prompt": q[:60] + "…", "decoding": name, "answer": txt, "new tokens": n,
                         "tokens/s": round(tps, 1), "stopped": stop, "format ok": format_ok(txt)})
dec_df = pd.DataFrame(dec_rows)
dec_df.to_json(os.path.join(DATA_DIR, "b3_decoding_comparison.json"), orient="records", indent=2)
display(dec_df.groupby("decoding")[["new tokens", "tokens/s"]].mean().round(1)
        .join(dec_df.groupby("decoding")[["stopped", "format ok"]].mean().mul(100).round(0).add_suffix(" %")))
show_df(dec_df[["prompt", "decoding", "answer"]])
''')

md(r'''
### B3 — Observations
**[UPDATE AFTER RUN — write these from the tables above; the structure is what the evaluator looks for.]**

1. **Base → CPT → CPT + QLoRA on the 3 prompts.** Describe, per prompt, whether each model (a) mentions the right AWS checks, (b) gives them as
   ordered steps, (c) stops cleanly. Typical pattern to confirm or refute: base = generic; CPT = right vocabulary but documentation-style
   continuation; CPT + QLoRA = short answer with the likely cause and the fix.
2. **Adapter off vs on (same chat template).** Isolates what the adapter added: use the eval loss/PPL, ROUGE-L, format share and stop rate.
2b. **Decoding.** Compare greedy / beam / top-k / top-p (table above): which gives the most specific, correct steps, which repeats or drifts,
   and the speed cost of beam search. For a troubleshooting assistant, deterministic decoding (greedy or beam) is usually preferred because
   the same question should get the same fix; sampling adds wording variety but also more invented details.
3. **Division of labour.** CPT supplied *knowledge* (Step 5 perplexity drop); QLoRA supplied *behaviour* (format, instruction following, stopping)
   while training well under 1 % of the parameters on a 4-bit base.
4. **Limitations.** A 1.5B model can still produce plausible but wrong details (console paths, option names) — answers should be grounded at
   inference time with retrieval over the same corpus (Assignment 2); ROUGE-L rewards wording overlap rather than correctness, so a small
   human-reviewed check of a few answers is the more reliable judge.
''')

# =====================================================================
md(r'''
---
## Results summary (copy these numbers into the inference cells)
''')

code(r'''
summary_md = "| Result | Value |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in RESULTS.items())
display(Markdown(summary_md))
with open(os.path.join(DATA_DIR, "results_summary.json"), "w") as f:
    json.dump(RESULTS, f, indent=2)
''')

md(r'''
## Deliverables check & housekeeping
''')

code(r'''
import shutil
deliverables = {
    "instruction_dataset.jsonl": INSTR_PATH,
    "domain_corpus/*.txt": CORPUS_DIR,
    "CPT checkpoint": CPT_DIR,
    "QLoRA adapter": ADAPTER_DIR,
    "figures": FIG_DIR,
}
for k, p in deliverables.items():
    if os.path.isdir(p):
        files = os.listdir(p)
        size = sum(os.path.getsize(os.path.join(p, f)) for f in files) / 2**20
        print(f"{k:<28} {len(files):>3} files  {size:8.1f} MB  {p}")
    else:
        print(f"{k:<28} {'':>3}        {os.path.getsize(p) / 2**20:8.2f} MB  {p}")

shutil.make_archive(os.path.join(PROJECT_DIR, "domain_corpus"), "zip", CORPUS_DIR)
print("\nZipped →", os.path.join(PROJECT_DIR, "domain_corpus.zip"))
labkit.disk_report()
''')

md(r'''
**Export to HTML (deliverable 2):** after the run is complete and the notebook is saved, in a JupyterLab terminal in this folder:

```bash
jupyter nbconvert --to html Assignment_1A_CPT_QLoRA_AWS_Troubleshooting.ipynb
```
(or *File → Save and Export Notebook As → HTML*).

**Disk hygiene (after downloading the deliverables):** `labkit.cleanup()` removes trainer output folders; `a1a_aws_troubleshooting/pdfs/`
(≈ 330 MB) and `raw_txt/` can be deleted.
''')

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python (LLM venv)", "language": "python", "name": "llm-venv"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:03d}"
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", OUT, "cells:", len(cells))
