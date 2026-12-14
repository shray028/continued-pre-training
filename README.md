# Teaching a small LLM AWS: continued pretraining + QLoRA

An experiment from the *LLM for GenAI* course (M.Tech AIML, BITS Pilani WILP, Assignment 1A, group project).
We take **Qwen2.5-1.5B (base)**, keep pretraining it on 14 official AWS user guides, and then teach it to answer
support tickets with a small QLoRA adapter. Everything ran on one L40S GPU in the course lab.

```
14 AWS PDF guides -> layout-aware extraction -> cleaning + dedup -> 9.26 M domain tokens (+5 % general text replay)
   -> continued pretraining (CPT), full weights, 1 epoch, 265 steps, ~22 min
"Troubleshoot..." sections -> teacher LLM -> 1,671 Q&A pairs -> QLoRA SFT (4-bit, 0.14 % of weights trained)
```

## The question we kept asking

> *My Lambda function times out when it tries to reach the internet after I connected it to a VPC. How do I fix it?*

The documented fix (AWS Lambda Developer Guide): attach the function to private subnets whose route table sends
`0.0.0.0/0` to a NAT gateway in a public subnet. Connecting a function to a public subnet does not give it internet access.

| Model | Answer (greedy decoding, trimmed) |
|---|---|
| **Base Qwen2.5-1.5B** | "You can use an Elastic IP address (EIP) to connect your Lambda function to the internet… Select the instance that you want to attach the EIP to… Add a new environment variable with the name `AWS_EIP_ADDRESS`…" (invented procedure, wrong) |
| **After CPT** | "…check that you have enabled internet access for your VPC and security group rules allow outbound traffic on port 80 or 443… see *Configure internet access in a virtual private cloud (VPC)* in the Amazon Virtual Private Cloud User Guide." Then it keeps writing a new "Problem / Solution" block about 502 errors. |
| **After CPT + QLoRA** | "To resolve this issue, ensure that your Lambda function has the necessary permissions to access the internet through its security group rules or by using NAT gateways if applicable. Additionally, verify that the VPC settings allow outbound traffic from the function's subnet to the internet." (stops) |

CPT fixed the **knowledge** (no more invented Elastic IP steps, the right AWS concepts and docs), but the model still
behaves like a document that keeps going. The SFT step fixed the **behaviour** (short answer, stops). All three
prompts and outputs: [`results/domain_prompts_base_vs_cpt_vs_qlora.json`](results/domain_prompts_base_vs_cpt_vs_qlora.json).

## Results

| Metric | Base | After CPT |
|---|---|---|
| Perplexity, held-out AWS docs (913 K tokens) | 5.125 | **4.037** (−21.2 %) |
| Perplexity, unseen guide never trained on (Direct Connect) | 5.100 | **4.313** (−15.4 %) |
| Perplexity, WikiText-2 (general English, forgetting check) | 9.250 | 8.695 (−6.0 %, no forgetting) |
| General-knowledge prompts kept correct | 5 / 5 | 5 / 5 |

| Metric (333 held-out Q&A pairs) | CPT, adapter off | CPT + QLoRA |
|---|---|---|
| Answer-token eval loss | 2.158 | **1.443** |
| ROUGE-L vs reference | 0.067 | **0.309** |
| Answers that stop on their own | 0 % | **100 %** |
| Mean answer length (words) | 215 | 40 |

Full table: [`results/results_summary.md`](results/results_summary.md).

![CPT loss curve](figures/step4_cpt_loss_curve.png)

![Perplexity before and after CPT](figures/step5_perplexity.png)

## How LLM training happens in phases (and why it is different from classic ML)

Classic ML trains **one model for one task**: collect labelled data for that task, pick a loss for it, train once
from random weights, done. A new task means a new dataset and a new model.

An LLM is trained in **stages that stack on top of each other**, and each stage starts from the weights of the one before:

1. **Pretraining.** Next-token prediction on trillions of tokens of general text. No labels: the text is its own label. This gives language and world knowledge. (Qwen2.5 was pretrained on 18 T tokens.)
2. **Continued pretraining (CPT).** Same next-token objective, now on domain text (here: 9 M tokens of AWS docs). Adds domain knowledge. Risk: catastrophic forgetting, handled with a low LR (2e-5), warm-up + cosine decay, one epoch and 5 % replay of general text.
3. **Supervised fine-tuning (SFT / instruction tuning).** Prompt and response pairs. Teaches the model to answer instead of continuing a document. Here done with QLoRA: base frozen in 4-bit NF4, only 2.2 M LoRA weights trained.
4. **Preference alignment (RLHF / DPO).** Not done here. Teaches which of two answers people prefer.

The loss in stages 1 and 2 is the same; what changes is **the data**. That is the main shift from classic ML: in LLMs the data recipe of each phase does most of the work.

## Setup used

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B` (base), 1.54 B parameters, all trained during CPT |
| CPT | 1 epoch, 265 steps, 32,768 tokens/step (2 × 8 accumulation × 2048), AdamW, LR 2e-5 cosine, 5 % warm-up, bf16, gradient checkpointing, 36 GiB peak GPU memory, 21.6 min |
| SFT data | 1,671 Q&A pairs (1,338 train / 333 eval) generated by `Qwen2.5-3B-Instruct` from the docs' "Troubleshoot…" sections, filtered |
| QLoRA | NF4 + double quantisation, r = 16, α = 32, `q_proj` + `v_proj`, 3 epochs |
| Hardware | 1 × NVIDIA L40S (48 GB), Kubeflow notebook |

## Repository layout

| Path | What it is |
|---|---|
| [`Final_Submission/Assignment_1A_Group99_CPT_QLoRA_AWS_Troubleshooting.ipynb`](Final_Submission/Assignment_1A_Group99_CPT_QLoRA_AWS_Troubleshooting.ipynb) | The full pipeline (extraction, cleaning, tokenisation, CPT, perplexity/forgetting eval, Q&A generation, QLoRA SFT, evaluation), with all outputs from the lab run |
| [`scripts/build_nb_v4.py`](scripts/build_nb_v4.py) | Generates the notebook above from Python source |
| [`scripts/run_a1a_v4.sh`](scripts/run_a1a_v4.sh) | Lab run script: downloads the models, then executes the notebook headless with papermill |
| [`results/domain_prompts_base_vs_cpt_vs_qlora.json`](results/domain_prompts_base_vs_cpt_vs_qlora.json) | The three AWS support prompts with base, CPT, CPT (adapter off) and CPT + QLoRA answers |
| [`results/results_summary.md`](results/results_summary.md) | Every headline number from the run |
| [`figures/`](figures/) | Cleaning impact, document lengths, CPT loss curve, perplexity, Q&A pairs per guide, QLoRA loss curve |
| [`data/instruction_dataset.jsonl`](data/instruction_dataset.jsonl) | The 1,671 generated instruction/response pairs |
| [`requirements.txt`](requirements.txt) | Pinned library versions used in the lab |

Model weights (about 3 GB) are not in the repo.

## Run it

Needs a GPU with about 40 GB for full-parameter CPT of the 1.5B model; the notebook downloads the AWS PDFs from docs.aws.amazon.com.

```bash
pip install -r requirements.txt
python scripts/build_nb_v4.py          # writes scripts/Assignment_1A_CPT_QLoRA_AWS_Troubleshooting_v4.ipynb (no outputs)
jupyter lab                            # run it top to bottom
```

The notebook's first cell calls `labkit.setup()`, the course lab's bootstrap helper (sets `HF_HOME`, device and dtype).
It is course material and not included here; outside the lab, replace that cell with your own `HF_HOME` / device setup.
`scripts/run_a1a_v4.sh` shows the headless papermill run used in the lab (paths are the lab's `/home/jovyan/data`).

## References

* Gururangan et al., *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*, ACL 2020. https://doi.org/10.18653/v1/2020.acl-main.740
* Ibrahim et al., *Simple and Scalable Strategies to Continually Pre-train Large Language Models*, 2024. https://doi.org/10.48550/arXiv.2403.08763
* Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023. https://doi.org/10.48550/arXiv.2305.14314
* Ouyang et al., *Training language models to follow instructions with human feedback*, 2022. https://doi.org/10.48550/arXiv.2203.02155
* Qwen Team, *Qwen2.5 Technical Report*, 2024. https://doi.org/10.48550/arXiv.2412.15115
* AWS Lambda Developer Guide, *Enable internet access for VPC-connected Lambda functions*. https://docs.aws.amazon.com/lambda/latest/dg/configuration-vpc-internet.html
