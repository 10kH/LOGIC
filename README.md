# LOGIC: LLM-Originated Guidance for Internal Cognitive Improvement of Small Language Models in Stance Detection

> **PeerJ Computer Science 10:e2585 (2024)** | Official Repository | [Paper (DOI: 10.7717/peerj-cs.2585)](https://doi.org/10.7717/peerj-cs.2585)

**Authors:** Woojin Lee<sup>1\*</sup>, Jaewook Lee<sup>1\*</sup>, Harksoo Kim<sup>2†</sup>  
\* *Co-first authors* | † *Corresponding author*

<sup>1</sup> Department of Artificial Intelligence, Konkuk University, Seoul, Republic of Korea  
<sup>2</sup> Department of Computer Science and Engineering, Konkuk University, Seoul, Republic of Korea

Stance detection determines an author's viewpoint toward a target. Small language models (SLMs) lack
knowledge about many targets, and the usual remedy, Wikipedia articles, varies in quality and length.
**LOGIC** instead uses large language models (LLMs) to generate concise, task-relevant target knowledge,
and distills the LLMs' reasoning into a compact model so that it can run without them.

LOGIC is built on BART and fine-tuned with auxiliary tasks, including reasoning distillation. With
LLM-generated target knowledge at inference time, it reaches state-of-the-art results on the VAST dataset
and outperforms GPT-3.5 Turbo and GPT-4 Turbo on the task.

## Scope of this repository

This repository holds the training and evaluation code for LOGIC on VAST and the data it uses, including the
LLM-generated target knowledge and reasoning.

Not included:

- `few_shot_examples.py`, used only by the few-shot LLM baseline (`VastLLMDataset`). Training and evaluating
  LOGIC do not need it.
- The SemEval-2016 files referenced by `Sem16Dataset` (`data/target_knowledge_made_by_llm.pkl`,
  `data/wiki_dict(added_sem16t6).pkl`). The paper's experiments use VAST.
- Model checkpoints.

## Layout

```text
LOGIC/
├── data/
│   ├── raw_data/                       # Original VAST splits (vast_train/dev/test.csv)
│   ├── vast_train.csv, vast_dev.csv, vast_test.csv   # Copies of raw_data used by default
│   ├── VAST_reasoing_long_and_short.csv            # LLM-generated reasoning for distillation
│   ├── new_topic_chatgpt.{json,pkl}    # LLM target knowledge used in the main results
│   ├── topic_str_chatgpt.{json,pkl}    # LLM target knowledge, alternative keying
│   └── wiki_dict.pkl                   # Wikipedia target knowledge (comparison)
├── main.py                # Training and evaluation entry point
├── models.py              # BART model with the auxiliary heads
├── dataset.py             # VAST datasets for each training objective
├── run.sh                 # Configurations used in the paper
├── requirements.txt
└── LICENSE                # MIT (code)
```

The JSON files are the original LLM outputs; the PKL files hold the same content in the format of the
Wikipedia knowledge file, which follows
[wiki-enhanced-stance-detection](https://github.com/zihaohe123/wiki-enhanced-stance-detection) (also used
by [*Zero-Shot and Few-Shot Stance Detection on Varied Topics via Conditional Generation*](https://github.com/wenhycs/ACL2023-Zero-Shot-and-Few-Shot-Stance-Detection-on-Varied-Topics-via-Conditional-Generation)).
`new_topic_chatgpt.pkl` is the file used for the main comparisons.

## Setup

```bash
git clone https://github.com/10kH/LOGIC.git
cd LOGIC
conda create -n logic python=3.11 -y
conda activate logic
pip install -r requirements.txt
```

Training logs metrics to [Weights & Biases](https://wandb.ai) through `Accelerator(log_with="wandb")`. Run
`wandb login` first, or set `WANDB_MODE=offline` to keep the logs local.

## Quick checks

These need no GPU or data download:

```bash
python -m compileall -q .
python -c "import dataset, models"
python main.py --help
```

## Training and evaluation

1. **Check the arguments** in `main.py` (`parse_args`) and the variables at the top of `run.sh` (GPU, batch
   size, learning rate, seed, number of training samples).
2. **Run** `bash run.sh` from the repository root. The default configuration trains LOGIC with the LLM
   target knowledge (`--with_new_topic`), short and long reasoning distillation, unlikelihood training and
   topic prediction.
3. **Outputs.** Logs, including the dev and test metrics, are written to `logs/<run name>/`; checkpoints go to
   `../save_dir/<run name>` (one level above the repository; change `OUTPUT_DIR` in `run.sh` to save
   elsewhere).

The commented block at the end of `run.sh` holds the configurations for the Wikipedia-knowledge comparison
and the multi-seed runs.

## License and citation

The code is released under the MIT License ([`LICENSE`](LICENSE)). It was developed by Woojin Lee and
Jaewook Lee (equal contribution) at the NLP Lab of Konkuk University. The VAST files come from
[zero-shot-stance](https://github.com/emilyallaway/zero-shot-stance) and `wiki_dict.pkl` follows the
wiki-enhanced-stance-detection release; they remain subject to the terms of their original sources.

```bibtex
@article{lee2024logic,
  title     = {{LOGIC}: {LLM}-originated guidance for internal cognitive improvement of small language models in stance detection},
  author    = {Lee, Woojin and Lee, Jaewook and Kim, Harksoo},
  journal   = {PeerJ Computer Science},
  volume    = {10},
  pages     = {e2585},
  year      = {2024},
  month     = dec,
  publisher = {PeerJ},
  doi       = {10.7717/peerj-cs.2585},
  url       = {https://doi.org/10.7717/peerj-cs.2585}
}
```
