# LOGIC: LLM-Originated Guidance for Internal Cognitive Improvement of Small Language Models in Stance Detection

**Journal**: PeerJ Computer Science 10:e2585 (2024) · [DOI: 10.7717/peerj-cs.2585](https://doi.org/10.7717/peerj-cs.2585)  
**Type**: AI Application

## Authors

- **Woojin Lee\***  
  Department of Artificial Intelligence, Konkuk University, Seoul, Republic of Korea  

- **Jaewook Lee\***  
  Department of Artificial Intelligence, Konkuk University, Seoul, Republic of Korea  

- **Harksoo Kim†**  
  Department of Computer Science and Engineering, Konkuk University, Seoul, Republic of Korea  

\* Co-first authors  
† Corresponding author  

---

## Abstract

Stance detection is a critical task in natural language processing that determines an author's viewpoint toward a specific target, playing a pivotal role in social science research and a wide range of applications. Traditional approaches that rely on Wikipedia-sourced data to compensate for limited target knowledge in small language models (SLMs) often face inconsistencies in article quality and length due to the diverse pool of Wikipedia contributors.

To address these limitations, we leverage large language models (LLMs) pretrained on expansive datasets to generate accurate and contextually relevant target knowledge. By providing concise, real-world insights tailored to the stance detection task, our approach surpasses the constraints of Wikipedia-based information.

Despite their superior reasoning capabilities, LLMs are computationally intensive and challenging to deploy on smaller devices. To mitigate these drawbacks, we introduce a reasoning distillation methodology that transfers the reasoning capabilities of LLMs to more compact SLMs, improving efficiency while maintaining robust performance.

Our stance detection model, **LOGIC**, is built on BART and fine-tuned with auxiliary learning tasks, including reasoning distillation. By incorporating LLM-generated target knowledge into the inference process, LOGIC achieves state-of-the-art performance on the VAST dataset, outperforming advanced models such as GPT-3.5 Turbo and GPT-4 Turbo in stance detection tasks.

---

## Project Structure

All files used for the experiments are in the repository root:

### Data

#### `data/raw_data/`
- This subfolder contains the original VAST dataset from [this repository](https://github.com/emilyallaway/zero-shot-stance), divided into train, dev, and test splits:
  - `vast_dev.csv`
  - `vast_test.csv`
  - `vast_train.csv`

#### `data/`
- **Additional Datasets**: Includes custom datasets created for experimental purposes (e.g., LLM target knowledge, LLM reasoning).
- **LLM Target Knowledge Files**: 
  - `new_topic_chatgpt.json`
  - `new_topic_chatgpt.pkl`
  - `topic_str_chatgpt.json`
  - `topic_str_chatgpt.pkl`
  
  Among these, `new_topic_chatgpt.pkl` was primarily used for performance comparisons. We generated both JSON and PKL versions to test various data integration approaches. The JSON files are the original outputs, while the PKL files are converted versions to ensure compatibility with Wikipedia-based data. Both formats contain identical content.
- **Wikipedia Target Knowledge File**: 
  - `wiki_dict.pkl`  
    This PKL file follows the data format from the repository of the paper *"Infusing Knowledge from Wikipedia to Enhance Stance Detection"* ([GitHub link](https://github.com/zihaohe123/wiki-enhanced-stance-detection)) and was also used in the paper *"Zero-Shot and Few-Shot Stance Detection on Varied Topics via Conditional Generation"* ([GitHub link](https://github.com/wenhycs/ACL2023-Zero-Shot-and-Few-Shot-Stance-Detection-on-Varied-Topics-via-Conditional-Generation)).
- **LLM Reasoning File**: 
  - `VAST_reasoing_long_and_short.csv`  
    Contains LLM-generated reasoning for training. See the paper for details.
- For convenience, the `raw_data` files also reside in the `data` folder.

### Source Files

- **`dataset.py`**: Handles and processes the datasets.  
- **`main.py`**: Main script for running experiments on the VAST dataset.  
- **`models.py`**: Contains model definitions and related functions.  
- **`run.sh`**: Shell script for executing experiments on the VAST dataset.

---

## Setup

```bash
git clone https://github.com/10kH/LOGIC.git
cd LOGIC
pip install -r requirements.txt
```

Training logs metrics to [Weights & Biases](https://wandb.ai) through `Accelerator(log_with="wandb")`. Run `wandb login` first, or set `WANDB_MODE=offline` to keep the logs local.

## Reproducing the Experiments

1. **Check the arguments** in `main.py` (`parse_args`) and the variables at the top of `run.sh` (GPU, batch size, learning rate, seed, number of training samples).
2. **Run** `bash run.sh` from the repository root. The default configuration trains LOGIC with the LLM target knowledge (`--with_new_topic`), short and long reasoning distillation, unlikelihood training and topic prediction.
3. **Outputs**: logs are written to `logs/<run name>/`, and model checkpoints to `../save_dir/<run name>` (one level above the repository; change `OUTPUT_DIR` in `run.sh` to save elsewhere). Dev and test metrics are written to the log.

The commented block at the end of `run.sh` contains the configurations for the Wikipedia-knowledge comparison and the multi-seed runs.

### Not included in this release

- `few_shot_examples.py`, used only by the few-shot LLM baseline (`VastLLMDataset`). Training and evaluating LOGIC do not need it.
- The SemEval-2016 files referenced by `Sem16Dataset` (`data/target_knowledge_made_by_llm.pkl`, `data/wiki_dict(added_sem16t6).pkl`). The paper's experiments use VAST.

---

## Further Information

For more details on theoretical background, methodology, and experimental settings, please refer to the paper.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). It was developed by Woojin Lee and Jaewook Lee (equal contribution) at the NLP Lab of Konkuk University.

The VAST files under `data/` and `data/raw_data/` come from the [zero-shot-stance](https://github.com/emilyallaway/zero-shot-stance) repository, and `wiki_dict.pkl` follows the [wiki-enhanced-stance-detection](https://github.com/zihaohe123/wiki-enhanced-stance-detection) release; they remain subject to the terms of their original sources.

## Citation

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
