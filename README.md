# KERAG reproduction

This repository reproduces **KERAG: Knowledge-Enhanced Retrieval-Augmented Generation for Advanced Question Answering**. It contains scripts for data preparation, model fine-tuning, and evaluation. The full model-based experiments require a GPU; a local CPU environment is suitable for setup and lightweight checks, but not for running the Llama/DPR inference pipeline.

## Choose how to run it

- **Local (CPU):** install the lightweight dependencies and check that the source compiles. This does not run the full experiments.
- **Google Colab (GPU):** recommended for running the Head2Tail baseline and the hybrid zero-shot evaluation. Colab provides the GPU needed by the model scripts.

## 1. Local setup and lightweight checks

Use Python 3.10 or newer and Git. From a terminal:

```bash
git clone https://github.com/sulav-pradhan/KERAG_reproduction.git
cd KERAG_reproduction

python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements-local.txt
python -m compileall -q src scripts
```

The local requirements are for lightweight development and checks. They do **not** install PyTorch, Transformers, or the GPU/model dependencies, so the model evaluation scripts will not run in this environment. To run model inference on your own machine, you need a supported NVIDIA GPU, a CUDA-compatible PyTorch installation, the model dependencies in `requirements-colab.txt`, the required datasets, and access to the gated Llama model. See the Colab steps below for the data and model prerequisites.

## 2. Run the GPU experiments in Google Colab

### A. Create a GPU runtime and mount Drive

1. Open [Google Colab](https://colab.research.google.com/), create a notebook, and select **Runtime → Change runtime type → GPU**.
2. Mount Google Drive and clone the repository into a folder named `KERAG`. The folder name matters for the baseline script, which currently uses the fixed path `/content/drive/MyDrive/KERAG`.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
%cd /content/drive/MyDrive
!git clone https://github.com/sulav-pradhan/KERAG_reproduction.git KERAG
%cd /content/drive/MyDrive/KERAG
```

If the folder already exists, update it instead of cloning again:

```bash
%cd /content/drive/MyDrive/KERAG
!git pull
```

### B. Install dependencies and verify the GPU

```bash
%cd /content/drive/MyDrive/KERAG
!pip install -q -r requirements-colab.txt
!nvidia-smi
```

The Llama model used by the Head2Tail script is gated on Hugging Face. Request access to `meta-llama/Meta-Llama-3-8B-Instruct`, then authenticate in Colab with a Hugging Face token that has access:

```python
from huggingface_hub import login
login()  # paste your Hugging Face access token when prompted
```

Do not put the token directly in a notebook cell or commit it to this repository.

### C. Add the data files

Download the project data and other required artifacts from the [shared Google Drive folder](https://drive.google.com/drive/folders/1wHteCQSVQ3MI0fBFWrM84NOCiFafrZhH?usp=sharing) and place them under the repository's `data/` directory, keeping the supplied directory structure intact. In particular, the Head2Tail baseline expects these files:

- `data/KERAG/data/Head2Tail/head_to_tail_dbpedia.json`
- `data/Head2Tail/dbpedia_entity.json`
- `data/Head2Tail/dbpedia_relation.json`
- `data/cache/3gram_db_entity.pkl`

Create the output/cache directories if they are not already included in the downloaded data:

```bash
!mkdir -p data/cache result/Head2Tail
```

### D. Generate the Head2Tail baseline and run the hybrid evaluation

Run the baseline first. It writes the `baseline-*-8b.jsonl` files consumed by the hybrid evaluation:

```bash
!python scripts/H2T-QA-colab.py --splits head torso tail --num_samples 375
```

Then run the hybrid zero-shot evaluation. `--resume` allows it to continue from existing output files after an interruption:

```bash
!python scripts/run_v2_hybrid_zs.py --splits head torso tail --resume
```

The evaluation results are written under `result/Head2Tail/`; the wiki retrieval cache is stored under `data/cache/`. Keep the notebook and data on Drive so the outputs persist when the Colab runtime disconnects. Check that Colab still has an active GPU after reconnecting, and rerun the dependency installation and Hugging Face login if the runtime was reset.

## Other experiments and notebooks

The repository also includes CRAG and QALD scripts, training scripts, and notebooks under `notebooks/`. These are separate workflows and may require additional datasets, pretrained checkpoints, API credentials, or specific branches/configuration. Follow the paths and prerequisites documented in the relevant script or notebook before running them; the Head2Tail commands above do not run those experiments.

## Dependency files

- `requirements-local.txt` — lightweight local development dependencies.
- `requirements-colab.txt` — model/inference dependencies used in Colab.
- `requirements.txt` — a large, platform-specific environment snapshot; it is not the recommended install command for the two workflows above.
