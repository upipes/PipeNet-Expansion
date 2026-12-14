# Physics-Informed Knowledge-Guided Cross-Area Subsurface Diagnosis

This is the repository for "`<i>`Physics-Informed Knowledge-Guided Cross-Area Subsurface Diagnosis`</i>`" submission, which provides the implementation and prototype system.

Ground-penetrating radar (GPR) enables noninvasive inspection of urban road foundations and buried utility infrastructure. However, GPR B-scan imaging patterns do not depend solely on the buried target, but rather arise from electromagnetic waves interacting with both the target and local subsurface conditions, such as soil composition and water content. Variations in these physical properties alter wave velocity, attenuation, and scattering across areas, causing a diagnostic classifier trained in an original area to lose reliability when deployed in a new area.

Instead of repeatedly collecting and annotating GPR B-scans in every new area, we propose a **physics-informed knowledge-guided classifier adaptation framework** that synthesizes new-area classifier weights directly from the original-area classifier and readily accessible subsurface conditions, **without requiring labeled or unlabeled new-area GPR training samples prior to deployment**. The framework supports **closed-set**, **partial**, and **open-set** cross-area adaptation across heterogeneous inspection areas and diverse visual backbones.

<p align="center">
  <img src="figs/mission.png" />
</p>
<p align="center">
  <em>Overview of cross-area GPR subsurface diagnosis under different subsurface conditions.</em>
</p>
The repository contains three connected parts:

- **Implementation:** End-to-end code for automated physics-informed knowledge generation (`PKG`), iterative state refinement (`ISR`), causal transformation alignment (`CTA`), and baseline evaluations.
- **Real-World & Simulated Benchmarks:** Prepared `GPR-SD` and `GPR-Road` real-world datasets plus four `gprMax` FDTD simulated areas (`A1`–`A4`) and simulation reproduction scripts (`gprmax_repro/`). External real-world benchmarks `GPR-SAM` and `GPR-IRSUV` can be obtained from their original sources at [Res-SAM (Zenodo)](https://doi.org/10.5281/zenodo.17615326) and [GPR-IRSUV (Mendeley Data)](https://data.mendeley.com/datasets/ww7fd9t325/1), respectively.
- **Interactive Prototype System:** The **Cross-Area GPR Subsurface Diagnosis** system featuring an interactive **Overview** dashboard (adapted architecture inspection and attention-map comparison) synced with an end-to-end **Diagnosis Workspace** (`Semantic Generation`, `Model Training`, and `Testing & Comparison`).

## Repository Structure

```text
submission/
|-- baselines/                       # Baselines (comparison methods)
|-- dataset/                         # Prepared real-world GPR datasets and simulated data
|-- Feature-Generation-datasets/     # Feature generation resources
|-- LLM_desc_gen/                    # Knowledge generation
|-- LLM_query/                       # LLM query utilities or cached query outputs
|-- embeddings/                      # Encoded knowledge representations (.npy)
|-- system_backend/                  # Django backend for the prototype system
|-- system_frontend/                 # Vue frontend for the prototype system
|-- sql/                             # Table creation file in the database
|-- utility/                         # Data loading, metrics, and helper utilities
|-- dual_align.py                    # Alignment-related module
|-- main.py                          # Main training and evaluation entry point
|-- regressor.py                     # Classifier/regressor module
|-- feature_extraction.py            # Pretrained visual feature extraction for ResNet-50 and 9 additional backbones
`-- requirements.txt                 # Dependencies
```

## Quick Start

The code was developed with Python 3.8, PyTorch, Vue, and Django.

```bash
pip install -r requirements.txt
```

If CUDA is used, install the PyTorch build that matches your local CUDA driver. Most experiment commands assume GPU execution with `CUDA_VISIBLE_DEVICES=0`.

## Overall Framework

<p align="center">
  <img src="figs/framework.png" />
</p>
<p align="left">
  <em>
	Overview of the proposed framework, including Physics-informed Knowledge Generation (PKG),
    Iterative State Refinement (ISR), and Causal Transformation Alignment (CTA).
  </em>
</p>

## Detailed Prototype System

The **Cross-Area GPR Subsurface Diagnosis** prototype system provides a visual, end-to-end interface organized into two synchronized top-level views: **Overview** and **Diagnosis Workspace**.

The updated animation below demonstrates the complete five-step workflow directly in the interface:

(01) Dataset, Backbone & Method Selection → (02) Cross-Area Adaptation → (03) Adapted Architecture Inspection → (04) Attention Map & Defect Localization Comparison → (05) Synced Diagnosis Workspace.

<p align="center">  
    <img src="figs/system_demo.gif" width="100%" alt="Cross-Area GPR Subsurface Diagnosis System demo"></p>
<p align="center">  <em>Overview of the Cross-Area GPR Subsurface Diagnosis System.</em></p>

For a complete demonstration with narration and detailed interactions, please click the preview below (also available under `Releases` on the right).

https://github.com/user-attachments/assets/9c1686b8-1ac4-4aeb-a135-07e2dcff4b2b

### Walkthrough of System Capabilities

#### 1. Overview Dashboard (Steps 01–04)

- **Scenario, Backbone & Method Configuration (Step 01):** Switch across cross-area dataset pairs (e.g., `GPR-Road → GPR-SD`, `GPR-SD → GPR-Road`) or upload a custom `+ Test Set`; choose from supported backbones (e.g., DenseNet-121, ResNet-50) or import custom `+ Weights`; and select the adaptation method (`Ori-Only (Original Classifier)`, `Ours (Physics-Informed Adaptation)`, or baselines).
- **One-Click Adaptation & Evaluation (Step 02):** Trigger `Run Evaluation` or `Run Adaptation` to execute physics-informed weight synthesis while keeping the original feature extractor frozen.
- **Interactive Adapted Architecture & Layer Inspector (Step 03):** Inspect the frozen backbone stages, internal building-block structure (e.g., ResNet Bottleneck Residual Block / DenseNet Dense Block), the `PKG · ISR · CTA` classifier synthesis pipeline, and layer-level metadata confirming zero new-area training B-scans.
- **Cross-Area Attention Maps & Defect Localization (Step 04):** Compare the original classifier (`Ori-Only`) against our adapted model (`Ours`) across subsurface target categories (`Cavity`, `Crack`, `Loose`, `Pipeline`) using both **Side-by-Side** view and an interactive **Compare Slider**, with adjustable **Attention Map Opacity**, **Inspect Full View**, prediction confidences, and physical diagnostic annotations.

#### 2. Synced Diagnosis Workspace (Step 05)

Automatically synchronized with the active configuration (`Original → New · Backbone · Method`) and toggleable between **3-Column Panoramic** and **Step Tabs** layouts (backed by the database):

- **`SG` — Semantic Generation (Physics-Informed Knowledge Generation):**
  - Load or upload original-area and new-area subsurface/acquisition profiles (condition, road surface, antenna frequency range, and time window).
  - Select an LLM backend and generate multi-view class descriptions.
  - Inspect primary views, brief/detailed descriptions, semantic confidence scores, and expert annotations.
- **`MT` — Model Selection and Training:**
  - Manage supported original-area classifiers (pre-trained or fine-tuned across real-world and simulated areas).
  - Upload B-scan images to inspect **Feature Visualization** activation maps.
  - Configure and run **Model Training (Semantics + Classifier)** with selectable areas, backbones, LLMs, embedding models, optimizer, learning rate, batch size, and epochs.
- **`EV` — Model Testing and Comparison:**
  - Browse, search, load, view, retrain, or delete model testing records across methods (e.g., `Ours`, `Original Classifier`, `TPDS`, `DANN`).
  - Upload new-area B-scan samples for side-by-side **Model Comparison Visualization** (`New B-scan Image`, `Original Classifier Activation Map`, and `Ours Activation Map`).

---

## Frontend

The frontend is implemented with Vue and Element-ui.

```bash
cd system_frontend
npm install
npm run serve
```

The frontend calls the backend API under:

```text
http://127.0.0.1:8000/api
```

## Backend

The backend is implemented with Django and MySQL.

```bash
cd system_backend
python manage.py migrate
python manage.py runserver 8000
```

Default database settings are defined in:

```text
system_backend/gpr_backend/settings.py
```

Default MySQL configuration:

```text
ENGINE: django.db.backends.mysql
NAME:   gpr
USER:   root
PASS:   root
HOST:   localhost
PORT:   3306
```

Create the database before running migrations:

```sql
CREATE DATABASE gpr CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

Create an admin account if needed:

```bash
python manage.py createsuperuser
```

## Database Content

The system database stores:

- area definitions
- knowledge categories
- knowledge generation runs
- knowledge items
- expert annotations
- original classifier records
- model training/testing records

## Data Preparation

The prepared data are placed under `dataset/`. Before running experiments, make sure the dataset paths used by `main.py` and the utility files match the local directory layout. Specifically:

1. Modify the default values for "--dataroot" and "--rootpath" in `main.py` to specify the path to data and the directory for saving outputs, respectively.
2. Pre-extracted backbone features and SBERT knowledge embeddings for all four real-world datasets are already provided in `Feature-Generation-datasets/`, `LLM_query/`, and `embeddings/sbert/`. To regenerate knowledge descriptions via an OpenAI-compatible endpoint:

   ```bash
   export OPENAI_API_KEY="your_api_key"
   python -m LLM_desc_gen.cot_semantic_pipeline --model gpt-6-luna --backends sbert
   ```

The database stores knowledge generation runs and descriptions with domain, LLM name, expert-knowledge flag, category, primary view, brief descriptions, detailed descriptions, confidence, and generation time.

To extract visual features from raw B-scan image directories (`data/<dataset>/`):

```bash
python feature_extraction.py --datasets all --models all --amp
```

## Cross-Area Training

The main training and testing entry point is:

```bash
python main.py
```

The comparison methods include: Original Classifier, wDAE, SubReg, VGSE, ICIS, DANN, ADDA, TPDS, G2KD, Ours.

An example command for the proposed method is:

```bash
  python main.py --cuda --zstfrom Road --dataset SD \
      --image_embedding pretrained_resnet50 --class_embedding sbert --llm gpt-6-luna \
      --cos_sim_loss --include_unseen --strict_eval --manualSeed 0 1 2 3 4
```

After training, the backend records the method, original area, new area, backbone, knowledge generator, embedding model, optimizer, learning rate, batch size, epochs, overall accuracy, per-class accuracy, checkpoint path, and timestamps.

## Notes

- The training scripts are GPU-oriented. CPU execution may require removing `--cuda`.
- LLM-based generation requires API keys.
- Model checkpoint paths are stored in the database and reused by visualization endpoints.
- Per-class accuracy files are read from generated output folders when available; otherwise, stored database values are used.

## Submission Notice

This repository is associated with a manuscript currently under review. The code, system interface, demo video, experimental results, and related materials in this repository are provided for academic demonstration purposes only. They remain the intellectual property of the authors. Please do not reproduce, redistribute, commercially use, or publish any part of these materials without prior written permission from the authors. The manuscript and its associated materials may be updated after the review process is completed.
