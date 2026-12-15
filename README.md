# CIFAR-10 image classification under noisy conditions

**Applied Deep Learning · Assignment 2 · Bring Your Own Method · e12603306**

This repository contains my PyTorch implementation of a small convolutional neural network (CNN), a HOG + linear SVM baseline and a controlled experiment on curriculum learning. I compare three ways of continuing training on CIFAR-10 and evaluate the classifiers on clean images and five types of corruption from CIFAR-10-C.

**What I found.** Training with noisy and blurred images improved accuracy on those corruptions by about nine percentage points. Starting with mild corruptions helped most at the highest severity, but gave no overall advantage over random ordering.

**[Read the final report (PDF)](Assignment_2/report.pdf)** · [Browse the notebooks](Assignment_2/) · [View the results](#results) · [Run the experiments](#getting-started) · [Run the tests](#testing)

## Repository structure

| Path | Contents |
|---|---|
| [Assignment_1/README.md](Assignment_1/README.md) | Original proposal, research questions and work plan |
| [Assignment_2/](Assignment_2/) | Executed notebooks 01–09 and the [LaTeX source](Assignment_2/report.tex) for the report |
| [Assignment_2/assignment2_results/](Assignment_2/assignment2_results/) | Full-resolution figures, CSV tables, training histories and experiment settings |
| [results/seed42_original/](results/seed42_original/) | Plots and tables from the original seed 42 comparison |
| [src/robustness/](src/robustness/) | CNN, preprocessing, corruption schedules, training, inference, metrics and plotting |
| [tests/](tests/) | Unit tests and small CPU training runs |
| [tools/sync_notebooks.py](tools/sync_notebooks.py) | Keeps the Python modules embedded in notebooks 06–09 in sync with the source files |
| [.github/workflows/tests.yml](.github/workflows/tests.yml) | Dependency, formatting, notebook and test checks on pushes and pull requests |

## Getting started

The executed notebooks and [exported results](Assignment_2/assignment2_results/) can be read directly on GitHub. No installation, model downloads or access to my Google Drive are needed to inspect them.

### Reproduce the experiments in Google Colab

1. Open [Google Colab](https://colab.research.google.com/), upload notebook 01 and run all cells. Allow Colab to mount your Drive. The notebooks use `MyDrive/image-classification-robustness/`. Start with an empty project folder and keep it across sessions.
2. Run the notebooks in the order below. Use a GPU for CNN training. The notebooks fetch [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) and [CIFAR-10-C](https://doi.org/10.5281/zenodo.2535967) automatically. The latter archive is about 2.9 GB and may need to be downloaded again in a new runtime.
3. To resume an interrupted run, reopen the same notebook with the same settings. The training code saves completed epochs. The last cell in each of notebooks 06–09 updates `assignment2_results.zip` in the project folder.

| Notebook | Output | Runtime |
|---|---|---|
| [01 · Data preparation](Assignment_2/01_cifar10_setup_eda.ipynb) | Fixed 45,000/5,000 split, RGB statistics and sample images | CPU |
| [02 · Clean CNN](Assignment_2/02_cifar10_clean_training.ipynb) | Shared checkpoint selected by validation loss | GPU required |
| [03 · Continued training](Assignment_2/03_cifar10_continued_training.ipynb) | Clean, random and progressive branches | GPU required |
| [04 · HOG + SVM](Assignment_2/04_cifar10_hog_svm.ipynb) | Regularisation search and fitted classifier | CPU |
| [05 · Test evaluation](Assignment_2/05_cifar10_final_evaluation.ipynb) | Clean, Gaussian noise and blur results for all five classifiers | CPU or GPU |
| [06 · Unseen corruptions](Assignment_2/06_unseen_corruptions.ipynb) | Fog, JPEG compression and pixelation results | CPU or GPU |
| [07 · Seed replication](Assignment_2/07_seed_replication.ipynb) | Two new training runs and comparisons across three seeds | GPU recommended |
| [08 · Training duration](Assignment_2/08_continuation_duration.ipynb) | Validation comparison of 5, 10 and 15 epochs | GPU recommended |
| [09 · Additional validation experiments](Assignment_2/09_optional_validation.ipynb) | Reverse curriculum, mixed training, weight decay, cosine learning rate, HOG cell size and CNN width | GPU recommended |

Notebook 08 can run directly after 03. Notebook 09 uses the split, CNN checkpoints and HOG results from 01–04. I ran all three parts of 09 with `RUN_VARIANTS`, `RUN_HOG` and `RUN_WIDER_CNN` enabled.

I used Python 3.13.18, PyTorch 2.14.1 and torchvision 0.29.1 in Colab. I used the same scikit-learn and scikit-image versions for the HOG + SVM experiments in notebooks 04–06 and 09. If the Colab versions differ, run `%pip install scikit-learn==1.6.1 scikit-image==0.25.2` in a separate cell and restart the session before importing them.

### Local installation

Use Python 3.12 for the same environment as the CPU tests. From the repository root, run `python -m venv .venv`, then activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux or macOS.

Choose one requirements file. The development file includes the [runtime requirements](requirements.txt).

| Purpose | Install command |
|---|---|
| Run the Python code and notebook kernel | `python -m pip install -r requirements.txt` |
| Develop, validate notebooks and run tests | `python -m pip install -r requirements-dev.txt` |

For CPU-only PyTorch on Windows or Linux, run the following **before** the install command above. For CUDA, install the corresponding GPU builds of the same two packages first.

```bash
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

Notebooks 01–05 use Colab and Drive directly. To run 06–09 locally, select the virtual environment as the kernel in a Jupyter client and set `CIFAR_PROJECT` to the folder containing the earlier outputs. Training data, checkpoints and per-image predictions stay outside Git. The notebooks generate these files during a fresh run. The exported summaries alone cannot restore the models.

## Testing

Install [requirements-dev.txt](requirements-dev.txt) to get the runtime dependencies plus **pytest** for testing, **Ruff** for linting and formatting, and **nbformat** for reading and validating notebooks.

```bash
python -m pip check
python -m pytest -q
ruff check .
ruff format --check .
python tools/sync_notebooks.py --check
```

The tests use synthetic images and run on CPU without downloading the datasets. They check preprocessing, matched corruption exposure, metric calculations, checkpoint recovery and inference. To run only the [training tests](tests/test_training.py), use `python -m pytest -q -m training`.

After editing the shared modules, run `python tools/sync_notebooks.py` to refresh the copies in notebooks 06–09. The `--check` option verifies that the copies match without changing them.

## Results

I measured **classification error** as the fraction of misclassified images, equal to one minus accuracy. My initial target was at most **40% clean validation error**. The clean CNN reached **25.32%** with seed 42, 25.42% with seed 123 and 24.98% with seed 456.

### Official test results

On the clean test set, the seed 42 CNN achieved **74.15% accuracy** compared with **55.35%** for HOG + SVM.

For each seed I continued training three copies of the same CNN for 15 epochs. B and C received exactly the same corrupted views in different orders. The table shows mean **test accuracy** across the three training seeds.

| Model | Clean | Gaussian noise and blur | Fog, JPEG and pixelation |
|---|---:|---:|---:|
| Shared CNN before continuation | 74.43% | 62.37% | 68.00% |
| A · Additional clean training | **75.56%** | 63.26% | 69.04% |
| B · Random severity | 74.81% | **72.45%** | **70.82%** |
| C · Progressive severity | 73.13% | 72.38% | 70.07% |

Random augmentation improved accuracy over A by **9.19 percentage points** on noise and blur. Progressive training performed better than random training at the strongest severity of both corruptions in every run, but the advantage disappeared when I averaged all five levels. On the three unseen corruption types, most of the improvement came from fog.

[Final report](Assignment_2/report.pdf) · [Five classifiers](Assignment_2/assignment2_results/results/06_unseen/metrics.csv) · [Per-seed results](Assignment_2/assignment2_results/results/07_replication/metrics_by_seed.csv) · [Paired comparisons](Assignment_2/assignment2_results/results/07_replication/paired_by_seed.csv)

### Validation experiments

I used seed 42 and the same 5,000 validation images for notebooks 08 and 09. The corrupted versions contain Gaussian noise or blur. I kept the original test comparison unchanged.

In the [duration study](Assignment_2/assignment2_results/results/08_duration/validation_endpoints.csv), I selected the five-epoch progressive schedule. It reached 72.96% corrupted validation accuracy while losing 1.60 percentage points of clean accuracy against the five-epoch clean control, within my two-point limit.

In [notebook 09](Assignment_2/09_optional_validation.ipynb) I kept the continuation length at 15 epochs. Reversing the curriculum recovered 2.10 percentage points of clean accuracy relative to C, at a cost of 1.16 points on corrupted images.

| CNN training strategy | Clean validation | Corrupted validation |
|---|---:|---:|
| C · Progressive severity | 73.10% | 72.70% |
| Reverse severity order | 75.20% | 71.54% |
| B · Random severity | 74.76% | 72.64% |
| B with a 50% chance of using each clean image | 74.74% | 71.98% |
| B with weight decay | 74.54% | 72.58% |
| B with cosine learning rate | 75.50% | 73.20% |
| Wider CNN with B | 76.14% | 74.32% |

With the original CNN, only the cosine learning rate improved both scores over B. The wider CNN scored highest, although it was already ahead on clean images before augmentation. For HOG + SVM, the original 4×4 cells with `C = 0.1` remained the best choice, with 55.30% clean validation accuracy compared with 52.76% for the best 8×8 configuration.

[All training variants](Assignment_2/assignment2_results/results/09_optional/variants.csv) · [Learning curves](Assignment_2/assignment2_results/results/09_optional/learning_curves.png) · [CNN width](Assignment_2/assignment2_results/results/09_optional/widths.csv) · [HOG + SVM](Assignment_2/assignment2_results/results/09_optional/hog_candidates.csv)

The [LaTeX source](Assignment_2/report.tex) uses the exported figures in this repository. To rebuild the PDF, run `tectonic Assignment_2/report.tex` from the repository root with Tectonic installed.

## Changes from Assignment 1

I added the shared CNN as a fifth reference model and matched the corruption exposure for B and C. I focused training on Gaussian noise and blur, left out occlusion and reserved three other corruption types for testing. Using Colab allowed me to train on the full split, repeat the CNN experiments and compare shorter schedules. I also tested the reverse curriculum, changes to the optimiser and a wider CNN. I extended the original SVM search to include two HOG cell sizes. The interactive application and presentation are planned for Assignment 3.

## Time spent

The hours below cover active work and exclude unattended computation. The [original 53-hour plan](Assignment_1/README.md#8-work-breakdown-and-time-estimates) included 4 hours for the application and 3 for the presentation. I deferred those tasks and added 2 planned hours for repository documentation. The [final report](Assignment_2/report.pdf) covers the experiments and analysis. The README covers setup, usage and the project summary.

| Task | Planned hours | Actual hours |
|---|---:|---:|
| Literature review and planning | 3 | 2 |
| Dataset preparation | 3 | 3 |
| Traditional baseline | 5 | 5.5 |
| CNN implementation | 5 | 4.5 |
| Initial CNN training | 4 | 3 |
| Corruption pipeline | 4 | 5 |
| Fine-tuning experiments | 9 | 10.5 |
| Evaluation and comparison | 6 | 7.5 |
| Final report | 5 | 4 |
| Repository cleanup | 2 | 2 |
| Documentation (README.md) | 2 | 2 |
| **Total for Assignment 2** | **48** | **49** |
