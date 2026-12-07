# Bank account fraud explanation research prototype

This package supports the mini-dissertation's reproducible computational study. It uses the BAF Base dataset version 2 and a restricted ten-predictor setting. It studies explanation audit behaviour, not production banking decisions.

## Run the experiment

Use Python 3.12 and the versions recorded in requirements-lock.txt. Install the requirements in a virtual environment. Obtain Base.csv from the official dataset page at https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 and place it in the sibling data directory (../data/Base.csv). The expected SHA256 is 7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809.

Run `python run_research.py`. The script reads the frozen protocol, fits two models, selects thresholds using validation data, computes held-out predictions, establishes audit radii using a validation pilot and performs the paired audit. It writes actual measurements to results. No illustrative numbers are preloaded.

## Open the interface

After completing the experiment, run `streamlit run app.py`. The interface supports inspection of synthetic reference examples, scoring a correctly formatted CSV, displaying feature contributions and an observed-neighbour diagnostic. The results tab exposes the completed paired experiment.

## Reproduction boundaries

The primary result is conditional on a fixed forest, selected predictor set and BAF Base. Do not compare raw attribution-change magnitudes between models on different output scales. Audit-generated inputs have no asserted fraud labels. Coverage and matched-population membership are part of the results.

The official repository licence concerns code; the downloaded dataset has its own terms. The current Kaggle metadata lists CC BY-NC-SA 4.0 while the original datasheet states CC BY-NC-ND 4.0. This project uses the data locally for non-commercial academic analysis and does not distribute the source dataset. Preserve the dataset authors' attribution and check the applicable release terms before any redistribution.

Dataset citation: Jesus, S. et al. (2022), Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation, Advances in Neural Information Processing Systems 35. https://proceedings.neurips.cc/paper_files/paper/2022/hash/d9696563856bd350e4e7ac5e5812f23c-Abstract-Datasets_and_Benchmarks.html


## Exploratory robustness extension (6 November 2026)

After reproducing the original pipeline, run `python robustness_extension.py`. This requires the locally rebuilt prototype_bundle.joblib and the same Base.csv. The extension protocol was specified after the original findings were known, before the additional runs. It adds ten direction repetitions, two additional forest seeds, and nested reference-size checks. It preserves original result files and writes separately to results/extension. The first extension generated set is intentionally different from the original set; compare the three forests using the shared extension inputs. Seed ranges are descriptive, not confidence intervals. Reference expansion reports observed eligibility only.

All executed extension outputs and its protocol are included. The source dataset and reference-containing bundle remain excluded. No human evaluation, new dataset or new model family is claimed.
