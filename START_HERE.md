# Coverage and Neighbourhood Sensitivity of Explanations in Bank Account Fraud Detection

Kamogelo Galo | PS.2023.P4V6F9 | Eduvos | ITRPA4-34 Research Project

## Code inventory and execution order

From the extracted ZIP folder, use Python 3.12 with the versions in research/requirements-lock.txt. On Windows:

    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r research\requirements-lock.txt

For a full run, obtain BAF Base version 2 and place it at data/Base.csv. The acquisition link and expected SHA256 checksum are in research/README.md. Run in a fresh extracted copy because the scripts write results back to research/results/.

| Script in research/ | Purpose |
|---|---|
| run_research.py | Fit and evaluate the logistic and forest models, run the primary explanation audit and build the local prototype bundle. |
| summarise.py | Summarise the saved results and generate the research figures. |
| month_analysis.py | Compute monthly held-out prediction results. |
| revision_analysis.py | Verify saved metrics and calculate supplementary sensitivity checks. |
| robustness_extension.py | Repeat generated directions and forest seeds and vary the observed reference size. |
| appendix_i_matching.py | Reproduce Appendix I and the corresponding article sensitivity table using the two included audit CSVs. |
| app.py | Run the Streamlit score-and-explain interface. |
| test_interface.py | Check the interface loads and performs the first score-and-explain action. |

Run each analysis script with the virtual environment's Python, for example:

    .venv\Scripts\python.exe research\run_research.py

Launch the interface after the primary pipeline has rebuilt its reference-containing bundle:

    .venv\Scripts\python.exe -m streamlit run research\app.py

## Check Appendix I directly

    .venv\Scripts\python.exe research\appendix_i_matching.py

This check needs only NumPy, pandas and the included audit exports. It verifies the original five-pair contrasts and writes results/appendix_i_matching.csv inside research/. An empty mean indicates that no application qualified. The original analysis protocols and earlier robustness outputs are preserved alongside this later exploratory check.

The full dataset and the bundle containing reference rows are obtained or rebuilt locally. The archive includes source code, configuration, fitted model files and saved experimental evidence. PACKAGE_SHA256.json records file hashes for this submission.
