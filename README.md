# Explanation Analysis

My Honours project at Eduvos is called

“Coverage and Neighbourhood Sensitivity of Explanations in Bank Account Fraud Detection”.

This project has Python logistic regression and random forest experiments and associated outputs, plus a Streamlit application that enables investigation of both model predictions and explanations.

## Explore further

### Research documents

- [Mini-dissertation](<Mini Dissertation.pdf>)
- [Research article](<ITRPA3-34 - Article - PS.2023.P4V6F9.pdf>)

### Code and results

- [Start-up and running instructions](START_HERE.md)
- [Project research details](research/README.md)
- [Experiment results](research/results)
- [Streamlit application code](research/app.py)

## Data and environment

Logistic regression and random forest experiments are conducted on BAF Base version 2 of the Bank Account Fraud Dataset Suite.

Whilst the original data is not provided, you can download it from the link below and then add the `Base.csv` file to the `data` directory.

[Bank Account Fraud Dataset - Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)

Install the project’s dependencies and run the experiments as detailed in `START_HERE.md`. Before the Streamlit application can be run, its required bundle must first be rebuilt on your local machine.

Please note that this is a research prototype and is not a live fraud detection application.
