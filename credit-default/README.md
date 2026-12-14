# Credit Lab

## Live Application

[🚀 Launch Credit Risk Assessment Dashboard](https://credit-risk-assessment-pavan.streamlit.app/)

A Streamlit demo of three independent machine learning tasks. Try the **Personal loan** example, then switch to **Larger medical loan** to see the default flag change. Open **Results** to compare earlier models with the selected models.

![Default risk screen with a fictional example](preview.png)

## What the models predict

| Task | Earlier model | Selected model | Test results |
| --- | --- | --- | --- |
| Loan default | Random Forest, 7 inputs | Weighted CatBoost, 10 inputs | Average precision rose from 0.7053 to 0.9061 on 6,484 loans |
| Credit score | Decision tree, 4 inputs | Ridge regression, 10 inputs | Mean absolute error fell from 41.96 to 20.80 points on 200 records |
| Loan approval label | MLP with SMOTE | Random Forest | Both classified 12 of 13 test cases correctly |

Each task has a separate dataset and a separate preprocessing pipeline. Changing one screen cannot affect another model's predictions. The app loads fitted pipelines on demand. It needs no training files or API keys.

- **Default risk** uses a loan grade and interest rate. At the development cutoff of 0.405, the model caught 1,174 of 1,418 defaults with 76.83% precision. Its score is uncalibrated.
- **Credit score** uses 10 inputs selected from 84. In five-fold validation, Ridge had a mean absolute error of 19.92 points and XGBoost had 20.34. XGBoost had a slightly lower test error of 20.73. The feature study reused the original test set. If the dataset ratios are unavailable, **Quick** uses four inputs and has a test error of 26.66 points.
- **Loan approval** simulates the recorded labels of a small dataset with 61 applications. The forest led in repeated validation. The sample includes demographic fields and cannot establish fair treatment or performance in real lending.

Use fictional examples only. The estimates have no official credit bureau standing. The app makes no lending decisions and does not store entries in a database.

## Run locally

From this folder, use Python 3.12 in an activated virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run streamlit_app.py
```

## Publish on Streamlit Community Cloud

1. Extract the archive. In the repository's `credit-default` folder, use **Add file → Upload files**. Drag in the contents of the extracted `credit-default` folder, including `src`, `models` and `tests`. Review any existing files before committing. The app entry point should be exactly `credit-default/streamlit_app.py`.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/), sign in and select **Create app**. Choose the option for an existing GitHub app.
3. Set the fields below. Select Python 3.12 under **Advanced settings**. Keep the dependencies beside the entry point.
4. Choose **Deploy**. After it starts, try the four views and copy the live app link into the project description.

| Setting | Value for this project |
| --- | --- |
| Repository | `pavanpani086/projects` |
| Branch | `main` |
| Main file path | `credit-default/streamlit_app.py` |
| Python | `3.12` |

If the app files are at the root of a different repository, use that repository and set the main file path to `streamlit_app.py`.

## Implementation

- `streamlit_app.py` and `theme.css` define the interface. `examples.py` provides fictional profiles.
- `inference.py` checks each packaged model's SHA-256 digest, validates inputs and applies the original classification cutoff or regression pipeline.
- `src/credit_models.py` supplies the transformations required by the four fitted pipelines in `models/`. Load only trusted model files.
- `results.py` holds aggregate metrics. `tests/test_demo.py` checks 12 examples, navigation, input validation, edits and resets.

This package contains only the inference demo and its supporting files. Keep the training datasets and individual test predictions outside the public app.
