"""Aggregate test summaries. All customer-level records stay outside the demo."""

from html import escape

SUMMARY = {
    "default": (
        "Weighted CatBoost",
        [
            ("Test loans", "6,484"),
            ("Default recall", "82.79%"),
            ("Precision", "76.83%"),
            ("ROC-AUC", "0.9464"),
        ],
        "The cutoff prioritizes catching defaults. The raw model score is uncalibrated.",
    ),
    "score_reduced": (
        "Ridge regression",
        [
            ("Test customers", "200"),
            ("Input fields", "10"),
            ("Average error", "20.80 points"),
            ("R²", "0.8396"),
        ],
        "The ten-field model reduced average error by 1.17 score points compared with the 84-field version.",
    ),
    "score_compact": (
        "Compact Ridge",
        [
            ("Test customers", "200"),
            ("Input fields", "4"),
            ("Average error", "26.66 points"),
            ("R²", "0.7495"),
        ],
        "This option uses fewer inputs. Its average error was 5.86 points higher than the ten-field model.",
    ),
    "approval": (
        "Random Forest",
        [
            ("Test applicants", "13"),
            ("Correct labels", "12 of 13"),
            ("Test accuracy", "92.31%"),
            ("Balanced accuracy", "95.00%"),
        ],
        "Only 61 applications were available. One different test prediction changes accuracy by 7.69 percentage points.",
    ),
}

STUDIES = {
    "Default risk": (
        "Default detection on 6,484 loans",
        "We ranked candidates by five-fold average precision. Weighted CatBoost led with 0.8989. The cutoff of 0.405 was selected on development predictions to emphasize recall.",
        ["Model", "Inputs", "Cutoff", "Precision", "Recall", "Avg. precision"],
        [
            ["Logistic regression", 7, "0.500", "65.70%", "33.64%", "0.5605"],
            ["K-nearest neighbors", 7, "0.500", "62.90%", "40.06%", "0.5249"],
            ["Random Forest", 7, "0.500", "72.21%", "50.21%", "0.7053"],
            ["Logistic + SMOTENC", 7, "0.500", "41.55%", "72.99%", "0.5600"],
            ["Weighted CatBoost", 10, "0.500", "87.51%", "79.55%", "0.9061"],
            ["Weighted CatBoost", 10, "0.405", "76.83%", "82.79%", "0.9061"],
        ],
        "The chosen model caught 1,174 of 1,418 defaults. Lowering its cutoff from 0.500 to 0.405 caught 46 more defaults and added 193 false alarms. The model requires a loan grade and interest rate.",
    ),
    "Credit score": (
        "Score estimates on 200 customers",
        "We ranked models by validation mean absolute error (MAE). Lasso feature selection reduced the input count from 84 to 10. Ridge scored 19.92 validation points of error against 20.34 for XGBoost.",
        ["Model", "Inputs", "Test MAE", "Test RMSE", "Test R²"],
        [
            ["Decision tree", 4, "41.96", "55.60", "0.3607"],
            ["Compact Ridge", 4, "26.66", "34.80", "0.7495"],
            ["Full Ridge", 84, "21.97", "28.95", "0.8266"],
            ["XGBoost", 10, "20.73", "29.08", "0.8251"],
            ["Selected Ridge", 10, "20.80", "27.85", "0.8396"],
        ],
        "XGBoost had a 0.07-point advantage on test MAE. Ridge had lower validation error and test RMSE. The feature selection study reused the original test customers. A score estimate is specific to this dataset.",
    ),
    "Loan approval": (
        "Approval labels on 13 applications",
        "The forest led on balanced accuracy in four-fold validation repeated five times. Its validation score was 99.72%, compared with 95.97% for the network.",
        ["Model", "Correct", "Accuracy", "Balanced accuracy", "F1"],
        [
            ["MLP + SMOTE", "12 / 13", "92.31%", "95.00%", "0.9474"],
            ["Random Forest", "12 / 13", "92.31%", "95.00%", "0.9474"],
        ],
        "The two models tied on the test set. The 48 development rows had completely separate income and credit score ranges for approvals and denials. The tiny sample cannot establish real-world accuracy or demographic fairness.",
    ),
}


def benchmark(name):
    model, rows, note = SUMMARY[name]
    metrics = "".join(f'<div class="metric-row">{k}<b>{v}</b></div>' for k, v in rows)
    return f'<div class="method">Test results</div><div class="step-title">{model}</div>{metrics}<div class="subtle">{note}</div>'


def study_html(task):
    title, method, columns, rows, note = STUDIES[task]
    head = "".join(f"<th>{escape(str(x))}</th>" for x in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in rows
    )
    return f"""<div class="step-title">{title}</div><div class="subtle">{method}</div>
        <div class="table-wrap"><table class="study"><thead><tr>{head}</tr></thead>
        <tbody>{body}</tbody></table></div><div class="subtle">{note}</div>"""
