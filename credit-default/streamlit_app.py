"""Credit Lab | Streamlit demonstration of three independent fitted pipelines."""

import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import streamlit as st

from examples import EDUCATION, HOMES, OCCUPATIONS, PURPOSES, SAMPLES
from inference import infer, load_bundle
from results import STUDIES, benchmark, study_html

st.set_page_config(
    page_title="Credit Lab · Model explorer",
    page_icon=":material/finance:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.html(APP / "theme.css")


@st.cache_resource(show_spinner=False)
def fitted(name):
    # Cache only immutable model assets. No user inputs or predictions are cached.
    return load_bundle(name)


def reset(name):
    selected = st.session_state[f"sample_{name}"]
    for field, value in SAMPLES[name][selected].items():
        st.session_state[f"{name}_{field}"] = value


def fields(name):
    section = SAMPLES[name]
    sample_col, reset_col = st.columns([3, 1], vertical_alignment="bottom")
    sample = sample_col.selectbox(
        "Fictional example", list(section), key=f"sample_{name}", on_change=reset, args=(name,)
    )
    reset_col.button(
        "Reset",
        key=f"reset_{name}",
        on_click=reset,
        args=(name,),
        width="stretch",
        help="Restore the selected example",
    )
    st.html('<div class="rule"></div>')
    for field, value in section[sample].items():
        st.session_state.setdefault(f"{name}_{field}", value)
    values = {}

    def number(col, field, label, low, high, step=1, tip=None, fmt=None):
        values[field] = col.number_input(
            label,
            min_value=low,
            max_value=high,
            step=step,
            key=f"{name}_{field}",
            help=tip,
            format=fmt,
        )

    def category(col, field, label, options, tip=None):
        opts = list(options)
        values[field] = col.selectbox(
            label,
            opts,
            format_func=(options.get if isinstance(options, dict) else str),
            key=f"{name}_{field}",
            help=tip,
        )

    a, b = st.columns(2)
    if name == "default":
        number(a, "person_income", "Annual income", 1, 6000000, 1000)
        number(b, "loan_amnt", "Loan amount", 1, 1000000, 500)
        number(a, "loan_int_rate", "Interest rate (%)", 0.01, 100.0, 0.1, fmt="%.2f")
        category(
            b,
            "loan_grade",
            "Loan grade",
            list("ABCDEFG"),
            "Use the assigned grade from A through G.",
        )
        category(a, "loan_intent", "Loan purpose", PURPOSES)
        category(b, "person_home_ownership", "Housing", HOMES)
        number(a, "person_age", "Age in years", 18, 100)
        number(b, "person_emp_length", "Employment in years", 0, 86)
        number(a, "cb_person_cred_hist_length", "Credit history in years", 0, 86)
        category(b, "cb_person_default_on_file", "Previous default", {"N": "No", "Y": "Yes"})
    elif name.startswith("score_"):
        number(a, "INCOME", "Income", 0, 10000000, 1000)
        number(b, "SAVINGS", "Savings", 0, 10000000, 1000)
        number(a, "DEBT", "Outstanding debt", 0, 10000000, 1000)
        if name == "score_compact":
            category(b, "CAT_CREDIT_CARD", "Has a credit card", {1: "Yes", 0: "No"})
        else:
            category(b, "CAT_GAMBLING", "Gambling category", ["No", "Low", "High"])
            number(a, "T_CLOTHING_12", "Clothing · 12 months", 0, 1000000, 100)
            number(b, "T_HEALTH_12", "Health · 12 months", 0, 1000000, 100)
            number(a, "T_HEALTH_6", "Health · 6 months", 0, 1000000, 100)
            number(
                b,
                "R_DEBT_INCOME",
                "Debt / income ratio",
                0.0,
                1000.0,
                0.05,
                "Use R_DEBT_INCOME from the source file.",
                "%.4f",
            )
            number(
                a,
                "R_ENTERTAINMENT",
                "Entertainment ratio",
                0.0,
                10.0,
                0.01,
                "Use R_ENTERTAINMENT from the source file.",
                "%.4f",
            )
            number(
                b,
                "R_EXPENDITURE",
                "Expenditure ratio",
                0.0,
                10.0,
                0.01,
                "Use R_EXPENDITURE from the source file.",
                "%.4f",
            )
    else:
        number(a, "income", "Income", 1, 1000000, 1000)
        number(b, "credit_score", "Credit score", 300, 900)
        number(a, "age", "Age in years", 18, 100)
        category(b, "occupation", "Occupation", OCCUPATIONS)
        category(a, "education_level", "Education", EDUCATION)
        category(b, "marital_status", "Marital status", ["Single", "Married"])
        category(
            a,
            "gender",
            "Gender in sample",
            ["Female", "Male"],
            "These are the two values in the source sample. This experiment uses fictional examples only.",
        )
    return values


def render_result(name, values, pred, mobile):
    value = pred["value"]
    if name.startswith("score"):
        title = f"{value:,.0f} points"
        description = "Estimated credit score for this example"
        start, end = 300, 800
        accent = "#76e3c4"
        ticks = ("300", "Observed range", "800")
        caption = "Estimated score"
        cut = None
        full = name == "score_reduced"
        numbers = [("Test MAE", "20.80" if full else "26.66"), ("Inputs", str(len(values)))]
        note = (
            ("Outside the dataset's observed range. " if not start <= value <= end else "")
            + "This estimate uses the training dataset’s scale. It has no official credit bureau meaning."
        )
    else:
        cut = pred["threshold"]
        start, end = 0, 1
        risk = name == "default"
        title = (
            ("Default flagged" if pred["label"] else "No default flagged")
            if risk
            else pred["outcome"]
        )
        caption = "Default prediction" if risk else "Predicted dataset label"
        description = f"Model score {'meets or exceeds' if pred['label'] else 'is below'} the {cut:.3f} cutoff."
        accent = "#ffc394" if (risk == bool(pred["label"])) else "#76e3c4"
        ticks = ("0", f"Cutoff {cut:.3f}", "1")
        numbers = [
            ("Model score", f"{value:.3f}"),
            ("Loan / income", f"{values['loan_amnt'] / values['person_income']:.1%}")
            if risk
            else ("Test size", "13 cases"),
        ]
        note = (
            "The model score is uncalibrated. Use it only to compare with the cutoff."
            if risk
            else "This model reproduces historical labels from a small sample. Never use it to decide an application."
        )
    mobile.html(f'<div class="overview" aria-live="polite"><span>{caption}</span>{title}</div>')
    pos = min(100, max(0, 100 * (value - start) / (end - start)))
    divider = "" if cut is None else f'<div class="cut" style="left:{100 * cut}%"></div>'
    facts = "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in numbers)
    st.html(f"""<section class="outcome" style="--accent:{accent}" aria-live="polite">
        <div class="kicker">{caption}</div><div class="result-head">{title}</div>
        <div class="result-help">{description}</div>
        <div class="meter"><div class="fill" style="width:{pos}%"></div>{divider}
        <div class="dot" style="left:{pos}%"></div></div>
        <div class="scale"><span>{ticks[0]}</span><span>{ticks[1]}</span><span>{ticks[2]}</span></div>
        <div class="numbers">{facts}</div><div class="out-foot">{note}</div></section>""")


st.html("""<div class="lab-head"><div class="brand"><div class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></div>
Credit Lab<em>Model explorer</em></div><div class="lab-note">Portfolio demo</div></div>""")
mode = st.radio(
    "Section", [*STUDIES, "Results"], key="mode", horizontal=True, label_visibility="collapsed"
)
titles = {
    "Default risk": (
        "Loan default risk",
        "Explore how loan terms and borrower details change the model’s prediction.",
    ),
    "Credit score": (
        "Credit score estimate",
        "Compare a detailed financial profile with a simpler four-field estimate.",
    ),
    "Loan approval": (
        "Loan approval simulation",
        "Explore labels from a small experimental dataset using fictional profiles only.",
    ),
    "Results": (
        "Model comparison",
        "Three independent datasets. Models were chosen using cross-validation before test scoring.",
    ),
}
title, subtitle = titles[mode]
st.html(
    f'<div class="page-title" role="heading" aria-level="1">{title}</div><div class="page-intro">{subtitle}</div>'
)
if mode == "Results":
    with st.container(key="modelstudy"):
        study = st.selectbox("Comparison", list(STUDIES), key="study")
        st.html(study_html(study))
        with st.expander("How the models were evaluated"):
            st.write(
                "We removed exact duplicates, reserved 20% of each dataset for testing, and fitted transformations separately in each training fold. The three datasets have no shared customer key. Predictions from one model are never passed to another."
            )
            st.write(
                "Default detection and credit scoring used five folds. Approval used four stratified folds repeated five times. The credit score feature search ranked fields inside each training fold."
            )
else:
    if mode == "Credit score":
        name = st.radio(
            "Input format",
            ["score_reduced", "score_compact"],
            format_func=lambda k: (
                "Detailed · 10 fields" if k == "score_reduced" else "Quick · 4 fields"
            ),
            horizontal=True,
            key="score_mode",
        )
    else:
        name = {"Default risk": "default", "Loan approval": "approval"}[mode]
    left, right = st.columns([1.38, 1], gap="medium")
    with left:
        with st.container(key="overview"):
            mobile = st.empty()
        with st.container(key="fields"):
            st.html(
                '<div class="step-title">Sample profile<span>Updates as you edit</span></div>'
            )
            if name == "score_reduced":
                st.html(
                    '<div class="micro">Use the three ratio values as supplied in the dataset. Choose Quick if they are unavailable.</div>'
                )
            data = fields(name)
            st.html(
                '<div class="micro">Use fictional values and consistent monetary units. Do not enter personal financial information.</div>'
            )
    with right:
        try:
            prediction = infer(fitted(name), data)
        except ValueError as error:
            mobile.html(f'<div class="overview">{error}</div>')
            st.warning(str(error))
        else:
            render_result(name, data, prediction, mobile)
            if name == "default" and not (
                500 <= data["loan_amnt"] <= 35000 and 5.42 <= data["loan_int_rate"] <= 23.22
            ):
                st.info(
                    "The loan amount or rate is outside the source dataset's range. Treat this output with extra caution."
                )
            if name == "approval" and not (
                24 <= data["age"] <= 55
                and 560 <= data["credit_score"] <= 830
                and 25000 <= data["income"] <= 180000
            ):
                st.info("At least one numerical field is outside the observed sample range.")
        with st.container(key="benchmark"):
            st.html(benchmark(name))
st.html(
    '<div class="lab-foot">Educational use only · Three independent models · No lending decisions · This demo does not save submitted values to a database.</div>'
)
