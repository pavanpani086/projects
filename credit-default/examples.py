"""Fictional scenarios to illustrate each independent task."""

HOMES = {"RENT": "Rent", "MORTGAGE": "Mortgage", "OWN": "Own", "OTHER": "Other"}
PURPOSES = {
    "PERSONAL": "Personal",
    "MEDICAL": "Medical",
    "EDUCATION": "Education",
    "DEBTCONSOLIDATION": "Debt consolidation",
    "HOMEIMPROVEMENT": "Home improvement",
    "VENTURE": "Venture",
}
OCCUPATIONS = [
    "Accountant",
    "Analyst",
    "Architect",
    "Artist",
    "Banker",
    "Chef",
    "Consultant",
    "Dentist",
    "Designer",
    "Doctor",
    "Editor",
    "Electrician",
    "Engineer",
    "HR",
    "IT",
    "Lawyer",
    "Manager",
    "Marketing",
    "Musician",
    "Nurse",
    "Pharmacist",
    "Photographer",
    "Pilot",
    "Professor",
    "Programmer",
    "Psychologist",
    "Realtor",
    "Receptionist",
    "Researcher",
    "Sales",
    "Salesman",
    "Server",
    "Software",
    "Student",
    "Stylist",
    "Teacher",
    "Veterinarian",
    "Writer",
]
EDUCATION = ["High School", "Associate's", "Bachelor's", "Master's", "Doctoral"]


def risk(age, income, amount, rate, grade, purpose, home, employment, history, prior):
    return dict(
        person_age=age,
        person_income=income,
        loan_amnt=amount,
        loan_int_rate=rate,
        loan_grade=grade,
        loan_intent=purpose,
        person_home_ownership=home,
        person_emp_length=employment,
        cb_person_cred_hist_length=history,
        cb_person_default_on_file=prior,
    )


def score(
    income, savings, debt, ratio, clothes, entertainment, health12, health6, spending, category
):
    return dict(
        INCOME=income,
        SAVINGS=savings,
        DEBT=debt,
        R_DEBT_INCOME=ratio,
        T_CLOTHING_12=clothes,
        R_ENTERTAINMENT=entertainment,
        T_HEALTH_12=health12,
        T_HEALTH_6=health6,
        R_EXPENDITURE=spending,
        CAT_GAMBLING=category,
    )


def approval(age, income, points, job, education, gender, marital):
    return dict(
        age=age,
        income=income,
        credit_score=points,
        occupation=job,
        education_level=education,
        gender=gender,
        marital_status=marital,
    )


SAMPLES = {
    "default": {
        "Personal loan": risk(31, 58000, 9800, 12.4, "C", "PERSONAL", "RENT", 5, 7, "N"),
        "Larger medical loan": risk(29, 42000, 19500, 16.7, "D", "MEDICAL", "RENT", 3, 6, "Y"),
        "Education loan": risk(25, 46000, 5200, 8.9, "A", "EDUCATION", "MORTGAGE", 2, 3, "N"),
    },
    "score_reduced": {
        "Moderate debt": score(80000, 145000, 260000, 3.25, 3600, 0.51, 4600, 2100, 0.48, "Low"),
        "Low debt": score(96000, 310000, 24000, 0.25, 3100, 0.46, 3800, 1700, 0.45, "No"),
        "Higher debt": score(55000, 15000, 550000, 10.0, 4400, 0.62, 6300, 3900, 0.61, "High"),
    },
    "score_compact": {
        "Moderate debt": dict(INCOME=80000, SAVINGS=145000, DEBT=260000, CAT_CREDIT_CARD=1),
        "Low debt": dict(INCOME=96000, SAVINGS=310000, DEBT=24000, CAT_CREDIT_CARD=1),
        "Higher debt": dict(INCOME=55000, SAVINGS=15000, DEBT=550000, CAT_CREDIT_CARD=0),
    },
    "approval": {
        "Established professional": approval(
            39, 91000, 746, "Analyst", "Master's", "Female", "Married"
        ),
        "Early career": approval(26, 39500, 612, "Designer", "Bachelor's", "Male", "Single"),
        "Mixed profile": approval(34, 55500, 651, "Engineer", "Bachelor's", "Female", "Single"),
    },
}
