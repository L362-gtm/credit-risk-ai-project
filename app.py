
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import html
from pathlib import Path
from datetime import datetime
from io import BytesIO

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "german.data"
MODEL_PATH = BASE_DIR / "models" / "credit_model.pkl"

FEATURE_COLUMNS = [
    "checking_account", "duration", "credit_history", "purpose",
    "credit_amount", "savings", "employment", "installment_rate",
    "personal_status", "other_debtors", "residence_since", "property",
    "age", "other_installment_plans", "housing", "existing_credits",
    "job", "dependents", "telephone", "foreign_worker"
]

COLUMNS = FEATURE_COLUMNS + ["target"]

st.set_page_config(
    page_title="Credit Risk AI",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. SESSION STATE
# ============================================================

defaults = {
    "language": "Français",
    "theme": "Clair",
    "history": [],
    "last_result": None,
    "last_applicant": None,
    "last_prediction": None,
    "last_probability": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ============================================================
# 3. TRADUCTIONS
# ============================================================

FR = {
    "Dashboard": "🏠 Dashboard",
    "evaluate": "📋 Évaluation du crédit",
    "analysis": "📊 Analyse du modèle",
    "simulator": "💰 Simulateur",
    "compare": "⚖️ Comparaison",
    "history": "🗂️ Historique",
    "settings": "⚙️ Paramètres",
    "about": "ℹ️ À propos",
    "nav": "NAVIGATION",
    "amount": "Montant du crédit",
    "duration": "Durée (mois)",
    "run": "LANCER L'ÉVALUATION",
    "country": "Pays",
    "currency": "Monnaie d'affichage",
    "rate": "Taux annuel hypothétique (%)",
    "monthly": "Mensualité estimée",
    "total": "Total remboursé",
    "interest": "Intérêts estimés",
    "report": "Télécharger le rapport PDF",
    "prediction": "Résultat de l'évaluation",
    "good_prob": "Estimation de bon crédit",
    "bad_prob": "Estimation de crédit à risque",
    "disclaimer": (
        "Outil pédagogique : cette estimation ne constitue pas une décision bancaire. "
        "Le modèle utilise le German Credit Dataset historique. "
        "Le pays et la monnaie ne modifient pas son apprentissage."
    )
}

EN = {
    "Dashboard": "🏠 Dashboard",
    "evaluate": "📋 Credit assessment",
    "analysis": "📊 Model analysis",
    "simulator": "💰 Loan simulator",
    "compare": "⚖️ Comparison",
    "history": "🗂️ History",
    "settings": "⚙️ Settings",
    "about": "ℹ️ About",
    "nav": "NAVIGATION",
    "amount": "Credit amount",
    "duration": "Duration (months)",
    "run": "RUN ASSESSMENT",
    "country": "Country",
    "currency": "Display currency",
    "rate": "Hypothetical annual rate (%)",
    "monthly": "Estimated monthly payment",
    "total": "Total repayment",
    "interest": "Estimated interest",
    "report": "Download PDF report",
    "prediction": "Assessment result",
    "good_prob": "Estimated lower-risk class",
    "bad_prob": "Estimated higher-risk class",
    "disclaimer": (
        "Educational tool: this estimate is not a bank decision. "
        "The model uses the historical German Credit Dataset. "
        "Country and currency do not change its training."
    )
}


def T(key):
    translations = FR if st.session_state.language == "Français" else EN
    return translations.get(key, key)


# ============================================================
# 4. LIBELLES DU DATASET
# ============================================================

LABELS = {
    "checking_account": {
        "A11": "Solde négatif",
        "A12": "Solde inférieur à 200 DM",
        "A13": "Solde supérieur ou égal à 200 DM",
        "A14": "Aucun compte courant"
    },
    "credit_history": {
        "A30": "Aucun crédit antérieur ou crédits remboursés",
        "A31": "Crédits remboursés auprès de cette banque",
        "A32": "Crédits existants remboursés normalement",
        "A33": "Retards antérieurs",
        "A34": "Historique critique"
    },
    "purpose": {
        "A40": "Voiture neuve",
        "A41": "Voiture d'occasion",
        "A42": "Mobilier / équipements",
        "A43": "Radio / télévision",
        "A44": "Électroménager",
        "A45": "Réparations",
        "A46": "Formation / études",
        "A48": "Reconversion professionnelle",
        "A49": "Activité professionnelle",
        "A410": "Autres projets"
    },
    "savings": {
        "A61": "Épargne inférieure à 100 DM",
        "A62": "100 à 500 DM",
        "A63": "500 à 1 000 DM",
        "A64": "1 000 DM ou plus",
        "A65": "Inconnue / inexistante"
    },
    "employment": {
        "A71": "Sans emploi",
        "A72": "Moins d'un an",
        "A73": "1 à 4 ans",
        "A74": "4 à 7 ans",
        "A75": "7 ans ou plus"
    },
    "personal_status": {
        "A91": "Homme divorcé / séparé",
        "A92": "Femme divorcée, séparée ou mariée",
        "A93": "Homme célibataire",
        "A94": "Homme marié ou veuf",
        "A95": "Femme célibataire"
    },
    "other_debtors": {
        "A101": "Aucun",
        "A102": "Co-emprunteur",
        "A103": "Garant"
    },
    "property": {
        "A121": "Bien immobilier",
        "A122": "Épargne immobilière / assurance-vie",
        "A123": "Véhicule / autre bien",
        "A124": "Aucun bien connu"
    },
    "other_installment_plans": {
        "A141": "Plan bancaire",
        "A142": "Plan auprès d'un magasin",
        "A143": "Aucun autre plan"
    },
    "housing": {
        "A151": "Locataire",
        "A152": "Propriétaire",
        "A153": "Logement gratuit"
    },
    "job": {
        "A171": "Sans emploi / non qualifié non résident",
        "A172": "Non qualifié résident",
        "A173": "Employé qualifié",
        "A174": "Cadre / indépendant / hautement qualifié"
    },
    "telephone": {
        "A191": "Pas de téléphone enregistré",
        "A192": "Téléphone enregistré"
    },
    "foreign_worker": {
        "A201": "Oui",
        "A202": "Non"
    }
}

COUNTRIES = {
    "Cameroun": "XAF",
    "France": "EUR",
    "Allemagne": "EUR",
    "États-Unis": "USD",
    "Royaume-Uni": "GBP",
    "Canada": "CAD",
    "Nigeria": "NGN",
    "Côte d'Ivoire": "XOF",
    "Sénégal": "XOF",
    "Maroc": "MAD",
    "Suisse": "CHF",
    "Japon": "JPY",
    "Afrique du Sud": "ZAR",
    "Inde": "INR",
    "Brésil": "BRL",
    "Australie": "AUD",
    "Chine": "CNY",
    "Ghana": "GHS",
    "Kenya": "KES"
}

CURRENCY_SYMBOLS = {
    "XAF": "FCFA", "XOF": "FCFA", "EUR": "€",
    "USD": "$", "GBP": "£", "CAD": "CA$",
    "NGN": "₦", "MAD": "MAD", "CHF": "CHF",
    "JPY": "¥", "ZAR": "R", "INR": "₹",
    "BRL": "R$", "AUD": "A$", "CNY": "¥",
    "GHS": "GH₵", "KES": "KSh"
}

# ============================================================
# 5. DESIGN
# ============================================================

dark = st.session_state.theme == "Sombre"

bg = "#0B1220" if dark else "#F4F6FA"
fg = "#E8EDF5" if dark else "#17233C"
sidebar = "#111827" if dark else "#101C35"
card = "#182338" if dark else "#FFFFFF"

st.markdown(f"""
<style>
.stApp {{
    background-color: {bg};
    color: {fg};
}}

[data-testid="stSidebar"] {{
    background-color: {sidebar};
}}

[data-testid="stSidebar"] * {{
    color: white !important;
}}

h1, h2, h3 {{
    color: {fg};
    font-weight: 750;
}}

.metric-card {{
    background: {card};
    padding: 21px;
    border-radius: 14px;
    border: 1px solid #65708333;
    min-height: 112px;
}}

.metric-label {{
    font-size: 12px;
    opacity: .75;
    font-weight: 700;
}}

.metric-value {{
    font-size: 27px;
    font-weight: 800;
    margin-top: 9px;
}}

[data-testid="stMetric"] {{
    background: {card};
    padding: 14px;
    border-radius: 12px;
    border: 1px solid #65708333;
}}

div.stButton > button,
div.stFormSubmitButton > button {{
    background: #D5A94B;
    color: #142544;
    border: none;
    border-radius: 9px;
    font-weight: 750;
    min-height: 42px;
}}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {{
    background: #E8BE61;
    color: #142544;
}}

div[data-testid="stDataFrame"] {{
    border-radius: 12px;
}}

section[data-testid="stSidebar"] {{
    border-right: 1px solid #65708333;
}}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 6. CHARGEMENT DES DONNEES ET DU MODELE
# ============================================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset introuvable : {DATA_PATH}")

    df = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    if df.shape[1] != 21 or len(df) == 0:
        raise ValueError("Structure du dataset incorrecte.")

    if not set(df["target"].unique()).issubset({1, 2}):
        raise ValueError("Les classes du dataset doivent être 1 et 2.")

    return df


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Modèle introuvable. Exécute d'abord python model.py."
        )

    return joblib.load(MODEL_PATH)


try:
    data = load_data()
    model = load_model()

    X = data[FEATURE_COLUMNS].copy()
    y = (data["target"] == 1).astype(int)

    if hasattr(model, "feature_names_in_"):
        if list(model.feature_names_in_) != FEATURE_COLUMNS:
            raise ValueError("Les variables du modèle ne correspondent pas au dataset.")

    if not hasattr(model, "predict_proba"):
        raise ValueError("Le modèle ne permet pas de calculer les probabilités.")

    good_index = list(model.classes_).index(1)

except Exception as e:
    st.error("Impossible de charger les données ou le modèle.")
    st.exception(e)
    st.stop()


# ============================================================
# 7. EVALUATION DU MODELE
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

test_good_probs = probabilities[:, good_index]

metrics = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(y_test, predictions, zero_division=0),
    "Recall": recall_score(y_test, predictions, zero_division=0),
    "F1-score": f1_score(y_test, predictions, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, test_good_probs)
}

matrix = confusion_matrix(y_test, predictions, labels=[0, 1])


# ============================================================
# 8. FONCTIONS UTILITAIRES
# ============================================================

def header(title, subtitle=""):
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def pretty_code(field, code):
    return LABELS.get(field, {}).get(code, str(code))


def money(value, currency):
    symbol = CURRENCY_SYMBOLS.get(currency, currency)
    return f"{value:,.2f} {symbol}".replace(",", " ")


def get_feature_importances():
    try:
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]

        names = preprocessor.get_feature_names_out()
        importance = classifier.feature_importances_

        series = pd.Series(
            importance,
            index=names
        ).sort_values(ascending=False).head(15)

        readable_names = []

        for name in series.index:
            name = str(name)
            name = name.replace("num__", "")
            name = name.replace("cat__", "")
            name = name.replace("_", " ")
            readable_names.append(name)

        series.index = readable_names
        return series

    except Exception:
        return None


def repayment(amount, months, annual_rate):
    if amount <= 0 or months <= 0:
        raise ValueError("Le montant et la durée doivent être positifs.")

    rate = annual_rate / 100 / 12

    if rate == 0:
        payment = amount / months
    else:
        payment = amount * rate / (1 - (1 + rate) ** (-months))

    balance = float(amount)
    rows = []

    for month in range(1, months + 1):
        interest = balance * rate

        if month == months:
            principal = balance
            actual_payment = principal + interest
        else:
            principal = min(balance, payment - interest)
            actual_payment = payment

        balance = max(0, balance - principal)

        rows.append({
            "Mois": month,
            "Mensualité": actual_payment,
            "Capital": principal,
            "Intérêt": interest,
            "Solde": balance
        })

    return payment, pd.DataFrame(rows)


def pdf_report(result):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        )
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet

        buffer = BytesIO()

        document = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40
        )

        styles = getSampleStyleSheet()

        story = [
            Paragraph(
                "CREDIT RISK AI",
                styles["Title"]
            ),
            Paragraph(
                "Rapport d'évaluation pédagogique",
                styles["Heading2"]
            ),
            Spacer(1, 20)
        ]

        table_data = [["Indicateur", "Résultat"]]

        for key, value in result.items():
            safe_key = html.escape(str(key))
            safe_value = html.escape(str(value))
            table_data.append([safe_key, safe_value])

        table = Table(
            table_data,
            colWidths=[210, 270]
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17233C")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("PADDING", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ]))

        story.append(table)
        story.append(Spacer(1, 20))

        story.append(Paragraph(
            "Rapport pédagogique. Ce résultat ne constitue pas "
            "une décision financière ou bancaire.",
            styles["Italic"]
        ))

        document.build(story)
        buffer.seek(0)

        return buffer

    except ImportError:
        return None


# ============================================================
# 9. SIDEBAR ET NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("## 💳 CREDIT RISK AI")

    st.markdown("### Prepared by")
    st.markdown("**TONGUE MOULET Louise Ashley**")

    st.caption("Machine Learning Project")

    # PHOTO PERMANENTE DE LA CRÉATRICE
    PHOTO_PATH = BASE_DIR / "assets" / "Creator.jpg.jpeg"
    if PHOTO_PATH.exists():
        st.image(str(PHOTO_PATH), width="stretch")
    else:
        st.caption("Photo de présentation indisponible.")
        st.caption("Photo de présentation indisponible.")

    st.divider()

    st.caption("INTELLIGENT CREDIT ANALYSIS")

    pages = [
        T("Dashboard"),
        T("evaluate"),
        T("analysis"),
        T("simulator"),
        T("compare"),
        T("history"),
        T("settings"),
        T("about")
    ]

    page = st.radio(
        T("nav"),
        pages
    )

    st.divider()

    st.caption("Random Forest Classifier")
    st.caption("CREDIT RISK AI | VERSION 2.1")

# ============================================================
# 10. DASHBOARD
# ============================================================

if page == T("Dashboard"):

    header(
        "Credit Risk AI",
        "Plateforme intelligente d'analyse et de simulation du risque de crédit."
    )

    st.warning(T("disclaimer"))

    st.markdown(
        "**TONGUE MOULET Louise Ashley** · Machine Learning Project"
    )

    total = len(data)
    good = int((data.target == 1).sum())
    bad = int((data.target == 2).sum())

    # Indicateurs principaux
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL DES DOSSIERS", f"{total:,}".replace(",", " "))

    with c2:
        metric_card("BONS CRÉDITS", f"{good:,}".replace(",", " "))

    with c3:
        metric_card("CRÉDITS À RISQUE", f"{bad:,}".replace(",", " "))

    with c4:
        metric_card("PART DES BONS CRÉDITS", f"{good / total * 100:.1f}%")

    st.subheader("Vue d'ensemble")

    left, right = st.columns(2)

    # Graphique des classes
    with left:
        st.markdown("**Répartition des classes historiques**")

        class_distribution = pd.Series({
            "Bons crédits": good,
            "Crédits à risque": bad
        })

        st.bar_chart(class_distribution)

        st.caption("Répartition des 1 000 dossiers du dataset.")

    # Graphique des montants
    with right:
        st.markdown("**Distribution des montants de crédit**")

        amounts = pd.cut(
            data["credit_amount"],
            bins=8
        ).value_counts(sort=False)

        amounts.index = amounts.index.astype(str)

        st.bar_chart(amounts)

    # Deuxième rangée de graphiques
    left, right = st.columns(2)

    with left:
        st.markdown("**Répartition par âge**")

        age_groups = pd.cut(
            data["age"],
            bins=[0, 25, 35, 45, 55, 100],
            labels=["18–25", "26–35", "36–45", "46–55", "56+"]
        )

        st.bar_chart(
            age_groups.value_counts(sort=False)
        )

    with right:
        st.markdown("**Durée des crédits**")

        duration_groups = pd.cut(
            data["duration"],
            bins=6
        ).value_counts(sort=False)

        duration_groups.index = duration_groups.index.astype(str)

        st.bar_chart(duration_groups)

    # Performances du modèle
    st.subheader("Performances du modèle")

    cols = st.columns(5)

    for col, (name, value) in zip(cols, metrics.items()):
        display = (
            f"{value * 100:.1f}%"
            if name != "ROC-AUC"
            else f"{value:.3f}"
        )
        col.metric(name, display)

    st.caption(
        "Performances mesurées sur 200 dossiers de test. "
        "Ces résultats ne garantissent pas les performances sur d'autres populations."
    )

# ============================================================
# 11. EVALUATION DU CREDIT
# ============================================================

elif page == T("evaluate"):

    header(
        T("evaluate"),
        "Renseignez les informations du dossier à évaluer."
    )

    with st.form("credit_form"):

        st.subheader("Contexte international")

        c1, c2 = st.columns(2)

        country = c1.selectbox(
            T("country"),
            list(COUNTRIES.keys()),
            index=list(COUNTRIES.keys()).index("Cameroun")
        )

        currency = c2.selectbox(
            T("currency"),
            sorted(set(COUNTRIES.values())),
            index=sorted(set(COUNTRIES.values())).index("XAF")
        )

        st.caption(
            "Le pays et la monnaie sont des informations de contexte. "
            "Ils ne modifient pas les prédictions du modèle."
        )

        st.subheader("01 — Informations financières")

        a, b = st.columns(2)

        with a:
            amount = st.number_input(
                T("amount"),
                min_value=1,
                max_value=100000,
                value=2500
            )

            duration = st.number_input(
                T("duration"),
                min_value=1,
                max_value=120,
                value=24
            )

            checking = st.selectbox(
                "Compte courant",
                list(LABELS["checking_account"]),
                format_func=lambda x: pretty_code("checking_account", x)
            )

            savings = st.selectbox(
                "Épargne",
                list(LABELS["savings"]),
                format_func=lambda x: pretty_code("savings", x)
            )

        with b:
            installment = st.selectbox(
                "Taux d'effort",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "≥ 35 %",
                    2: "25–35 %",
                    3: "20–25 %",
                    4: "< 20 %"
                }[x]
            )

            history_code = st.selectbox(
                "Historique de crédit",
                list(LABELS["credit_history"]),
                format_func=lambda x: pretty_code("credit_history", x)
            )

            purpose = st.selectbox(
                "Objet du crédit",
                list(LABELS["purpose"]),
                format_func=lambda x: pretty_code("purpose", x)
            )

            plans = st.selectbox(
                "Autres plans de paiement",
                list(LABELS["other_installment_plans"]),
                format_func=lambda x: pretty_code("other_installment_plans", x)
            )

        st.subheader("02 — Informations personnelles")

        a, b = st.columns(2)

        with a:
            age = st.number_input(
                "Âge",
                min_value=18,
                max_value=100,
                value=30
            )

            employment = st.selectbox(
                "Ancienneté professionnelle",
                list(LABELS["employment"]),
                format_func=lambda x: pretty_code("employment", x)
            )

            personal = st.selectbox(
                "Situation personnelle",
                list(LABELS["personal_status"]),
                format_func=lambda x: pretty_code("personal_status", x)
            )

            job = st.selectbox(
                "Profession",
                list(LABELS["job"]),
                format_func=lambda x: pretty_code("job", x)
            )

        with b:
            residence = st.selectbox(
                "Ancienneté dans le logement",
                [1, 2, 3, 4]
            )

            housing = st.selectbox(
                "Logement",
                list(LABELS["housing"]),
                format_func=lambda x: pretty_code("housing", x)
            )

            dependents = st.selectbox(
                "Personnes à charge",
                [1, 2]
            )

            credits = st.selectbox(
                "Crédits existants",
                [1, 2, 3, 4]
            )

        st.subheader("03 — Informations complémentaires")

        a, b = st.columns(2)

        with a:
            property_code = st.selectbox(
                "Patrimoine",
                list(LABELS["property"]),
                format_func=lambda x: pretty_code("property", x)
            )

            debtor = st.selectbox(
                "Autres débiteurs",
                list(LABELS["other_debtors"]),
                format_func=lambda x: pretty_code("other_debtors", x)
            )

        with b:
            telephone = st.selectbox(
                "Téléphone",
                list(LABELS["telephone"]),
                format_func=lambda x: pretty_code("telephone", x)
            )

            foreign = st.selectbox(
                "Travailleur étranger",
                list(LABELS["foreign_worker"]),
                format_func=lambda x: pretty_code("foreign_worker", x)
            )

        submitted = st.form_submit_button(
            T("run"),
            width="stretch"
        )

    if submitted:

        applicant = pd.DataFrame([{
            "checking_account": checking,
            "duration": duration,
            "credit_history": history_code,
            "purpose": purpose,
            "credit_amount": amount,
            "savings": savings,
            "employment": employment,
            "installment_rate": installment,
            "personal_status": personal,
            "other_debtors": debtor,
            "residence_since": residence,
            "property": property_code,
            "age": age,
            "other_installment_plans": plans,
            "housing": housing,
            "existing_credits": credits,
            "job": job,
            "dependents": dependents,
            "telephone": telephone,
            "foreign_worker": foreign
        }], columns=FEATURE_COLUMNS)

        try:

            prediction = int(model.predict(applicant)[0])
            probability = model.predict_proba(applicant)[0]

            good_probability = float(probability[good_index] * 100)
            bad_probability = 100 - good_probability

            result = {
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Pays": country,
                "Monnaie": currency,
                "Montant": amount,
                "Durée (mois)": duration,
                "Classe estimée": (
                    "Bon crédit" if prediction == 1 else "Crédit à risque"
                ),
                "Probabilité bon crédit (%)": round(good_probability, 2),
                "Probabilité crédit à risque (%)": round(bad_probability, 2)
            }

            st.session_state.last_result = result
            st.session_state.last_applicant = applicant
            st.session_state.last_probability = probability
            st.session_state.last_prediction = prediction

            st.divider()

            st.subheader(T("prediction"))

            if prediction == 1:
                st.success(
                    "Classe 1 — catégorie historiquement associée aux bons crédits."
                )
            else:
                st.warning(
                    "Classe 2 — catégorie historiquement associée aux crédits à risque."
                )

            x1, x2 = st.columns(2)

            x1.metric(
                T("good_prob"),
                f"{good_probability:.2f}%"
            )

            x2.metric(
                T("bad_prob"),
                f"{bad_probability:.2f}%"
            )

            st.progress(
                int(round(good_probability))
            )

            st.caption(
                "Ces valeurs sont des scores de probabilité produits par le modèle. "
                "Elles ne constituent pas des garanties de remboursement."
            )

            st.info(T("disclaimer"))

            # Sauvegarde de la simulation
            st.session_state.history.append(result.copy())

            st.success("Évaluation ajoutée à l'historique de la session.")

            # Rapport PDF
            pdf = pdf_report(result)

            if pdf is not None:

                st.download_button(
                    T("report"),
                    data=pdf,
                    file_name="credit_risk_report.pdf",
                    mime="application/pdf"
                )

            else:
                st.info(
                    "Pour activer le rapport PDF, installe ReportLab "
                    "avec : pip install reportlab"
                )

            st.subheader("Importance globale des variables")

            importance = get_feature_importances()

            if importance is not None:
                st.bar_chart(importance)

                st.caption(
                    "Importance globale des variables dans le modèle. "
                    "Ce graphique n'explique pas causalement ce dossier particulier."
                )

        except Exception as e:
            st.error("Une erreur est survenue pendant l'évaluation.")
            st.exception(e)


# ============================================================
# 12. ANALYSE DU MODELE
# ============================================================

elif page == T("analysis"):

    header(
        T("analysis"),
        "Évaluation technique du modèle Random Forest."
    )

    cols = st.columns(5)

    for col, (name, value) in zip(cols, metrics.items()):

        display = (
            f"{value * 100:.2f}%"
            if name != "ROC-AUC"
            else f"{value:.3f}"
        )

        col.metric(name, display)

    st.subheader("Matrice de confusion")

    confusion_df = pd.DataFrame(
        matrix,
        index=[
            "Réel : crédit à risque",
            "Réel : bon crédit"
        ],
        columns=[
            "Prédit : crédit à risque",
            "Prédit : bon crédit"
        ]
    )

    st.dataframe(
        confusion_df,
        use_container_width=True
    )

    st.caption(
        "Les lignes représentent les classes réelles et les colonnes les classes prédites."
    )

    st.subheader("Comparaison des métriques")

    st.bar_chart(
        pd.Series(metrics)
    )

    st.subheader("Importance globale des variables")

    importance = get_feature_importances()

    if importance is not None:
        st.bar_chart(importance)

    st.subheader("Architecture technique")

    st.markdown("""
    **Pipeline de Machine Learning :**

    1. Chargement du German Credit Dataset.
    2. Séparation des variables explicatives et de la cible.
    3. Imputation des valeurs manquantes.
    4. Standardisation des variables numériques.
    5. Encodage des variables catégorielles.
    6. Classification avec Random Forest.

    **Paramètres principaux :**
    - 200 arbres de décision.
    - `random_state = 42`.
    - `class_weight = balanced`.
    - Séparation entraînement/test : 80 % / 20 %.
    """)

    st.markdown("**Dataset :** 1 000 dossiers historiques.")

    st.warning(
        "Les performances mesurées sur ce jeu de test ne prouvent pas "
        "la validité du modèle pour d'autres pays, populations ou périodes."
    )


# ============================================================
# 13. SIMULATEUR DE CREDIT
# ============================================================

elif page == T("simulator"):

    header(
        T("simulator"),
        "Calculateur d'échéancier illustratif, indépendant du modèle de classification."
    )

    c1, c2, c3 = st.columns(3)

    amount_sim = c1.number_input(
        "Capital",
        min_value=1,
        value=1000000,
        step=50000
    )

    months = c2.number_input(
        "Durée (mois)",
        min_value=1,
        max_value=360,
        value=24
    )

    rate = c3.number_input(
        T("rate"),
        min_value=0.0,
        max_value=100.0,
        value=8.0,
        step=0.25
    )

    currency_sim = st.selectbox(
        "Monnaie",
        sorted(set(COUNTRIES.values())),
        index=sorted(set(COUNTRIES.values())).index("XAF")
    )

    payment, table = repayment(
        float(amount_sim),
        int(months),
        float(rate)
    )

    total_payment = float(table["Mensualité"].sum())
    total_interest = float(table["Intérêt"].sum())

    st.subheader("Résultats de la simulation")

    st.metric(
        T("monthly"),
        money(payment, currency_sim)
    )

    c1, c2 = st.columns(2)

    c1.metric(
        T("total"),
        money(total_payment, currency_sim)
    )

    c2.metric(
        T("interest"),
        money(total_interest, currency_sim)
    )

    st.subheader("Échéancier de remboursement")

    display_table = table.copy()

    st.dataframe(
        display_table.style.format({
            "Mensualité": "{:,.2f}",
            "Capital": "{:,.2f}",
            "Intérêt": "{:,.2f}",
            "Solde": "{:,.2f}"
        }),
        use_container_width=True
    )

    st.download_button(
        "Télécharger l'échéancier CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name="echeancier_credit.csv",
        mime="text/csv"
    )

    st.caption(
        "Simulation mathématique avec un taux hypothétique. "
        "Les montants sont exprimés dans la monnaie sélectionnée, sans conversion automatique."
    )


# ============================================================
# 14. COMPARAISON
# ============================================================

elif page == T("compare"):

    header(
        T("compare"),
        "Comparaison des simulations réalisées pendant la session."
    )

    if len(st.session_state.history) == 0:

        st.info(
            "Effectue au moins une évaluation depuis la page "
            "Évaluation du crédit pour commencer."
        )

    else:

        df = pd.DataFrame(st.session_state.history)

        st.subheader("Toutes les simulations")

        st.dataframe(
            df,
            use_container_width=True
        )

        if len(df) >= 2:

            selected = st.multiselect(
                "Sélectionner les simulations",
                options=list(range(len(df))),
                default=list(range(min(2, len(df)))),
                format_func=lambda x: (
                    f"Simulation {x + 1} — {df.iloc[x]['Date']}"
                )
            )

            if selected:

                st.subheader("Résultats comparés")

                st.dataframe(
                    df.iloc[selected],
                    use_container_width=True
                )

        st.download_button(
            "Exporter les simulations CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="comparaison_credit.csv",
            mime="text/csv"
        )


# ============================================================
# 15. HISTORIQUE
# ============================================================

elif page == T("history"):

    header(
        T("history"),
        "Historique des évaluations réalisées pendant la session."
    )

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        st.metric(
            "Nombre d'évaluations",
            len(df)
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        st.download_button(
            "Exporter l'historique CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="credit_history.csv",
            mime="text/csv"
        )

        if st.button("Effacer l'historique de la session"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info("Aucune évaluation enregistrée pour le moment.")


# ============================================================
# 16. PARAMETRES
# ============================================================

elif page == T("settings"):

    header(
        T("settings"),
        "Personnalisation de l'application."
    )

    language = st.selectbox(
        "Langue de l'application",
        ["Français", "English"],
        index=["Français", "English"].index(
            st.session_state.language
        )
    )

    theme = st.selectbox(
        "Thème visuel",
        ["Clair", "Sombre"],
        index=["Clair", "Sombre"].index(
            st.session_state.theme
        )
    )

    if (
        language != st.session_state.language
        or theme != st.session_state.theme
    ):

        st.session_state.language = language
        st.session_state.theme = theme
        st.rerun()

    st.divider()

    st.subheader("Informations sur la version")

    st.markdown("""
    **Application :** Credit Risk AI

    **Version :** 2.1

    **Moteur de classification :** Random Forest

    **Interface :** Streamlit

    **Langues :** Français / English

    **Thèmes :** Clair / Sombre
    """)

    st.caption(
        "Certains libellés détaillés restent en français dans cette version."
    )


# ============================================================
# 17. A PROPOS
# ============================================================

elif page == T("about"):

    header(
        T("about"),
        "Credit Risk AI — Projet de Machine Learning."
    )

    st.markdown("""
    ## 💳 CREDIT RISK AI

    **Créatrice : TONGUE MOULET Louise Ashley**

    ### Présentation

    Credit Risk AI est une application pédagogique de classification
    du risque de crédit basée sur le Machine Learning.

    Elle permet d'étudier des dossiers historiques et de produire
    une estimation de leur catégorie de risque.

    ### Technologies utilisées

    - Python : langage de programmation.
    - Pandas : manipulation des données.
    - NumPy : calcul numérique.
    - Scikit-learn : apprentissage automatique.
    - Random Forest : algorithme de classification.
    - Streamlit : création de l'application web.
    - Joblib : sauvegarde du modèle.

    ### Objectifs du projet

    1. Explorer un jeu de données de crédit.
    2. Préparer et transformer les données.
    3. Entraîner un modèle de Machine Learning.
    4. Évaluer ses performances.
    5. Construire une interface interactive.
    6. Présenter des simulations et des résultats.

    ### Utilisation responsable

    Le modèle est entraîné sur le German Credit Dataset historique.

    Les résultats ne constituent pas une décision bancaire réelle.
    Le modèle peut présenter des biais et ses performances ne sont
    pas garanties sur d'autres populations ou périodes.

    Le contexte international et les monnaies d'affichage ne
    modifient pas les données utilisées pour son apprentissage.
    """)

    st.divider()

    st.markdown(
        "**CREDIT RISK AI | VERSION 2.1 | TONGUE MOULET Louise Ashley**"
    )
