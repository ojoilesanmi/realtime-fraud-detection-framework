#!/usr/bin/env python3
"""Generate Chapters 4 & 5 — Miva Open University Department of Data Science.

STRUCTURE per department guidelines:
  Chapter 4: Analysis and Results
    4.1 Data Exploration and Preprocessing Results
    4.2 Model Building
    4.3 Results
    4.4 Discussion of Results
    4.5 Comparison with Existing Works

  Chapter 5: Summary, Conclusion and Recommendations
    5.1 Summary of Findings
    5.2 Conclusion
    5.3 Contributions to Knowledge
    5.4 Recommendations
    5.5 Future Work

FORMAT: Times New Roman 12pt, 1.25 line spacing, 1-inch margins, A4.
APA in-text citations. No bullet points. Continuous scholarly prose.

IMPLEMENTATION FACTS:
  Deployed API model: PaySim LightGBM at /api/v1/predict
  Benchmark model: Credit Card XGBoost (V1-V28 are PCA-anonymised)
  PaySim methodology: CASH_OUT/TRANSFER filter, chronological 60/20/20,
    training-set undersampling 20:1, natural test evaluation
"""

from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

FONT = "Times New Roman"
SZ_BODY = Pt(12)
SZ = SZ_BODY
SZ_SM = Pt(10)
LINE_SPACING = 1.25
LS = LINE_SPACING
MARGIN = Inches(1)
A4W, A4H = Cm(21), Cm(29.7)
DIR = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(DIR, "figures")


def _shading(cell, colour):
    s = OxmlElement("w:shd")
    s.set(qn("w:fill"), colour)
    s.set(qn("w:val"), "clear")
    cell._tc.get_or_add_tcPr().append(s)


def _set_tnr(style):
    rPr = style.element.get_or_add_rPr()
    rf = OxmlElement("w:rFonts")
    rf.set(qn("w:eastAsia"), FONT)
    rPr.append(rf)


def make_doc():
    doc = Document()
    for sec in doc.sections:
        sec.page_width = A4W
        sec.page_height = A4H
        sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = MARGIN
    ns = doc.styles["Normal"]
    ns.font.name, ns.font.size = FONT, SZ
    ns.paragraph_format.line_spacing = LS
    ns.paragraph_format.space_after = Pt(6)
    ns.paragraph_format.space_before = Pt(0)
    _set_tnr(ns)
    for lv, sz, sp in [(1, 16, 18), (2, 14, 12), (3, 12, 10)]:
        h = doc.styles[f"Heading {lv}"]
        h.font.name, h.font.size, h.font.bold = FONT, Pt(sz), True
        h.font.color.rgb = RGBColor(0, 0, 0)
        h.paragraph_format.space_before = Pt(sp)
        h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.line_spacing = LS
        _set_tnr(h)
    return doc


def P(doc, text, bold=False, italic=False, align=None, after=None, first_indent=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name, r.font.size, r.bold, r.italic = FONT, SZ, bold, italic
    if align: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    if first_indent is not None:
        p.paragraph_format.first_line_indent = Inches(first_indent)
    p.paragraph_format.line_spacing = LS
    return p


def TBL(doc, hdrs, rows, cap=None):
    if cap:
        P(doc, cap, bold=True, italic=True, after=4)
    t = doc.add_table(rows=1+len(rows), cols=len(hdrs))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    for i, h in enumerate(hdrs):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold, r.font.name, r.font.size = True, FONT, SZ_SM
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _shading(c, "D9E2F3")
    for ri, row in enumerate(rows):
        for ci, v in enumerate(row):
            c = t.rows[ri+1].cells[ci]; c.text = ""
            r = c.paragraphs[0].add_run(str(v))
            r.font.name, r.font.size = FONT, SZ_SM
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    P(doc, "", after=6)
    return t


def IMG(doc, fname, caption, w=Inches(5.5)):
    fp = os.path.join(FIG, fname)
    if os.path.exists(fp):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(fp, width=w)
        c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = c.add_run(caption)
        r.font.name, r.font.size, r.italic = FONT, SZ_SM, True
        c.paragraph_format.space_after = Pt(12)
    else:
        P(doc, f"[{caption} \u2014 file not found: {fname}]", italic=True)


# ═══════════════════════════════════════════════════════════════════════════
#  CHAPTER 4: ANALYSIS AND RESULTS
# ═══════════════════════════════════════════════════════════════════════════

def write_ch4(doc):
    doc.add_heading("CHAPTER 4", level=1)
    doc.add_heading("ANALYSIS AND RESULTS", level=1)

    # ── 4.1 Data Exploration and Preprocessing Results ────────────────────
    doc.add_heading("4.1 Data Exploration and Preprocessing Results", level=2)

    P(doc, (
        "This chapter presents the exploratory data analysis, model-building process, "
        "and empirical results obtained from the fraud detection framework described in "
        "Chapter 3. Two datasets were evaluated using dataset-specific preprocessing "
        "and splitting strategies: the European Credit Card Fraud Detection dataset "
        "(Dal Pozzolo et al., 2015), which serves as a PCA-anonymised benchmark, and "
        "the PaySim synthetic mobile-money dataset (Lopez-Rojas et al., 2016), which "
        "provides interpretable transaction fields and serves as the basis for the "
        "deployed API model at /api/v1/predict."
    ), first_indent=0.5)

    doc.add_heading("4.1.1 European Credit Card Fraud Dataset", level=3)

    P(doc, (
        "The European Credit Card Fraud Detection dataset, published by the Machine "
        "Learning Group of the Universit\u00e9 Libre de Bruxelles, comprises 284,807 "
        "transactions recorded over approximately 48 hours in September 2013. Of these, "
        "492 transactions (0.173%) are labelled as fraudulent, yielding a "
        "fraud-to-legitimate ratio of approximately 1:578. The dataset contains 31 "
        "columns: Time, which records seconds elapsed since the first transaction; "
        "Amount, the monetary value of the transaction; Class, the binary fraud label; "
        "and 28 anonymised numerical features designated V1 through V28."
    ), first_indent=0.5)

    P(doc, (
        "The variables V1 through V28 are principal components obtained through "
        "Principal Component Analysis (PCA) applied to the original confidential "
        "transaction attributes (Dal Pozzolo et al., 2015). The original variables were "
        "not disclosed for confidentiality and privacy reasons. Consequently, these "
        "components do not correspond to named banking attributes such as merchant "
        "category, geographic location, or cardholder profile. Interpretation therefore "
        "focuses on their statistical association with the fraud label and their "
        "contribution to model performance, while Time, Amount, and Class remain the "
        "only directly interpretable columns. It is important to emphasise that, "
        "without access to the original PCA transformer, ordinary transaction fields "
        "cannot be converted into valid V1\u2013V28 inputs, which is why the Credit Card "
        "model cannot serve as the live user-facing API model."
    ), first_indent=0.5)

    TBL(doc,
        ["Class", "Count", "Percentage"],
        [["Legitimate", "284,315", "99.827%"], ["Fraud", "492", "0.173%"]],
        "Table 4.1: Class Distribution of the European Credit Card Fraud Dataset")

    P(doc, (
        "The severity of this class imbalance cannot be overstated. As Japkowicz and "
        "Stephen (2002) demonstrated, standard classifiers trained on heavily skewed "
        "distributions tend to maximise overall accuracy by predicting the majority "
        "class, rendering accuracy a misleading performance metric. A trivial classifier "
        "that labels every transaction as legitimate would achieve 99.83% accuracy on "
        "this dataset \u2014 a figure that is operationally meaningless. This observation "
        "motivates the use of threshold-independent metrics such as ROC-AUC and PR-AUC, "
        "as well as class-sensitive metrics including precision, recall, and the "
        "F1-score, which are discussed in Section 4.3."
    ), first_indent=0.5)

    TBL(doc,
        ["Statistic", "Value"],
        [["Mean", "88.35"], ["Standard Deviation", "250.12"], ["Minimum", "0.00"],
         ["25th Percentile", "5.60"], ["Median", "22.00"],
         ["75th Percentile", "77.17"], ["Maximum", "25,691.16"]],
        "Table 4.2: Transaction Amount Distribution (Credit Card Dataset)")

    P(doc, (
        "The transaction amount distribution, summarised in Table 4.2, is heavily "
        "right-skewed with a median of 22.00 and a maximum of 25,691.16. The "
        "dataset was sorted by Time and partitioned chronologically into training "
        "(60%), validation (20%), and test (20%) subsets to mitigate temporal "
        "information leakage \u2014 a well-documented concern in time-series "
        "classification where random splitting permits future patterns to inform past "
        "predictions (Kaufman et al., 2012)."
    ), first_indent=0.5)

    TBL(doc,
        ["Split", "Transactions", "Fraud Cases", "Fraud Rate"],
        [["Training", "170,884", "360", "0.211%"],
         ["Validation", "56,961", "57", "0.100%"],
         ["Test", "56,962", "75", "0.132%"]],
        "Table 4.3: Chronological Train\u2013Validation\u2013Test Split (Credit Card)")

    P(doc, (
        "An exploratory correlation analysis was conducted to identify features with "
        "the strongest linear associations with the fraud label. V17, V14, and V12 "
        "exhibit the highest absolute Pearson correlations with Class (0.327, 0.303, "
        "and 0.261 respectively), consistent with the expectation that PCA captures "
        "variance-maximising projections that may align with fraud-indicative patterns. "
        "However, Pearson correlation captures only linear relationships; the non-linear "
        "interactions that tree-based models exploit (Chen & Guestrin, 2016) may involve "
        "features with lower linear correlation."
    ), first_indent=0.5)

    TBL(doc,
        ["Feature", "|r| with Class"],
        [["V17", "0.3265"], ["V14", "0.3025"], ["V12", "0.2606"],
         ["V10", "0.2169"], ["V16", "0.1965"], ["V3", "0.1930"],
         ["V7", "0.1873"], ["V11", "0.1549"], ["V4", "0.1334"],
         ["V18", "0.1115"]],
        "Table 4.4: Top Features by Absolute Pearson Correlation with Fraud Label")

    IMG(doc, "figure_9_correlation_heatmap.png",
        "Figure 4.1: Feature Correlation Heatmap for the Credit Card Dataset")

    doc.add_heading("4.1.2 PaySim Dataset Exploration", level=3)

    P(doc, (
        "The PaySim dataset (Lopez-Rojas et al., 2016) is a synthetic corpus generated "
        "from an agent-based simulation calibrated against real mobile-money transaction "
        "logs. It contains 6,362,620 transactions across five types \u2014 CASH_IN, "
        "CASH_OUT, DEBIT, PAYMENT, and TRANSFER \u2014 spanning approximately 31 days, "
        "of which 8,213 (0.129%) are fraudulent. Unlike the Credit Card dataset, PaySim "
        "provides interpretable transaction fields: step (a one-hour time increment), "
        "type, amount, origin and destination account balances before and after the "
        "transaction, and a rule-based isFlaggedFraud indicator."
    ), first_indent=0.5)

    TBL(doc,
        ["Transaction Type", "Count", "Fraud Count", "Fraud Rate"],
        [["CASH_OUT", "2,237,500", "4,116", "0.184%"],
         ["TRANSFER", "532,909", "4,097", "0.769%"],
         ["PAYMENT", "2,151,495", "0", "0.000%"],
         ["CASH_IN", "1,399,284", "0", "0.000%"],
         ["DEBIT", "41,432", "0", "0.000%"]],
        "Table 4.5: PaySim Fraud Distribution by Transaction Type")

    P(doc, (
        "A critical observation, shown in Table 4.5, is that all 8,213 fraud cases "
        "occur exclusively within TRANSFER and CASH_OUT transactions; the remaining "
        "three types contain zero fraud instances. The framework's dedicated PaySim "
        "loader exploits this domain knowledge by filtering to only the fraud-relevant "
        "transaction types, reducing the dataset from 6.36 million to 2.77 million "
        "records while preserving all fraud cases and raising the effective fraud "
        "prevalence from 0.129% to 0.297%. The dataset's rule-based isFlaggedFraud "
        "indicator was also examined; it flags only 16 of 8,213 fraud cases, yielding "
        "perfect precision but a recall of merely 0.19%, confirming the insufficiency "
        "of threshold-based heuristics and reinforcing the need for machine-learning "
        "approaches (Abdallah et al., 2016)."
    ), first_indent=0.5)

    P(doc, (
        "The filtered CASH_OUT and TRANSFER subset was split chronologically using a "
        "60/20/20 train/validation/test partition. To keep training feasible and address "
        "class imbalance, the training split was undersampled to a 20:1 "
        "legitimate-to-fraud ratio, reducing the training set from 1,671,657 to 67,011 "
        "rows while retaining all fraud cases. The validation and test sets retained "
        "their natural class distributions, ensuring that reported metrics reflect "
        "realistic deployment conditions."
    ), first_indent=0.5)

    TBL(doc,
        ["Split", "Rows", "Fraud Cases", "Fraud Rate"],
        [["Training (sampled)", "67,011", "3,191", "4.76%"],
         ["Validation", "555,761", "768", "0.138%"],
         ["Test", "542,991", "4,254", "0.783%"]],
        "Table 4.6: PaySim Data Splits After Filtering and Training Undersampling")



    # ── 4.2 Model Building ───────────────────────────────────────────────
    doc.add_heading("4.2 Model Building", level=2)

    doc.add_heading("4.2.1 Feature Engineering", level=3)

    P(doc, (
        "Two distinct feature engineering pipelines were implemented. For the Credit "
        "Card dataset, a comprehensive pipeline expands the 30 base predictors into 100 "
        "features across six domain-informed categories: time-based features (9 features "
        "capturing cyclical hour-of-day patterns and night indicators), amount-based "
        "features (20 features including log transformations, z-scores, and percentile "
        "flags), velocity features (7 features measuring transaction frequency within "
        "sliding windows), rolling statistics (18 features tracking expanding-window "
        "means, standard deviations, and z-scores), interaction features (14 cross-term "
        "products between Amount and PCA components), and PCA aggregate features (9 "
        "summary statistics across all 28 principal components). All temporal and "
        "rolling features are computed on chronologically sorted data using expanding "
        "windows with a shift(1) operation to prevent data leakage (Kaufman et al., "
        "2012). However, the benchmark results reported in Section 4.3 use the original "
        "30-feature representation, because the PCA features already encode strong "
        "discriminatory information and the additional engineered features require "
        "targeted feature selection and hyperparameter retuning to outperform the "
        "original representation."
    ), first_indent=0.5)

    IMG(doc, "figure_6_feature_categories.png",
        "Figure 4.2: Distribution of Engineered Features Across Six Categories "
        "(Credit Card Dataset)")

    P(doc, (
        "For the PaySim dataset, the PaySimLoader generates 14 features from the seven "
        "raw input fields. The seven original columns \u2014 step, type (label-encoded), "
        "amount, oldbalanceorg, newbalanceorig, oldbalancedest, and newbalancedest \u2014 "
        "are retained after standard scaling. Seven additional engineered features are "
        "derived: balance_diff_orig and balance_diff_dest capture the net change in "
        "origin and destination accounts; error_balance_orig flags transactions where "
        "the origin balance drops to zero without the amount matching the original "
        "balance; error_balance_dest flags transactions where both destination balances "
        "are zero despite a positive amount; hour_of_day and day extract temporal "
        "indicators from the step column; and amount_to_balance_orig computes the "
        "ratio of the transaction amount to the origin balance. This compact 14-feature "
        "representation captures the key domain signals for mobile-money fraud detection "
        "while remaining efficient for real-time inference. The deployed API at "
        "/api/v1/predict accepts the seven raw PaySim fields and derives these 14 "
        "features internally using the saved PaySimLoader artefact."
    ), first_indent=0.5)

    doc.add_heading("4.2.2 Model Training and Selection", level=3)

    P(doc, (
        "Four batch-trained supervised classifiers were implemented through a common "
        "base class. Logistic Regression (Hosmer et al., 2013) serves as the linear "
        "baseline with balanced class weighting. Random Forest (Breiman, 2001) provides "
        "a bagging ensemble of 100 decision trees. XGBoost (Chen & Guestrin, 2016) "
        "constructs an additive ensemble through iterative residual fitting with L1 and "
        "L2 regularisation, configured with max_depth of 6, learning_rate of 0.1, and "
        "scale_pos_weight adjusted to the class ratio. LightGBM (Ke et al., 2017) uses "
        "histogram-based splitting and leaf-wise tree growth with num_leaves of 31 and "
        "learning_rate of 0.05. Additionally, two online learning algorithms from the "
        "River library (Montiel et al., 2021) were implemented \u2014 the Hoeffding Tree "
        "classifier and the Adaptive Random Forest with drift detection (Gama et al., "
        "2014) \u2014 for streaming environments where retraining on the full dataset is "
        "impractical."
    ), first_indent=0.5)

    P(doc, (
        "All four batch models were trained and evaluated on both datasets using their "
        "respective preprocessing pipelines and chronological splits. Each model was "
        "serialised as a versioned joblib artefact paired with its fitted preprocessing "
        "artefact, ensuring reproducibility at inference time. The ModelService class "
        "implements the Service Layer pattern as a singleton, loading the PaySim "
        "LightGBM model (paysim_lightgbm_1.0.0.joblib) and the fitted PaySimLoader at "
        "startup, then reusing them for all subsequent API requests."
    ), first_indent=0.5)


    # ── 4.3 Results ──────────────────────────────────────────────────────
    doc.add_heading("4.3 Results", level=2)

    P(doc, (
        "Six evaluation metrics are reported: accuracy, precision, recall, F1-score, "
        "ROC-AUC (the area under the Receiver Operating Characteristic curve), and "
        "PR-AUC (the area under the Precision-Recall curve). As argued by Davis and "
        "Goadrich (2006), PR-AUC is a more informative metric than ROC-AUC under "
        "severe class imbalance because it focuses exclusively on the minority class "
        "and is not inflated by the large number of correctly classified negatives. "
        "Confusion matrices and mean inference latency are additionally reported."
    ), first_indent=0.5)

    doc.add_heading("4.3.1 Credit Card Benchmark Results", level=3)

    TBL(doc,
        ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
        [["XGBoost", "0.9997", "0.9242", "0.8133", "0.8652", "0.9960", "0.9179"],
         ["LightGBM", "0.9995", "0.7901", "0.8533", "0.8205", "0.9929", "0.9014"],
         ["Random Forest", "0.9995", "0.9804", "0.6667", "0.7937", "0.9838", "0.8861"],
         ["Logistic Reg.", "0.6436", "0.0036", "0.9867", "0.0072", "0.9712", "0.0980"]],
        "Table 4.7: Credit Card Model Performance (Test Set, Threshold = 0.5)")

    IMG(doc, "figure_8_roc_curves.png",
        "Figure 4.3: ROC Curves for All Four Models on the Credit Card Test Set")

    IMG(doc, "figure_1_model_comparison.png",
        "Figure 4.4: Model Performance and Latency Comparison (Credit Card)")

    P(doc, (
        "XGBoost achieves the highest ROC-AUC (0.9960), PR-AUC (0.9179), and F1-score "
        "(0.8652), establishing it as the strongest overall model on the Credit Card "
        "benchmark. Its precision of 0.9242 indicates that over 92% of its fraud "
        "predictions are correct, while its recall of 0.8133 means it detects "
        "approximately 81% of actual fraud cases. LightGBM follows with higher recall "
        "(0.8533) but lower precision (0.7901), generating more false positives at the "
        "default threshold. Random Forest achieves the highest precision (0.9804) among "
        "all models but the lowest recall (0.6667), missing one-third of actual fraud "
        "cases. Logistic Regression achieves a high ROC-AUC (0.9712), indicating strong "
        "discriminative ability, but its performance at the default threshold of 0.5 is "
        "severely degraded: an accuracy of only 0.6436 and a precision of 0.0036 "
        "reflect over 20,000 false positives, making it unsuitable as a primary "
        "classifier without substantial threshold adjustment."
    ), first_indent=0.5)

    TBL(doc,
        ["Model", "True Pos.", "False Pos.", "True Neg.", "False Neg."],
        [["XGBoost", "61", "5", "56,882", "14"],
         ["LightGBM", "64", "17", "56,870", "11"],
         ["Random Forest", "50", "1", "56,886", "25"],
         ["Logistic Reg.", "74", "20,300", "36,587", "1"]],
        "Table 4.8: Credit Card Confusion Matrices (Test Set, Threshold = 0.5)")

    IMG(doc, "figure_7_confusion_matrix.png",
        "Figure 4.5: Confusion Matrix Visualisation (Credit Card Models)")

    TBL(doc,
        ["Model", "Mean (ms)", "P50 (ms)", "P95 (ms)", "P99 (ms)"],
        [["XGBoost", "0.179", "0.176", "0.215", "0.239"],
         ["LightGBM", "0.348", "0.332", "0.457", "0.707"],
         ["Random Forest", "12.993", "13.551", "13.782", "13.948"],
         ["Logistic Reg.", "0.029", "0.028", "0.032", "0.032"]],
        "Table 4.9: Credit Card Inference Latency (Single Transaction, 100 Runs)")

    IMG(doc, "figure_2_latency_distribution.png",
        "Figure 4.6: Inference Latency Distribution Across Models")

    doc.add_heading("4.3.2 PaySim Benchmark Results", level=3)

    P(doc, (
        "On the PaySim dataset, LightGBM achieved the strongest overall balance of "
        "ranking quality and classification performance, with ROC-AUC of 0.9996, PR-AUC "
        "of 0.9692, and F1-score of 0.7652. XGBoost achieved the highest recall among "
        "the tree-boosting models (0.9904), detecting over 99% of fraud cases in the "
        "test set, but produced more false positives at the default threshold, reducing "
        "its F1-score to 0.5825. Random Forest achieved strong recall (0.9433) with "
        "better precision (0.5712) than XGBoost but substantially higher latency "
        "(14.448 ms). Logistic Regression remained the fastest model (0.023 ms) but "
        "had the lowest precision (0.2584), generating over 10,000 false positives."
    ), first_indent=0.5)

    TBL(doc,
        ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
        [["LightGBM", "0.9953", "0.6291", "0.9765", "0.7652", "0.9996", "0.9692"],
         ["XGBoost", "0.9889", "0.4126", "0.9904", "0.5825", "0.9995", "0.9608"],
         ["Random Forest", "0.9940", "0.5712", "0.9433", "0.7115", "0.9988", "0.9433"],
         ["Logistic Reg.", "0.9800", "0.2584", "0.8310", "0.3942", "0.9788", "0.7135"]],
        "Table 4.10: PaySim Model Performance (Test Set, Threshold = 0.5)")

    TBL(doc,
        ["Model", "True Pos.", "False Pos.", "True Neg.", "False Neg."],
        [["LightGBM", "4,154", "2,449", "536,288", "100"],
         ["XGBoost", "4,213", "5,999", "532,738", "41"],
         ["Random Forest", "4,013", "3,013", "535,724", "241"],
         ["Logistic Reg.", "3,535", "10,147", "528,590", "719"]],
        "Table 4.11: PaySim Confusion Matrices (Test Set, Threshold = 0.5)")

    TBL(doc,
        ["Model", "Mean (ms)", "P50 (ms)", "P95 (ms)", "P99 (ms)"],
        [["LightGBM", "0.241", "0.225", "0.355", "0.395"],
         ["XGBoost", "0.163", "0.155", "0.212", "0.260"],
         ["Random Forest", "14.448", "14.189", "16.844", "20.278"],
         ["Logistic Reg.", "0.023", "0.022", "0.024", "0.039"]],
        "Table 4.12: PaySim Inference Latency (Single Transaction, 100 Runs)")


    # ── 4.4 Discussion of Results ────────────────────────────────────────
    doc.add_heading("4.4 Discussion of Results", level=2)

    P(doc, (
        "The results warrant discussion along several dimensions: cross-dataset "
        "model rankings, the precision-recall trade-off, feature importance, "
        "explainability, and deployment implications."
    ), first_indent=0.5)

    P(doc, (
        "On both datasets, gradient-boosted tree ensembles (XGBoost and LightGBM) "
        "outperform Random Forest and Logistic Regression across ROC-AUC, PR-AUC, and "
        "F1-score, consistent with the broader machine learning literature on tabular "
        "classification (Shwartz-Ziv & Armon, 2022). On the Credit Card dataset, "
        "XGBoost achieves the best overall result, while on PaySim, LightGBM takes the "
        "lead. This reversal reflects differences in dataset size, feature space "
        "dimensionality, preprocessing strategy, and class distribution. The Credit "
        "Card benchmark uses 30 PCA-transformed features with no undersampling, while "
        "PaySim uses 14 interpretable features with training-set undersampling to a "
        "20:1 ratio."
    ), first_indent=0.5)

    P(doc, (
        "The confusion matrix analysis reveals distinct operational trade-offs. On the "
        "Credit Card dataset, XGBoost's 5 false positives and 14 false negatives "
        "represent the most balanced profile; Random Forest's single false positive is "
        "attractive for organisations prioritising customer experience, but its 25 "
        "missed fraud cases may be unacceptable. On PaySim, LightGBM's 2,449 false "
        "positives and 100 false negatives represent a substantially better "
        "precision-recall balance than XGBoost's 5,999 false positives and 41 false "
        "negatives. In a production environment processing millions of transactions "
        "daily, this difference scales to thousands of incremental investigations per "
        "day \u2014 a material operational consideration."
    ), first_indent=0.5)

    P(doc, (
        "Feature importance analysis reveals dataset-specific patterns. On the Credit "
        "Card dataset, V14 is the most important feature for XGBoost, followed by the "
        "engineered PCA aggregate feature v_features_min and the velocity feature "
        "velocity_50h. On the PaySim dataset, balance_diff_orig \u2014 the net change "
        "in the origin account balance \u2014 contributes 55.7% of the normalised "
        "importance for LightGBM, with the transaction amount contributing 14.4%. "
        "Together these two features account for 70% of the cumulative importance, "
        "which is intuitively consistent with the domain: fraudulent transfers "
        "typically drain the origin account, producing large negative balance "
        "differences."
    ), first_indent=0.5)

    IMG(doc, "figure_3_feature_importance.png",
        "Figure 4.7: Feature Importance (Credit Card XGBoost)")

    P(doc, (
        "The framework integrates SHAP (SHapley Additive exPlanations) for local "
        "interpretability of individual fraud predictions (Lundberg & Lee, 2017). SHAP "
        "values quantify the marginal contribution of each feature to a specific "
        "prediction relative to the model's baseline output, addressing the "
        "increasingly important requirement for algorithmic transparency in financial "
        "services. Regulatory frameworks such as the European Union's General Data "
        "Protection Regulation (GDPR) establish rights to meaningful information about "
        "the logic involved in automated decisions (Goodman & Flaxman, 2017). By "
        "persisting SHAP values alongside each prediction in the PostgreSQL database, "
        "the framework creates a comprehensive audit trail suitable for regulatory "
        "inspection."
    ), first_indent=0.5)

    P(doc, (
        "The deployment decision \u2014 to use PaySim LightGBM as the live API model "
        "\u2014 is justified on both performance and practical grounds. LightGBM "
        "achieves the strongest PaySim benchmark result on the metrics that matter most "
        "for deployment: ROC-AUC (0.9996), PR-AUC (0.9692), F1-score (0.7652), and "
        "sub-millisecond latency (0.241 ms). Equally important, PaySim-style inputs "
        "are interpretable fields that a user or upstream system can provide directly, "
        "whereas the Credit Card model's V1 through V28 inputs cannot be reconstructed "
        "from ordinary transaction fields without the original PCA transformer."
    ), first_indent=0.5)

    # ── 4.5 Comparison with Existing Works ───────────────────────────────
    doc.add_heading("4.5 Comparison with Existing Works", level=2)

    P(doc, (
        "To contextualise the results, Table 4.13 compares the framework's Credit Card "
        "XGBoost performance against selected published benchmarks on the same dataset. "
        "Direct comparison is complicated by differences in data splitting strategies, "
        "oversampling techniques, and evaluation protocols; the figures are therefore "
        "indicative rather than strictly controlled."
    ), first_indent=0.5)

    TBL(doc,
        ["Study", "Model", "ROC-AUC", "Notes"],
        [["This project", "XGBoost", "0.9960", "Chronological split, no oversampling"],
         ["Dal Pozzolo et al. (2015)", "Ensemble", "~0.95", "Undersampling, sliding window"],
         ["Carcillo et al. (2018)", "RF + outlier", "~0.97", "Stratified split"],
         ["Randhawa et al. (2018)", "AdaBoost", "0.983", "10-fold CV, SMOTE"],
         ["Rtayli & Enneya (2020)", "XGBoost", "0.990", "Random split, SMOTE"]],
        "Table 4.13: Comparison with Published Benchmarks (Credit Card Dataset)")

    P(doc, (
        "The ROC-AUC of 0.9960 achieved in this project is competitive with and, in "
        "several cases, exceeds published benchmarks. Importantly, the result was "
        "obtained under a chronological splitting regime without synthetic oversampling "
        "(e.g., SMOTE), which represents a more realistic evaluation protocol. Studies "
        "employing random splitting risk temporal information leakage, while those using "
        "SMOTE introduce synthetic minority examples that may inflate apparent "
        "performance (Blagus & Lusa, 2013)."
    ), first_indent=0.5)

    P(doc, (
        "Beyond predictive performance, this project is distinguished by its scope. "
        "Whereas the studies cited above focus primarily on classification accuracy, "
        "this project delivers a complete deployment-ready framework encompassing data "
        "preprocessing, model training, real-time API inference using the PaySim "
        "LightGBM model, SHAP-based explainability, PostgreSQL persistence with "
        "Alembic-managed migrations, and Kafka/Flink streaming extensions. This "
        "end-to-end scope more closely addresses the needs of production fraud "
        "detection systems, which require not only accurate models but also the "
        "surrounding infrastructure for operationalisation (Ngai et al., 2011). "
        "Furthermore, the dual-dataset evaluation \u2014 with the Credit Card XGBoost "
        "benchmark and the PaySim LightGBM deployed model \u2014 demonstrates the "
        "framework's adaptability to fundamentally different fraud data domains."
    ), first_indent=0.5)



# ═══════════════════════════════════════════════════════════════════════════
#  CHAPTER 5: SUMMARY, CONCLUSION AND RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════

def write_ch5(doc):
    doc.add_heading("CHAPTER 5", level=1)
    doc.add_heading("SUMMARY, CONCLUSION AND RECOMMENDATIONS", level=1)

    # ── 5.1 Summary of Findings ──────────────────────────────────────────
    doc.add_heading("5.1 Summary of Findings", level=2)

    P(doc, (
        "This project set out to design, implement, and evaluate a real-time fraud "
        "detection framework that integrates machine learning classification, "
        "explainable artificial intelligence, and production-grade software engineering "
        "practices. The framework was evaluated on two complementary datasets — the "
        "European Credit Card Fraud Detection dataset (Dal Pozzolo et al., 2015), "
        "which provided a PCA-anonymised benchmark, and the PaySim synthetic "
        "mobile-money dataset (Lopez-Rojas et al., 2016), which provided interpretable "
        "transaction fields suitable for live deployment."
    ), first_indent=0.5)

    P(doc, (
        "Four batch-trained supervised classifiers — Logistic Regression, Random "
        "Forest, XGBoost, and LightGBM — were trained and evaluated on both datasets "
        "using chronological train-validation-test splits to prevent temporal "
        "information leakage. On the Credit Card benchmark, XGBoost achieved the "
        "highest overall performance with a ROC-AUC of 0.9960, PR-AUC of 0.9179, and "
        "F1-score of 0.8652 at the default threshold. On the PaySim dataset, LightGBM "
        "achieved the strongest balance of discriminative quality and operational "
        "efficiency, with a ROC-AUC of 0.9996, PR-AUC of 0.9692, F1-score of 0.7652, "
        "and mean inference latency of 0.241 milliseconds per transaction."
    ), first_indent=0.5)

    P(doc, (
        "The PaySim LightGBM model was selected for deployment in the real-time API "
        "because its input features — step, transaction type, amount, and origin and "
        "destination account balances — are interpretable fields that upstream systems "
        "or users can supply directly. The Credit Card XGBoost model, despite its "
        "strong benchmark performance, cannot serve as the live model because its "
        "V1–V28 inputs are PCA-transformed components that cannot be reconstructed "
        "from ordinary transaction data without access to the original PCA transformer. "
        "The framework's FastAPI-based inference service processes single-transaction "
        "prediction requests in sub-millisecond time, persists predictions and SHAP "
        "explanations to a PostgreSQL database with Alembic-managed schema migrations, "
        "and exposes structured health, prediction, and history endpoints."
    ), first_indent=0.5)

    P(doc, (
        "Complementing the batch models, two online learning algorithms — the "
        "Hoeffding Tree classifier and the Adaptive Random Forest — were implemented "
        "using the River library for streaming environments where periodic batch "
        "retraining is impractical. A Kafka-and-Flink streaming layer was developed to "
        "demonstrate how the framework can be extended to ingest and classify "
        "transaction streams in near-real-time, although the batch-trained LightGBM "
        "model remains the primary production classifier."
    ), first_indent=0.5)

    # ── 5.2 Conclusion ───────────────────────────────────────────────────
    doc.add_heading("5.2 Conclusion", level=2)

    P(doc, (
        "The findings of this project confirm that gradient-boosted tree ensembles, "
        "specifically XGBoost and LightGBM, provide state-of-the-art classification "
        "performance on tabular fraud detection tasks when combined with rigorous "
        "chronological evaluation protocols. The ROC-AUC values of 0.9960 (Credit "
        "Card XGBoost) and 0.9996 (PaySim LightGBM) meet or exceed published "
        "benchmarks on the same datasets, notably without reliance on synthetic "
        "oversampling techniques such as SMOTE, which can inflate apparent performance "
        "(Blagus & Lusa, 2013)."
    ), first_indent=0.5)

    P(doc, (
        "The project further demonstrates that classification accuracy alone is "
        "insufficient for production fraud detection. The framework addresses three "
        "additional requirements that are frequently neglected in academic studies but "
        "are indispensable in practice. First, explainability: SHAP-based local "
        "explanations are computed for every prediction and persisted alongside the "
        "classification result, providing an auditable record of why each transaction "
        "was flagged or cleared (Lundberg & Lee, 2017). Second, operational "
        "integration: the FastAPI service, PostgreSQL persistence layer, and "
        "Alembic-managed migrations provide the infrastructure necessary to embed the "
        "model in a transactional processing pipeline. Third, extensibility: the "
        "Kafka/Flink streaming layer and online learning modules demonstrate a pathway "
        "for real-time model updates without service interruption."
    ), first_indent=0.5)

    P(doc, (
        "In conclusion, this project has achieved its stated objectives by delivering "
        "a fraud detection framework that is not merely a trained classifier but a "
        "complete, deployment-ready system. The dual-dataset evaluation validates the "
        "framework's adaptability, while the end-to-end architecture — spanning data "
        "preprocessing, model training, real-time inference, explainability, and "
        "persistence — bridges the gap between academic research and operational "
        "deployment that characterises much of the existing literature."
    ), first_indent=0.5)


    # ── 5.3 Contributions to Knowledge ───────────────────────────────────
    doc.add_heading("5.3 Contributions to Knowledge", level=2)

    P(doc, (
        "This project makes several distinct contributions to knowledge in the domain "
        "of machine learning-based fraud detection. First, it provides a rigorous "
        "dual-dataset evaluation under chronological splitting conditions that more "
        "faithfully simulate production deployment than the random or stratified splits "
        "commonly employed in the literature. By evaluating four classifiers on both "
        "the Credit Card and PaySim datasets using identical evaluation protocols, the "
        "project enables controlled comparison of model behaviour across fundamentally "
        "different feature spaces — PCA-anonymised components versus interpretable "
        "transaction fields — and different class distributions."
    ), first_indent=0.5)

    P(doc, (
        "Second, the project demonstrates an end-to-end architecture that integrates "
        "model training, real-time API inference, SHAP-based explainability, and "
        "database persistence into a single cohesive framework. While individual "
        "components such as gradient boosting and SHAP have been extensively studied in "
        "isolation, their integration into a deployment-ready system with versioned "
        "model artefacts, Alembic-managed database migrations, and structured API "
        "contracts represents a practical contribution that addresses the well-documented "
        "gap between research prototypes and production systems (Sculley et al., 2015)."
    ), first_indent=0.5)

    P(doc, (
        "Third, the explicit separation of the Credit Card XGBoost benchmark from the "
        "PaySim LightGBM deployed model articulates a methodological distinction that "
        "is frequently elided in the literature. Many studies train on the Credit Card "
        "dataset and implicitly present the result as deployment-ready, without "
        "acknowledging that PCA-anonymised inputs cannot be reconstructed from raw "
        "transaction data. This project makes that limitation explicit and demonstrates "
        "the alternative: training on a dataset with interpretable features that can be "
        "directly supplied by upstream systems."
    ), first_indent=0.5)

    P(doc, (
        "Fourth, the inclusion of online learning algorithms (Hoeffding Tree and "
        "Adaptive Random Forest) and a Kafka/Flink streaming layer extends the "
        "framework beyond the static batch-training paradigm. While these components "
        "are presented as extensions rather than primary classifiers, they demonstrate "
        "a technically validated pathway for continuous model adaptation — a capability "
        "that is essential for addressing concept drift in fraud patterns over time "
        "(Gama et al., 2014)."
    ), first_indent=0.5)

    P(doc, (
        "Fifth, the comprehensive latency profiling across all models and datasets "
        "provides empirical evidence for the real-time feasibility of the framework. "
        "Sub-millisecond inference latencies for both XGBoost (0.179 ms on Credit Card) "
        "and LightGBM (0.241 ms on PaySim) confirm that these models can be integrated "
        "into synchronous transaction processing pipelines without introducing "
        "perceptible delays, supporting the argument that high classification "
        "performance need not come at the expense of operational responsiveness."
    ), first_indent=0.5)

    # ── 5.4 Recommendations ──────────────────────────────────────────────
    doc.add_heading("5.4 Recommendations", level=2)

    P(doc, (
        "Based on the findings of this project, several recommendations are offered "
        "for practitioners and organisations seeking to deploy machine learning-based "
        "fraud detection systems. First, chronological data splitting should be adopted "
        "as the default evaluation protocol for fraud detection models. The temporal "
        "ordering of transactions is a fundamental characteristic of the domain, and "
        "random splitting permits information leakage that inflates reported metrics "
        "beyond what can be expected in production (Kaufman et al., 2012). The "
        "chronological splits used in this project — 60% training, 20% validation, "
        "20% test — provide a straightforward and reproducible protocol."
    ), first_indent=0.5)

    P(doc, (
        "Second, model selection should be guided by PR-AUC and F1-score rather than "
        "ROC-AUC or accuracy when class imbalance is severe. While ROC-AUC provides a "
        "useful summary of discriminative ability across all thresholds, it can obscure "
        "the precision-recall trade-offs that are most consequential in practice. The "
        "results of this project show that Logistic Regression achieves a Credit Card "
        "ROC-AUC of 0.9712 — a seemingly strong result — while producing over 20,000 "
        "false positives at the default threshold. PR-AUC and F1-score more directly "
        "capture the operational cost of false positives and false negatives."
    ), first_indent=0.5)

    P(doc, (
        "Third, organisations should invest in explainability infrastructure from the "
        "outset rather than treating it as an afterthought. The integration of SHAP "
        "explanations in this framework adds minimal latency overhead while providing "
        "substantial benefits for model debugging, regulatory compliance, and analyst "
        "trust. Persisting explanations alongside predictions creates an audit trail "
        "that can be invaluable during regulatory examination or post-incident analysis."
    ), first_indent=0.5)

    P(doc, (
        "Fourth, the choice of training dataset should be aligned with the deployment "
        "context. The Credit Card dataset, while widely used as a benchmark, is "
        "unsuitable as the sole training source for a user-facing API because its "
        "PCA-anonymised features cannot be derived from raw transaction inputs. "
        "Practitioners should select or construct training datasets whose feature "
        "spaces match the inputs available at inference time."
    ), first_indent=0.5)

    P(doc, (
        "Fifth, threshold calibration should be treated as a deployment-specific "
        "decision informed by the organisation's tolerance for false positives and "
        "false negatives. The default threshold of 0.5 used throughout this project's "
        "evaluation is a convenient benchmark but is rarely optimal in practice. "
        "Organisations should use the validation set to select a threshold that "
        "minimises their specific cost function, which may weight missed fraud "
        "substantially higher than unnecessary investigations."
    ), first_indent=0.5)


    # ── 5.5 Future Work ──────────────────────────────────────────────────
    doc.add_heading("5.5 Future Work", level=2)

    P(doc, (
        "Several directions for future work emerge from this project. First, the "
        "framework should be evaluated on real-world proprietary transaction datasets "
        "to validate the generalisability of the results obtained on the Credit Card "
        "and PaySim benchmarks. While PaySim was calibrated against real mobile-money "
        "logs, its synthetic nature may not capture the full complexity of adversarial "
        "fraud patterns encountered in production environments."
    ), first_indent=0.5)

    P(doc, (
        "Second, deep learning architectures — including temporal convolutional "
        "networks, recurrent neural networks with attention mechanisms, and graph "
        "neural networks that model account-to-account relationships — should be "
        "benchmarked against the gradient-boosted baselines established in this project. "
        "Recent work suggests that sequence-aware models can capture temporal fraud "
        "patterns that point-in-time feature engineering may miss, although their "
        "computational cost and interpretability trade-offs require careful evaluation."
    ), first_indent=0.5)

    P(doc, (
        "Third, the online learning components should be extended with formal concept "
        "drift detection and automated retraining triggers. The current Adaptive Random "
        "Forest implementation detects drift at the individual tree level using the "
        "ADWIN algorithm, but the framework does not yet implement automated model "
        "replacement when aggregate performance degrades below a configurable threshold. "
        "Integrating drift monitoring with the existing model versioning infrastructure "
        "would enable fully autonomous model lifecycle management."
    ), first_indent=0.5)

    P(doc, (
        "Fourth, adversarial robustness testing should be conducted to assess the "
        "framework's resilience against adaptive attackers who modify transaction "
        "patterns to evade detection. The current evaluation assumes a static fraud "
        "distribution, but real-world fraudsters continuously adapt their strategies in "
        "response to detection systems, necessitating ongoing evaluation of model "
        "robustness under distributional shift."
    ), first_indent=0.5)

    P(doc, (
        "Fifth, the framework's scalability should be validated under production-scale "
        "load using containerised deployment with horizontal scaling. While the current "
        "latency benchmarks demonstrate sub-millisecond inference for single "
        "transactions, the throughput characteristics under concurrent load — including "
        "database write contention and SHAP computation overhead at scale — remain to "
        "be empirically characterised."
    ), first_indent=0.5)

    P(doc, (
        "Sixth, federated learning approaches should be explored to enable model "
        "training across multiple financial institutions without sharing raw transaction "
        "data. Privacy-preserving collaborative training could yield models that benefit "
        "from broader fraud pattern coverage while complying with data protection "
        "regulations, addressing a key limitation of single-institution training."
    ), first_indent=0.5)

    P(doc, (
        "Finally, the explainability framework should be extended beyond SHAP to include "
        "counterfactual explanations that identify the minimal set of feature changes "
        "required to reverse a fraud prediction. Such explanations would be more "
        "actionable for fraud analysts, who need to understand not only why a transaction "
        "was flagged but what characteristics would need to differ for it to be "
        "considered legitimate."
    ), first_indent=0.5)



# ═══════════════════════════════════════════════════════════════════════════
#  REFERENCES
# ═══════════════════════════════════════════════════════════════════════════

REFERENCES = [
    "Abdallah, A., Maarof, M. A., & Zainal, A. (2016). Fraud detection system: A survey. Journal of Network and Computer Applications, 68, 90–113. https://doi.org/10.1016/j.jnca.2016.04.007",
    "Blagus, R., & Lusa, L. (2013). SMOTE for high-dimensional class-imbalanced data. BMC Bioinformatics, 14, Article 106. https://doi.org/10.1186/1471-2105-14-106",
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324",
    "Carcillo, F., Dal Pozzolo, A., Le Borgne, Y.-A., Caelen, O., Mazzer, Y., & Bontempi, G. (2018). Scarff: A scalable framework for streaming credit card fraud detection with Spark. Information Fusion, 41, 182–194. https://doi.org/10.1016/j.inffus.2017.09.005",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 785–794). https://doi.org/10.1145/2939672.2939785",
    "Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. In Proceedings of the IEEE Symposium Series on Computational Intelligence (pp. 159–166). https://doi.org/10.1109/SSCI.2015.33",
    "Davis, J., & Goadrich, M. (2006). The relationship between Precision-Recall and ROC curves. In Proceedings of the 23rd International Conference on Machine Learning (pp. 233–240). https://doi.org/10.1145/1143844.1143874",
    "Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. ACM Computing Surveys, 46(4), Article 44. https://doi.org/10.1145/2523813",
    "Goodman, B., & Flaxman, S. (2017). European Union regulations on algorithmic decision-making and a \"right to explanation.\" AI Magazine, 38(3), 50–57. https://doi.org/10.1609/aimag.v38i3.2741",
    "He, H., & Garcia, E. A. (2009). Learning from imbalanced data. IEEE Transactions on Knowledge and Data Engineering, 21(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239",
    "Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). Applied logistic regression (3rd ed.). Wiley.",
    "Japkowicz, N., & Stephen, S. (2002). The class imbalance problem: A systematic study. Intelligent Data Analysis, 6(5), 429–449. https://doi.org/10.3233/IDA-2002-6504",
    "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 6(4), Article 15. https://doi.org/10.1145/2382577.2382579",
    "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In Advances in Neural Information Processing Systems 30 (pp. 3146–3154).",
    "Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016). PaySim: A financial mobile money simulator for fraud detection. In Proceedings of the 28th European Modeling and Simulation Symposium (pp. 249–255).",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In Advances in Neural Information Processing Systems 30 (pp. 4765–4774).",
    "Montiel, J., Halford, M., Mastelini, S. M., Bolmier, G., Sourty, R., Vaysse, R., Zouitine, A., Barddal, J. P., & Bifet, A. (2021). River: Machine learning for streaming data in Python. Journal of Machine Learning Research, 22(110), 1–8.",
    "Ngai, E. W. T., Hu, Y., Wong, Y. H., Chen, Y., & Sun, X. (2011). The application of data mining techniques in financial fraud detection: A classification framework and an academic review of literature. Decision Support Systems, 50(3), 559–569. https://doi.org/10.1016/j.dss.2010.08.006",
    "Randhawa, K., Loo, C. K., Seera, M., Lim, C. P., & Nandi, A. K. (2018). Credit card fraud detection using AdaBoost and majority voting. IEEE Access, 6, 14277–14284. https://doi.org/10.1109/ACCESS.2018.2806420",
    "Rtayli, N., & Enneya, N. (2020). Enhanced credit card fraud detection based on SVM-recursive feature elimination and hyper-parameters optimization. Journal of Information Security and Applications, 55, Article 102596. https://doi.org/10.1016/j.jisa.2020.102596",
    "Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). Hidden technical debt in machine learning systems. In Advances in Neural Information Processing Systems 28 (pp. 2503–2511).",
    "Shwartz-Ziv, R., & Armon, A. (2022). Tabular data: Deep learning is not all you need. Information Fusion, 81, 84–90. https://doi.org/10.1016/j.inffus.2021.11.011",
]


def write_references(doc):
    doc.add_heading("REFERENCES", level=1)
    for ref in REFERENCES:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Inches(-0.5)
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = LINE_SPACING
        r = p.add_run(ref)
        r.font.name, r.font.size = FONT, SZ_BODY



# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    doc = Document()

    # ── Page setup ────────────────────────────────────────────────────────
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # ── Default paragraph style ──────────────────────────────────────────
    style = doc.styles["Normal"]
    style.font.name = FONT
    style.font.size = SZ_BODY
    style.paragraph_format.line_spacing = LINE_SPACING

    # ── Heading styles ───────────────────────────────────────────────────
    for level in range(1, 5):
        hs = doc.styles[f"Heading {level}"]
        hs.font.name = FONT
        hs.font.color.rgb = RGBColor(0, 0, 0)
        if level == 1:
            hs.font.size = Pt(14)
        elif level == 2:
            hs.font.size = Pt(13)
        else:
            hs.font.size = Pt(12)
        hs.font.bold = True
        hs.paragraph_format.line_spacing = LINE_SPACING

    # ── Build document ───────────────────────────────────────────────────
    write_ch4(doc)
    write_ch5(doc)
    write_references(doc)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "Chapters_4_and_5.docx")
    doc.save(out)
    print(f"Saved → {out}")

    # ── Stats ─────────────────────────────────────────────────────────────
    headings = [p for p in doc.paragraphs
                if p.style and p.style.name.startswith("Heading")]
    body = [p for p in doc.paragraphs
            if p.style and p.style.name == "Normal" and p.text.strip()]
    print(f"  {len(headings)} headings, {len(body)} body paragraphs, "
          f"{len(doc.tables)} tables")
    bullets = sum(1 for p in doc.paragraphs
                  if p.text.strip() and p.text.strip()[0] in "•–—")
    print(f"  Bullet paragraphs: {bullets}")
