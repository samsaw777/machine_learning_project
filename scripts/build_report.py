import sys
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

OUT = sys.argv[1]
BODY = float(sys.argv[2]) if len(sys.argv) > 2 else 8.4
NAVY = colors.HexColor("#1f3a5f")
STRIPE = colors.HexColor("#f2f5f9")
HILITE = colors.HexColor("#fde8e4")

title = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=14, leading=17, alignment=TA_CENTER, spaceAfter=2)
sub = ParagraphStyle("s", fontName="Helvetica", fontSize=7.6, leading=10, alignment=TA_CENTER, spaceAfter=4)
h = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=9.4, leading=12, textColor=NAVY, spaceBefore=6, spaceAfter=2)
body = ParagraphStyle("b", fontName="Helvetica", fontSize=BODY, leading=BODY * 1.27, spaceAfter=2.5)
bullet = ParagraphStyle("bl", parent=body, leftIndent=10, bulletIndent=2, spaceAfter=1.2)
cap = ParagraphStyle("c", fontName="Helvetica-Oblique", fontSize=7, leading=8.6, spaceBefore=1.5, spaceAfter=6)
cell = ParagraphStyle("cell", fontName="Helvetica", fontSize=7.3, leading=8.9)
bcell = ParagraphStyle("bcell", parent=cell, fontName="Helvetica-Bold")
hcell = ParagraphStyle("hcell", fontName="Helvetica-Bold", fontSize=7.1, leading=8.6, textColor=colors.white)


def P(t, s=body):
    return Paragraph(t, s)


def B(t):
    return Paragraph(t, bullet, bulletText="•")


def table(rows, widths, bold_first=False, highlight=()):
    data = [[Paragraph(c, hcell) for c in rows[0]]]
    for r in rows[1:]:
        data.append([Paragraph(c, bcell if (bold_first and j == 0) else cell) for j, c in enumerate(r)])
    t = Table(data, colWidths=widths)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.3), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for i in range(2, len(data), 2):
        st.append(("BACKGROUND", (0, i), (-1, i), STRIPE))
    for (r, c) in highlight:
        st.append(("BACKGROUND", (c, r), (c, r), HILITE))
    t.setStyle(TableStyle(st))
    return t


LM = 46
W = letter[0] - 2 * LM
GAP = 12
HALF = (W - GAP) / 2


def pair(left, right):
    """Place two [table, caption] blocks side by side."""
    t = Table([[left, "", right]], colWidths=[HALF, GAP, HALF])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return t


s = [P("Checkpoint Report: Investigating CatBoost’s Ordered Target Statistics", title),
     P("Reference paper: Prokhorenkova et al., <i>CatBoost: Unbiased Boosting with Categorical Features</i> (NeurIPS 2018)", sub)]

# 1. Objective
s += [P("1. Project Objective", h),
      P("My project investigates how CatBoost reduces target leakage and prediction shift for categorical features: when a category is "
        "replaced by its mean training label, each training row’s encoding includes its own label. For this checkpoint, I focused on "
        "ordered target statistics, comparing them with naive and out-of-fold (OOF) target encoding, especially for rare and unseen categories.")]

# 2. Setup
s += [P("2. Implementation and Experimental Setup", h),
      table([["Component", "Details"],
             ["Encoders", "Smoothed mean enc(c) = (Σy + a·p) / (n<sub>c</sub> + a), p = 0.5, a = 10. <b>Naive:</b> all training rows, "
                          "including the row itself. <b>OOF:</b> the other 4 folds of a 5-fold split. <b>Ordered:</b> only earlier rows "
                          "in one random permutation. Test rows use the full-training mapping; unseen levels get p."],
             ["Downstream model", "Same HistGradientBoostingClassifier (HGB) for every encoder: 300 iterations, lr 0.05, 31 leaves, no early stopping."],
             ["Reference system", "Native CatBoost 1.2.10, Ordered boosting, depth 6, early stopping on validation."],
             ["Adult Census", "48,842 rows; 6 numeric + 8 categorical features; 26,048 train / 6,513 val / 16,281 official test."],
             ["Synthetic", "10,000 / 5,000 / 5,000 rows; logit = −0.5 + b<sub>c</sub> + x1, Zipf-distributed categories. Sweeps: "
                           "levels 50–8,000, label flips 0–0.4 (train/val only), unseen test levels 0–0.5, random-label null check."],
             ["Evaluation", "ROC-AUC and log loss, mean of seeds 42, 43, 44; 36 unit tests for leakage and reproducibility."]],
            [W * 0.15, W * 0.85], bold_first=True)]

# 3. Results
s += [P("3. Preliminary Results", h),
      table([["Method", "Adult test AUC", "Adult test log loss", "Null test log loss", "40% noise test AUC", "Unseen-level AUC"],
             ["Naive TE + HGB", "0.9265", "0.2778", "2.0880", "0.5835", "0.6018"],
             ["OOF TE + HGB", "0.9263", "0.2784", "0.7162", "0.5984", "0.6658"],
             ["Ordered TE + HGB", "0.9257", "0.2801", "0.7205", "0.6017", "0.6672"],
             ["CatBoost (Ordered)", "0.9293", "0.2733", "0.6931", "0.7472", "0.6837"]],
            [W * 0.22] + [W * 0.156] * 5, bold_first=True, highlight=[(1, 3)]),
      P("Table 1. Headline results (mean of 3 seeds). Higher AUC and lower log loss are better. Unseen-level AUC is on test rows "
        "whose category never appeared in training (unseen fraction 0.3). CatBoost is a system-level reference, not a same-model comparison.", cap)]

c4 = HALF * 0.25
o4 = (HALF - c4) / 3
null_t = [table([["Method", "Train AUC", "Test AUC", "Test log loss"],
                 ["Naive", "0.9852", "0.5053", "2.0880"],
                 ["OOF", "0.8443", "0.5009", "0.7162"],
                 ["Ordered", "0.8275", "0.5008", "0.7205"],
                 ["CatBoost", "—", "0.5007", "0.6931"]],
                [c4, o4, o4, o4], bold_first=True, highlight=[(1, 1), (1, 3)]),
          P("Table 2. Null check: random labels, no signal. A constant 0.5 prediction scores log loss 0.6931.", cap)]
adult_t = [table([["Method", "Train (own enc.)", "Train (test map)", "Test AUC"],
                  ["Naive", "0.9568", "0.9568", "0.9265"],
                  ["OOF", "0.9603", "0.9489", "0.9263"],
                  ["Ordered", "0.9661", "0.9413", "0.9257"],
                  ["CatBoost", "—", "0.9395", "0.9293"]],
                 [c4, o4, o4, o4], bold_first=True),
           P("Table 3. Adult AUC: training rows scored with their own training-time encodings vs. the test-time mapping.", cap)]
s += [pair(null_t, adult_t), Spacer(1, 6)]

c6 = HALF * 0.22
o6 = (HALF - c6) / 5
rare_t = [table([["Levels", "Naive", "OOF", "Ordered", "CatBoost", "Oracle"],
                 ["50", "0.7814", "0.8528", "0.8515", "0.8659", "0.8715"],
                 ["500", "0.7545", "0.8331", "0.8286", "0.8453", "0.8678"],
                 ["2,000", "0.7331", "0.8058", "0.8077", "0.8251", "0.8590"],
                 ["8,000", "0.7133", "0.7855", "0.7902", "0.8084", "0.8584"]],
                [c6] + [o6] * 5, bold_first=True),
          P("Table 4. Rarity sweep, test AUC. More levels means rarer categories; the oracle scores the true probabilities.", cap)]
sub_t = [table([["Group", "Naive", "OOF", "Ordered", "CatBoost", "Oracle"],
                ["Frequent", "0.7766", "0.8408", "0.8449", "0.8598", "0.8688"],
                ["Rare (1–10)", "0.6870", "0.7400", "0.7405", "0.7682", "0.8447"],
                ["Unseen", "0.6018", "0.6658", "0.6672", "0.6837", "0.8535"]],
               [c6] + [o6] * 5, bold_first=True),
         P("Table 5. Test AUC by how often a row’s category appeared in training (30% unseen levels).", cap)]
s += [pair(rare_t, sub_t), Spacer(1, 2)]

s += [P("<b>Key takeaways</b>", ParagraphStyle("kt", parent=body, spaceBefore=4)),
      B("Naive encoding leaks: under random labels it reaches train AUC 0.9852 but test log loss 2.0880 (Table 2). AUC alone hides this."),
      B("Naive was worst at all 13 synthetic sweep points; OOF and ordered stayed within 0.0074 AUC of each other, inside seed noise (sd ≈ 0.02–0.03)."),
      B("On Adult the three encoders tie (spread 0.0008); CatBoost is 0.002–0.003 higher, but not best on log loss at noise 0.1–0.3.")]

# 4. Limitations
s += [P("4. Observations and Limitations", h),
      B("<b>Ordered vs. OOF:</b> avoiding self-label leakage helped, but ordered encoding did not consistently beat OOF."),
      B("<b>Adult is too easy:</b> only ~18 test rows fall in rare levels (≤10 training rows) and none are unseen."),
      B("<b>CatBoost is confounded:</b> it early-stops on validation (827–989 iterations vs. HGB’s fixed 300), uses 4 permutations, "
        "category combinations and several priors, so its gains can’t be credited to ordered statistics alone."),
      B("<b>Scope:</b> 3 seeds, one synthetic generator, fixed prior p = 0.5 (Adult’s base rate ≈ 0.24), one ordered permutation.")]

# 5. Next steps
s += [P("5. Next Steps", h),
      B("Run CatBoost Plain vs. Ordered (and <i>max_ctr_complexity</i> = 1) with everything else fixed, to isolate ordered boosting."),
      B("Match early stopping across HGB and CatBoost; test a base-rate prior, other smoothing values and multiple permutations."),
      B("Add a real high-cardinality dataset from the paper (e.g., Amazon) to test rare and unseen effects beyond synthetic data.")]

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=LM, rightMargin=LM, topMargin=38, bottomMargin=36,
                        title="Checkpoint Report: CatBoost Ordered Target Statistics")
doc.build(s)
