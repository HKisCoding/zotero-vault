# Paper Review: A Causal Framework for Estimating Heterogeneous Effects of On-Demand Tutoring

**Authors:** Kirk Vanacore (Cornell), Danielle R. Thomas (CMU), Digory Smith and Bibi Groot (Eedi Labs), Justin Reich (MIT), René Kizilcec (Cornell)
**Source:** arXiv:2602.19296v2 [cs.HC], 28 May 2026. <https://arxiv.org/pdf/2602.19296>
**Setting:** Eedi, an adaptive maths platform for middle school, with on-demand one-to-one human tutoring by text chat.

---

## 1. Summary

The paper asks a question at the level of a single session: *when a student requests a human tutor in the middle of a problem, does that session improve how they do straight afterwards?* The authors also ask *for which sessions and for which students* the effect is larger.

The central difficulty is **self-selection under time-varying confounding**. Students ask for help exactly when they are struggling, so a naive comparison of tutored and non-tutored attempts makes tutoring look harmful. To handle this, the paper builds a three-stage observational pipeline:

1. **Analytic sample construction.** Tutored attempts are matched to comparable control attempts, and a separate hold-out group is kept apart.
2. **Deep Knowledge Tracing (DKT).** An LSTM trained on the hold-out group summarises each student's *current* latent knowledge state just before the tutoring decision. That state is the confounder.
3. **Causal forest (grf) with AIPW.** This gives doubly robust ATE and ATT estimates, plus a CATE for every session. The CATEs are then regressed on moderators to explain the heterogeneity.

**Headline findings** (about 5,163 treated sessions and 91,449 control attempts):

| Outcome | ATE | ATT |
|---|---|---|
| Immediate performance (next problem correct) | **+4.01 pp** (2.51, 5.51) | +3.98 pp |
| Near transfer (first problem on the next skill) | **+2.73 pp** (1.12, 4.35) | +2.65 pp |

- **Heterogeneity is large.** Session CATEs range from −20.6 to +20.0 pp (SD 3.5 pp), so some sessions help a lot and others hurt.
- **Session drivers:**
  - Moderate session length (Q3 by message count) beats short sessions, with diminishing returns beyond that.
  - The number of prior tutoring sessions rises monotonically with effect size.
  - The share of words the student writes has little or no link to impact, which goes against classic accounts of tutoring.
- **Student drivers:**
  - Lower prior mastery means a larger effect (β = −1.87 pp per SD of DKT mastery).
  - Low-SES students (eligible for Pupil Premium) benefit slightly less, and for them the link between mastery and impact is flatter.
- **Robustness:** the estimates hold up to external covariates, a broader "washout" control group (which shrinks the effect to 2.17 pp, still positive), propensity trimming, and Cinelli–Hazlett sensitivity analysis. To explain the effect away, an unmeasured confounder would need to be about 3× stronger than the strongest observed predictor.

---

## 2. End-to-End Flow: Input → Model → Causal Analysis → Output

```mermaid
flowchart TD
    subgraph IN["1 · Inputs (raw logs)"]
        A1["ALS interaction logs<br/>852k problem attempts, 2,585 students<br/>(treatment arm of a school-level RCT)"]
        A2["Tutor chat logs<br/>messages, duration, talk share"]
        A3["Contextual data (robustness only)<br/>NWEA MAP RIT, gender, PPF/SES, school"]
    end

    subgraph SAMP["2 · Analytic sample construction"]
        S1["Treatment sample<br/>attempt with a tutoring request<br/>1,221 students · 5,163 sessions"]
        S2["Never-treated students<br/>(randomly split)"]
        S3["DKT hold-out<br/>676 students · 197k attempts"]
        S4["Control sample<br/>665 students · 91k attempts<br/>same 1,466 problems as treated"]
        S2 --> S3
        S2 --> S4
    end

    subgraph KT["3 · Knowledge-state model (confounder encoder)"]
        K1["DKT: item embedding → LSTM (h=50) → sigmoid<br/>trained on hold-out only · AUC 0.72"]
        K2["Covariates X per observation, taken just before the intervention:<br/>50-dim hidden state H1..H50<br/>P(correct) on the current and next problem<br/>cumulative accuracy"]
        K1 --> K2
    end

    subgraph CF["4 · Causal estimation (grf causal forest)"]
        C1["Nuisance forests<br/>m̂(X)=E[Y|X] · ê(X)=P(Z=1|X)"]
        C2["Robinson residualisation<br/>Ỹ = Y − m̂(X), Z̃ = Z − ê(X)"]
        C3["Causal forest: Ỹ = τ(X)·Z̃ + ε<br/>500 trees, honest, clustered by student"]
        C4["AIPW scores → ATE / ATT (doubly robust)"]
        C1 --> C2 --> C3 --> C4
    end

    subgraph ROB["5 · Robustness and sensitivity"]
        R1["+ external covariates"]
        R2["Washout control sample"]
        R3["Placebo outcome (problem t−3)"]
        R4["Propensity spec + trimming"]
        R5["Omitted-variable sensitivity (RV)"]
    end

    subgraph HET["6 · Heterogeneity analysis"]
        H1["Session CATE τ̂ᵢ"]
        H2["Mixed model: τ̂ᵢ = β₀ + β₁·Moderator + μ_student + εᵢ<br/>quartiles + Tukey HSD"]
        H1 --> H2
    end

    subgraph OUT["7 · Outputs"]
        O1["ATE/ATT: +4.0 pp next problem, +2.7 pp next skill"]
        O2["Session-level effect estimates (−20 to +20 pp)"]
        O3["Drivers: session length, prior sessions,<br/>prior mastery × SES"]
    end

    A1 --> SAMP
    S1 --> K2
    S4 --> K2
    S3 --> K1
    K2 --> C1
    C3 --> H1
    C4 --> O1
    A2 --> H2
    A3 --> R1
    A3 --> H2
    C4 --> ROB
    H1 --> O2
    H2 --> O3
```

### 2.1 Inputs

| Input | Role in the pipeline |
|---|---|
| ALS problem-attempt logs (student, item, correctness, order) | Source of treatment, outcomes and DKT training sequences |
| Tutoring-session flag on an attempt | Treatment Z ∈ {0, 1} (the student *requested* tutoring) |
| Tutor chat logs (messages, duration, words per speaker) | Moderators for the heterogeneity analysis only. Never used as covariates, because they are post-treatment |
| NWEA MAP RIT, gender, Pupil Premium (SES), school ID | Used only in a robustness check and as student moderators. The primary model uses only data from the platform |

### 2.2 Unit, treatment and outcomes

- **Unit:** one problem attempt (one tutoring session for a treated unit).
- **Treatment Z:** the student requested a human tutor on this problem.
- **Outcomes Y**, both binary correctness:
  - *Immediate performance:* the next problem the student attempts without help.
  - *Near transfer:* the first problem on the next skill (knowledge component).
- **Placebo outcome:** the problem three items before the intervention. Tutoring cannot affect it, so its true effect is zero.

### 2.3 Sample design (an identification device, not just cleaning)

- **Treated:** only the attempts where tutoring happened. A treated student's other, untutored attempts are dropped.
- **Control:** only students who **never** received tutoring, to avoid SUTVA spillover from earlier sessions.
- **Overlap:** only the 1,466 problems where at least one student received tutoring are kept, so treated and control units face the same items.
- **Hold-out:** never-treated students are randomly split into a DKT hold-out and a control group. The DKT model never sees the units it later scores. This follows the *Rebar* logic of Sales, Hansen and Rowan (2018): predictions from an external model serve as covariates without overfitting.

### 2.4 Model: Deep Knowledge Tracing as a confounder encoder

- **Architecture:** Piech-style DKT in PyTorch. Item embedding → LSTM with a hidden size of 50 → sigmoid predicting next-item correctness.
- **Training data:** 197,332 attempts, 7,485 problems, 1,598 knowledge components.
- **Out-of-sample performance:** AUC 0.72 on the control sample.
- **Why it matters causally:** the key confounder is the student's *evolving* knowledge at the moment of the request. A static pre-test cannot capture that. The 50-dim hidden state taken **just before** the intervention is a point-in-time, high-dimensional proxy for it.
- **Features passed to the causal model:**
  - H1..H50
  - DKT predicted P(correct) on the current problem and on the next (outcome) problem
  - cumulative historical accuracy

### 2.5 Causal analysis

**Framework:** potential outcomes with **strong ignorability**, Y(0), Y(1) ⊥ Z | X, plus overlap and SUTVA.

**Estimator:** Generalized Random Forests (`grf`, R), using the Robinson / R-learner decomposition:

1. Fit nuisance regression forests for the outcome, m̂(X) = E[Y | X], and the propensity, ê(X) = P(Z = 1 | X).
2. Residualise: Ỹᵢ = Yᵢ − m̂(Xᵢ) and Z̃ᵢ = Zᵢ − ê(Xᵢ). These are Neyman-orthogonal signals.
3. Fit a causal forest for Ỹᵢ = τ(Xᵢ)·Z̃ᵢ + εᵢ, which gives τ̂(x) = E[Y(1) − Y(0) | X = x].
   - Settings: 500 trees, honest splitting, and hyperparameters tuned by cross-validation.
   - **Clustered by student,** so that one student's attempts all fall in the same subsample and no student's prediction uses their own data.
4. Aggregate with **AIPW** scores into the ATE, and restrict to treated units for the ATT:

   τ̂_ATE = (1/n) Σᵢ [ τ̂(Xᵢ) + (Zᵢ − ê(Xᵢ)) / (ê(Xᵢ)(1 − ê(Xᵢ))) · (Yᵢ − m̂_{Zᵢ}(Xᵢ)) ]

   The estimate is doubly robust: it stays consistent if either the outcome model or the propensity model is correct.

**Overlap diagnostics:** ê ranges from 0.03 to 0.89, with most mass between 0.05 and 0.20. Trimming the tails does not change the results.

**Why a causal forest here:** the authors give three reasons.
- It performs well under *targeted selection*, where treatment depends on the predicted outcome.
- Honesty supports valid inference.
- It gives CATEs over a high-dimensional covariate space directly, which the 50-dim DKT state needs.

**Heterogeneity analysis:**
- The session CATEs τ̂ᵢ become the dependent variable in a linear mixed model with a student random intercept.
- Moderators are entered as quartiles and compared with Tukey HSD.
- The authors prefer this to grf's best linear projection because their moderators (chat-session features, SES) are *not* in the forest's covariate set.

### 2.6 Robustness and sensitivity suite

| Check | What it tests | Result |
|---|---|---|
| Add external covariates (RIT, gender, PPF, school) | Do the DKT features already capture the confounding? | ATE 3.93 pp, essentially unchanged |
| Washout control (earlier tutees, no session in the last 2 skills) | Bias from defining controls as never-treated | ATE 2.17 pp: smaller, still significant |
| Placebo outcome (problem t−3) | Residual confounding or misspecification | −1.67 pp, not significant after Bonferroni. The negative sign suggests the main effect, if biased, is *under*estimated |
| Propensity model spec + trimming | Sensitivity to ê(X) and limited overlap (Crump et al.) | A random-forest propensity gives the best balance. Trimming leaves estimates unchanged |
| Robustness Value (Cinelli & Hazlett 2020) | Unmeasured confounding, e.g. motivation | A confounder would need about 3× the partial R² of the strongest observed covariate |

### 2.7 Outputs

1. **Average effects:** doubly robust ATE and ATT for the two proximal outcomes.
2. **Session-level effect estimates** (CATEs) for every tutoring session. Immediate-performance and near-transfer CATEs correlate at r = 0.46, so the next-problem CATE is a partial *surrogate* for transfer.
3. **Drivers of effectiveness:**
   - Session length: Q3 is best, with diminishing returns.
   - Prior tutoring experience: more is better, monotonically.
   - Student talk share: little effect.
   - Prior mastery: lower mastery means a larger effect, and the gradient is weaker for low-SES students.

---

## 3. Critical Appraisal

**Strengths**

- **A clean separation of roles.** DKT encodes the confounder, the forest estimates the effect, and a second-stage model explains the effect. Each part can be swapped out, for example DKT for SAKT or the forest for DML.
- **Leakage control.** The DKT hold-out and the clustering by student both keep the model from scoring units it learned from.
- **An honest robustness section** that reports a near-miss placebo instead of hiding it.
- **Session-level effects** let the authors evaluate the *quality* of tutoring, not only its average value. That makes the framework a candidate for evaluating AI tutors.

**Weaknesses and open questions**

- **Ignorability rests on the logs.** Motivation, affect and teacher prompting are unobserved. The RV analysis bounds this risk but does not remove it.
- **The placebo is borderline.** The table shows a placebo CI of (−3.10, −0.24), which excludes zero. It is called non-significant only after Bonferroni correction, so the displayed CIs appear unadjusted. Residual selection, in the direction of lower baseline performance among treated students, is plausible.
- **The control definition matters.** Moving from never-treated controls to washout controls roughly halves the ATE (4.0 → 2.2 pp). Never-treated students may differ systematically from those who seek help.
- **Treatment is binary and request-based.** The effect is that of *requesting* tutoring, and it mixes in session quality. The moderators that come after treatment (length, talk share) are associational, not causal, and longer sessions may reflect harder misconceptions.
- **Outcomes are short-horizon.** Only the next problem and the next skill are measured, with no long-term learning.
- **Positivity is thin.** Most propensities sit between 0.05 and 0.20, so effective sample sizes in the high-ê regions are small, and the extreme CATEs (±20 pp) are probably noisy.
- **Small reporting inconsistencies:**
  - The robustness CIs in the text and in Table 3 disagree: external covariates are [2.73, 5.51] in the text vs (2.49, 5.37) in the table, and washout is [1.17, 6.16] vs (1.17, 3.16).
  - The abstract rounds the near-transfer effect to about 3 pp, while the estimate is 2.73 pp.
- **The Figure 1 pipeline diagram cannot be extracted as text.** The flow above is rebuilt from Section 5.

---

## 4. Relevance to the What-If Simulation and Recommendation Architecture

This paper is a worked instance of the **causal layer** in our architecture (Section 8 of the Claude Doc, and the Excalidraw diagram):

| Our architecture | This paper |
|---|---|
| Current state **s** | DKT hidden state H1..H50 plus cumulative accuracy (a learned state encoder) |
| Control factor **c** | Binary: request tutoring or not (Z) |
| Noise factors **n** | Unobserved: motivation, teacher practice (bounded by the RV) |
| Causal layer: effect identification | Ignorability given the DKT state; causal forest; AIPW |
| Refutation | Placebo outcome, washout sample, external covariates, Robustness Value |
| What-if simulator P(Y \| do(c), s) | τ̂(x) per session: the predicted lift if this student, in this state, gets tutoring |
| Recommendation / targeting | Implied but not built: send tutoring to students with low mastery and high CATE |
| Surrogate outcome | Next-problem CATE as a proxy for near transfer (r = 0.46) |

**Takeaways for our pipeline**

1. **Use a learned sequence model as the state encoder for s.** It gives the adjustment set a time-varying, point-in-time confounder representation. Train it on a disjoint hold-out, as Rebar does.
2. **Define control units with care.** Never-treated vs washout controls changes the effect size materially. Treat the control definition as a sensitivity axis.
3. **Keep variables that come after treatment out of X.** Use them only as moderators of the estimated CATEs, and label those findings as associational.
4. **Ship a refutation suite with each estimate:** a placebo outcome, a propensity-trimming check, and an RV analysis.
5. **To extend this into an optimizer,** the binary c would need to become a richer intervention: tutor type, session length policy or timing. That would mean a policy-learning step on top of the CATEs, which the paper does not take.
