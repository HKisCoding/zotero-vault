# Causal Inference and Its Role in Machine Learning: A Brief Overview

## Abstract

Contemporary machine learning (ML) systems are predominantly optimised to capture statistical associations within an observed data distribution. Such associational models, however powerful in predictive tasks, are ill-equipped to answer interventional and counterfactual questions—*what would happen if* a policy, treatment, or input were deliberately altered. Causal inference provides the formal apparatus for posing and answering these questions. This overview first establishes the core vocabulary of causal inference—the roles that variables play in a causal system (treatment, outcome, confounder, mediator, collider, instrument, surrogate, and related constructs), the estimands of interest, and the principal sources of bias. It then synthesises the two dominant frameworks—the Neyman–Rubin potential outcomes framework and Pearl's structural causal model—articulates the identifying assumptions under which causal quantities may be recovered from data, and surveys estimation strategies that integrate flexible ML estimators. We delineate four domains in which causal reasoning materially extends the capabilities of ML: (i) heterogeneous treatment effect estimation, (ii) robustness and out-of-distribution generalisation, (iii) explainability and algorithmic fairness, and (iv) what-if simulation and decision optimisation. Finally, we propose a canonical, stage-wise workflow for constructing a causal ML pipeline, from question formulation through refutation and deployment, and conclude by identifying persistent methodological challenges.

**Keywords:** causal inference, potential outcomes, structural causal models, confounding, surrogate outcomes, double machine learning, heterogeneous treatment effects, counterfactual reasoning, decision optimisation

---

## 1. Introduction

Supervised learning estimates conditional distributions of the form $P(Y \mid X)$. Under the assumption that training and deployment data are drawn independently from an identical distribution, this quantity suffices for prediction. Yet many substantive questions in science, policy, and operations are not predictive but *interventional*: an educator wishes to know whether a tutoring programme raises attainment, not merely whether participation is correlated with higher scores. Because observational associations conflate causal effects with confounding, selection, and reverse causation, a model that predicts well may nevertheless prescribe poorly (Hernán & Robins, 2020; Pearl, 2009).

Pearl and Mackenzie's "ladder of causation" formalises this distinction across three rungs of increasing inferential demand:

| Rung              | Query type | Canonical expression | Example question                                                                    |
| ----------------- | ---------- | -------------------- | ----------------------------------------------------------------------------------- |
| 1. Association    | Seeing     | $P(y \mid x)$        | Do students who attend tutoring score higher?                                       |
| 2. Intervention   | Doing      | $P(y \mid do(x))$    | What would scores be if we *assigned* tutoring?                                     |
| 3. Counterfactual | Imagining  | $P(y_x \mid x', y')$ | Would *this* student, who did not attend and failed, have passed had they attended? |

Standard ML operates at the first rung. Causal inference supplies the assumptions, representations, and estimators required to ascend to the second and third.

## 2. Core Terminology

Causal inference relies on a specialised vocabulary in which a variable's *role* is defined not by its statistical properties but by its position in the causal structure relative to the treatment and outcome. The same variable may therefore be a confounder in one analysis and a mediator in another. To ground the definitions, we adopt a running example throughout: *estimating the effect of enrolment in an after-school tutoring programme on students' end-of-year mathematics attainment.*

### 2.1 A Running Example as a Causal Graph

```mermaid
graph LR
    P["Prior attainment (confounder)"] --> T["Tutoring enrolment (treatment)"]
    P --> Y["End-of-year maths score (outcome)"]
    S["Socio-economic status (confounder)"] --> T
    S --> Y
    Z["Lottery offer / distance to centre (instrument)"] --> T
    T --> H["Homework completion (mediator)"]
    H --> Y
    T --> Y
    T --> G["Selection into advanced track (collider)"]
    Y --> G
    Y --> L["University entry (long-term outcome)"]
    E["Baseline proficiency band (effect modifier)"] -. modifies effect size .-> Y
```

Each arrow denotes a direct causal influence. Reading the graph: prior attainment and socio-economic status (SES) affect both who enrols and how well students perform; tutoring raises attainment partly by increasing homework completion; and both tutoring and attainment influence selection into an advanced track the following year. End-of-year attainment, in turn, is an early indicator of the long-term outcome of university entry.

### 2.2 Variable Roles

| Term | Formal characterisation | Illustration in the running example |
|---|---|---|
| **Unit** | The entity to which a treatment is applied and on which an outcome is measured. | An individual student (or a class or school, if treatment is assigned at that level). |
| **Treatment** (intervention, exposure, action) | The variable $T$ whose causal effect is of interest and which could, at least in principle, be manipulated. May be binary, multi-valued, or continuous (a *dose*). | Enrolment in tutoring ($T=1$) versus non-enrolment ($T=0$); or hours of tutoring per week. |
| **Control / comparator** | The reference level of treatment against which the effect is defined. The causal effect is meaningless without a stated comparator. | No tutoring; or, alternatively, standard in-class revision. |
| **Outcome** (response, endpoint) | The variable $Y$ on which the treatment's effect is evaluated, measured after treatment. | End-of-year mathematics score. |
| **Covariates** (features, pre-treatment variables) | Variables $X$ measured *before* treatment assignment. Only pre-treatment covariates are, in general, safe to adjust for. | Prior attainment, SES, gender, school. |
| **Confounder** | A common cause of treatment and outcome, $T \leftarrow C \rightarrow Y$, which opens a non-causal *back-door path*. Failure to adjust for confounders produces confounding bias. Note: correlation with both $T$ and $Y$ is necessary but not sufficient; the variable must be a *cause*. | Prior attainment: weaker students are referred to tutoring and also score lower, so a naïve comparison understates the benefit of tutoring. |
| **Unobserved (latent) confounder** | A confounder that is not measured; the principal threat to observational causal inference. | Parental motivation, which drives both enrolment and achievement but is rarely recorded. |
| **Mediator** | A variable on the causal path from treatment to outcome, $T \rightarrow M \rightarrow Y$. Adjusting for a mediator removes part of the effect one wishes to estimate (*overcontrol bias*). | Homework completion: tutoring increases it, and it increases scores. |
| **Collider** | A variable caused by two others, $T \rightarrow G \leftarrow Y$. A collider *blocks* a path by default; conditioning on it (by adjustment, stratification, or sample selection) *opens* a spurious association (Elwert & Winship, 2014). | Advanced-track selection: analysing only students in the advanced track induces a spurious negative association between tutoring and ability. |
| **Instrumental variable (IV)** | A variable $Z$ satisfying (i) *relevance*—it affects $T$; (ii) *exclusion*—it affects $Y$ only through $T$; and (iii) *independence*—it shares no unmeasured causes with $Y$. Permits identification under unobserved confounding (Angrist, Imbens, & Rubin, 1996). | A randomised lottery for oversubscribed tutoring places. |
| **Effect modifier** (moderator) | A variable across whose levels the magnitude or direction of the causal effect varies. Effect modification is the substantive basis for heterogeneous treatment effects. | Baseline proficiency band: tutoring may help mid-achieving students more than the highest achievers. |
| **Surrogate** (surrogate endpoint, intermediate outcome) | An outcome observed earlier, more cheaply, or more frequently than the primary outcome, used as its stand-in. A surrogate is *valid* only if the treatment's effect on the primary outcome operates through, and is fully captured by, the surrogate (Prentice, 1989). Otherwise, a treatment may improve the surrogate yet harm the primary outcome—the *surrogate paradox* (VanderWeele, 2013). Combining several short-term surrogates into a *surrogate index* can improve the estimation of long-term effects (Athey, Chetty, Imbens, & Kang, 2019). | End-of-year score as a surrogate for university entry, which is unobservable for several years. |
| **Proxy variable** | An imperfect, measured indicator of an unobserved construct, often of a latent confounder. Adjusting for a proxy reduces but does not eliminate confounding, unless proximal identification conditions hold (Tchetgen Tchetgen et al., 2020). | Free-school-meal eligibility as a proxy for household income. |
| **Precision (prognostic) variable** | A cause of $Y$ that is unrelated to $T$. Its inclusion does not affect bias but reduces variance. | Teacher quality in a setting where tutoring enrolment is unrelated to teacher assignment. |
| **"Bad controls"** | Variables whose adjustment *introduces* or *amplifies* bias: mediators, colliders, descendants of the treatment, and instruments (adjusting for an IV can amplify residual confounding bias). | Adjusting for advanced-track selection or homework completion. |

### 2.3 Effects and Estimands

| Term | Definition |
|---|---|
| **Potential outcome** | $Y_i(t)$: the outcome unit $i$ *would* exhibit under treatment level $t$. Under a binary treatment, each unit has two potential outcomes, $Y_i(1)$ and $Y_i(0)$. |
| **Factual / counterfactual** | The potential outcome corresponding to the treatment actually received is *factual* and observed; the other is *counterfactual* and unobserved. |
| **Individual treatment effect (ITE)** | $\tau_i = Y_i(1) - Y_i(0)$. It is never directly observable (the *fundamental problem of causal inference*). |
| **Average treatment effect (ATE)** | $\mathbb{E}[Y(1) - Y(0)]$: the expected effect if the entire population were treated, compared with none being treated. |
| **Average treatment effect on the treated (ATT)** | $\mathbb{E}[Y(1) - Y(0) \mid T=1]$: the effect among those who actually received treatment. |
| **Conditional average treatment effect (CATE)** / heterogeneous treatment effect (HTE) | $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X=x]$: the expected effect for a subpopulation defined by covariates $x$. In marketing and operations, CATE modelling is commonly termed **uplift modelling**. |
| **Local average treatment effect (LATE)** | The effect among *compliers*—units whose treatment status is changed by the instrument. This is the estimand recovered by IV methods. |
| **Intention-to-treat (ITT) effect** | The effect of *being assigned* to treatment, regardless of actual uptake. |
| **Total, direct, and indirect effects** | The *total effect* comprises all causal paths from $T$ to $Y$. Mediation analysis decomposes it into a *natural direct effect* (not via the mediator) and a *natural indirect effect* (via the mediator). |
| **Estimand, estimator, estimate** | The *estimand* is the precisely defined target quantity (e.g., the ATT). The *estimator* is the procedure used to approximate it (e.g., inverse probability weighting). The *estimate* is the numerical value obtained from data. Conflating these three is a frequent source of methodological error. |

### 2.4 Sources of Bias

| Term | Definition |
|---|---|
| **Confounding bias** | Distortion arising from open back-door paths between $T$ and $Y$ via common causes. |
| **Selection bias** | Distortion arising from the process by which units enter the analytic sample. This often corresponds structurally to conditioning on a collider (e.g., analysing only students who completed the course). |
| **Collider (endogenous selection) bias** | A spurious association induced by conditioning on a common effect. |
| **Overcontrol / post-treatment bias** | Bias arising from adjustment for mediators or other consequences of treatment. |
| **Reverse causation** | The outcome causes the putative treatment (e.g., low grades prompting tutoring enrolment, rather than tutoring affecting grades). |
| **Measurement error** | Mismeasurement of treatment, outcome, or confounders. Error in confounders leaves *residual confounding*. |
| **Simpson's paradox** | The reversal of an association when data are aggregated versus stratified. Its resolution depends on the causal structure, not on the data alone. |
| **Spurious correlation** | An association with no direct causal relationship between the variables, typically arising from confounding or selection. |

### 2.5 Design, Diagnostic, and Methodological Terms

| Term | Definition |
|---|---|
| **Randomised controlled trial (RCT) / A/B test** | Treatment is assigned at random, which guarantees exchangeability by design. It is the reference standard for causal identification. |
| **Observational study** | Treatment is not under the investigator's control; identification depends on assumptions about the assignment mechanism. |
| **Quasi-experiment / natural experiment** | An observational setting in which some feature of the environment (a cutoff, a policy change, a lottery) induces as-if-random variation in treatment. |
| **Directed acyclic graph (DAG)** | A graphical encoding of assumed causal relations. Nodes represent variables and directed edges represent direct causal effects. |
| **Back-door path / adjustment set** | A back-door path is a non-causal path from $T$ to $Y$ that begins with an arrow into $T$. A valid *adjustment set* blocks all such paths without opening new ones (the back-door criterion). |
| **d-separation** | The graphical criterion determining which conditional independencies a DAG implies. It is used to verify adjustment sets and to test the DAG against data. |
| **Propensity score** | $e(x) = P(T=1 \mid X=x)$: the probability of treatment given covariates. It serves as a balancing score (Rosenbaum & Rubin, 1983). |
| **Overlap (common support / positivity)** | Every covariate profile has a non-zero probability of receiving each treatment level. |
| **Covariate balance** | The similarity of covariate distributions across treatment groups after matching or weighting, typically assessed via standardised mean differences (SMD). |
| **Nuisance function** | An auxiliary quantity (e.g., the propensity score or the outcome regression) that must be estimated in order to estimate the target, but is not itself of interest. |
| **Sensitivity analysis** | A quantification of how strong unobserved confounding would need to be to overturn a conclusion, e.g., the E-value (VanderWeele & Ding, 2017) or omitted-variable-bias bounds (Cinelli & Hazlett, 2020). |
| **Refutation / falsification test** | A check that the analysis behaves correctly where the true answer is known: *placebo treatments* (expected effect zero), *negative-control outcomes* (outcomes the treatment cannot plausibly affect), or the addition of random common causes (estimate should be stable). |
| **Target trial emulation** | A framework for designing an observational analysis by explicitly specifying the hypothetical randomised trial it seeks to emulate (Hernán & Robins, 2016). |

## 3. Foundational Frameworks

### 3.1 The Potential Outcomes Framework

The Neyman–Rubin framework (Rubin, 1974; Imbens & Rubin, 2015) defines, for each unit $i$ and binary treatment $T \in \{0, 1\}$, a pair of potential outcomes $Y_i(1)$ and $Y_i(0)$, with individual effect $\tau_i = Y_i(1) - Y_i(0)$. Since only one potential outcome is ever realised, attention shifts to population-level estimands, namely the ATE, ATT, and CATE defined in Section 2.3. The CATE is of particular relevance to ML, as it characterises effect heterogeneity across covariate profiles and thereby underpins personalised decision-making.

### 3.2 Structural Causal Models

Pearl's structural causal model (SCM) represents a system as a tuple $\mathcal{M} = \langle \mathbf{U}, \mathbf{V}, \mathcal{F}, P(\mathbf{U}) \rangle$, wherein each endogenous variable $V_j$ is generated by a structural assignment $V_j := f_j(\mathrm{PA}_j, U_j)$, with $\mathrm{PA}_j$ denoting its causal parents (Pearl, 2009; Peters, Janzing, & Schölkopf, 2017). The induced DAG encodes qualitative causal assumptions transparently. An intervention $do(X = x)$ replaces the structural equation for $X$ with the constant $x$, yielding a modified model from which interventional distributions follow. The *do*-calculus provides a complete set of rules for determining whether $P(y \mid do(x))$ is expressible in terms of observational quantities, and graphical criteria—most notably the back-door and front-door criteria—offer sufficient conditions for identification.

### 3.3 Relationship Between Frameworks

The two frameworks are formally reconcilable: potential outcomes can be defined within an SCM as $Y_x(u)$, the value $Y$ attains in the submodel $\mathcal{M}_x$ for a given realisation $u$ of exogenous noise. In practice, the potential outcomes tradition emphasises estimation and design, whereas the SCM tradition emphasises explicit articulation of assumptions and identification logic. Modern causal ML draws productively on both.

## 4. Identification

Identification establishes whether a causal estimand is uniquely determined by the observed data distribution under stated assumptions; it is logically prior to, and distinct from, estimation. For observational data, the canonical identifying assumptions are:

1. **Consistency / SUTVA:** the observed outcome equals the potential outcome under the received treatment, $Y = Y(T)$, and there is no interference between units.
2. **Conditional exchangeability (unconfoundedness, ignorability):** $\{Y(0), Y(1)\} \perp\!\!\!\perp T \mid X$; that is, all common causes of treatment and outcome are measured.
3. **Positivity (overlap):** $0 < P(T = 1 \mid X = x) < 1$ for all $x$ in the support of $X$.

Under these conditions, the CATE is identified as $\tau(x) = \mathbb{E}[Y \mid T=1, X=x] - \mathbb{E}[Y \mid T=0, X=x]$. When unconfoundedness is implausible, alternative strategies exploit structural features of the data-generating process: instrumental variables (Angrist, Imbens, & Rubin, 1996), regression discontinuity, difference-in-differences, and front-door adjustment. Crucially, conditional exchangeability is untestable from data alone; its plausibility rests on domain knowledge, and sensitivity analysis is therefore indispensable.

## 5. Estimation: From Classical Methods to Causal Machine Learning

Once a causal estimand is identified, estimation reduces to a statistical problem involving *nuisance functions*—principally the outcome regression $\mu_t(x) = \mathbb{E}[Y \mid T=t, X=x]$ and the propensity score $e(x) = P(T=1 \mid X=x)$ (Rosenbaum & Rubin, 1983). ML enters naturally as a means of estimating these functions flexibly in high-dimensional settings. Naïve substitution of ML estimates, however, induces regularisation bias and overfitting bias that invalidate inference. The following families address this problem.

| Family | Core idea | Representative methods |
|---|---|---|
| Outcome modelling | Fit $\hat\mu_t(x)$ and contrast predictions | S-learner, T-learner (Künzel et al., 2019) |
| Propensity-based weighting | Reweight to emulate randomisation | Inverse probability weighting (IPW) |
| Doubly robust estimation | Combine outcome and propensity models; consistent if either is correct | AIPW (Robins, Rotnitzky, & Zhao, 1994), TMLE |
| Orthogonalised learning | Neyman-orthogonal scores plus cross-fitting yield $\sqrt{n}$-consistent, asymptotically normal estimates despite ML nuisances | Double/debiased ML (Chernozhukov et al., 2018), R-learner |
| Meta-learners for heterogeneity | Decompose CATE estimation into supervised sub-problems | X-learner, DR-learner (Künzel et al., 2019) |
| Tree- and forest-based methods | Partition covariate space to maximise effect heterogeneity with honest estimation | Causal trees, causal forests (Athey & Imbens, 2016; Wager & Athey, 2018) |
| Representation learning | Learn balanced latent representations of treated and control units | TARNet, CFR (Shalit, Johansson, & Sontag, 2017) |

Double/debiased machine learning merits emphasis. By constructing estimating equations whose first-order sensitivity to nuisance estimation error is zero, and by employing sample splitting (cross-fitting), it decouples the quality of causal inference from the specific ML algorithm used for nuisance estimation, permitting valid confidence intervals under comparatively weak rate conditions on the nuisance learners (Chernozhukov et al., 2018).

## 6. Applicability to Machine Learning

The relationship between causal inference and ML is bidirectional: ML strengthens causal estimation (Section 5), and causal reasoning addresses structural limitations of ML. Four domains are especially salient.

### 6.1 Heterogeneous Effects and Personalised Policy Learning

Estimates of $\tau(x)$ enable individualised treatment rules $\pi: \mathcal{X} \rightarrow \{0, 1\}$ that maximise expected welfare $V(\pi) = \mathbb{E}[Y(\pi(X))]$. Policy learning from observational data, using doubly robust scores, attains regret guarantees comparable to those of randomised settings (Athey & Wager, 2021). In educational contexts, this supports targeting interventions—e.g., remedial support or mentoring—towards learners for whom the expected benefit is greatest, rather than towards those who merely appear most at risk. The distinction is consequential: risk prediction ranks units by $\mathbb{E}[Y \mid X]$, whereas optimal targeting ranks units by $\tau(X)$, and the two orderings may diverge substantially.

### 6.2 Robustness and Out-of-Distribution Generalisation

Associational models frequently exploit spurious correlations that are unstable across environments. Causal mechanisms, by contrast, are posited to be invariant under interventions on other parts of the system—the principle of *independent causal mechanisms* (Peters et al., 2017; Schölkopf et al., 2021). Methods such as Invariant Risk Minimisation (Arjovsky et al., 2019) seek predictors whose relationship to the target remains stable across training environments, thereby improving transfer under distribution shift. Causal transportability theory further formalises when findings from one population may be generalised to another (Bareinboim & Pearl, 2016).

### 6.3 Explainability and Fairness

Feature-attribution methods describe a model's internal dependence structure but do not, in general, describe the effect of intervening on real-world variables. Counterfactual explanations—the minimal change to an input that would alter a model's decision—offer actionable recourse (Wachter, Mittelstadt, & Russell, 2018), though actionable recourse properly requires respecting causal dependencies among features. In fairness, *counterfactual fairness* requires that a prediction be invariant under a counterfactual change to a protected attribute, propagated through the causal graph (Kusner et al., 2017). This framing distinguishes legitimate from illegitimate causal pathways, a distinction that purely statistical parity criteria cannot express.

### 6.4 What-If Simulation and Decision Optimisation

Perhaps the most direct operational application is the use of causal models as simulators for prescriptive analytics. A fitted SCM, or a validated CATE estimator, permits the evaluation of hypothetical interventions—"*what if* class sizes were reduced by 20%?" or "*what if* attendance were raised by five percentage points?"—by computing $\mathbb{E}[Y \mid do(X = x')]$ rather than extrapolating along observed correlations. These interventional response surfaces may then be embedded within optimisation problems:

$$
x^{*} = \arg\max_{x \in \mathcal{C}} \; \mathbb{E}\left[\, U(Y) \mid do(X = x) \,\right],
$$

where $U$ is a utility function and $\mathcal{C}$ encodes budgetary, operational, or ethical constraints. Without causal grounding, optimisation over a predictive model systematically exploits confounded associations, recommending actions whose apparent benefit is an artefact of selection rather than a genuine effect—a failure mode sometimes described as optimising against the model rather than the world. Causal structure therefore constitutes the necessary link between predictive accuracy and decision quality.

## 7. A Canonical Workflow for a Causal ML Pipeline

Although specific implementations vary, a defensible causal ML analysis follows a sequence that separates *modelling the question* (Stages 1–3), *estimating the answer* (Stages 4–6), *stress-testing it* (Stage 7), and *acting on it* (Stages 8–9). This structure extends the four-step "model–identify–estimate–refute" paradigm (Sharma & Kiciman, 2020) and incorporates the design discipline of target trial emulation (Hernán & Robins, 2016). The ordering is deliberate: causal assumptions are fixed *before* outcome data are modelled, which guards against specification searching.

```mermaid
flowchart TD
    A["1 · Formulate the causal question<br/>(population, treatment, comparator, outcome, horizon)"] --> B["2 · Encode domain knowledge<br/>as a causal DAG"]
    B --> C["3 · Identify the estimand<br/>(adjustment set, IV, RDD, DiD…)"]
    C --> D["4 · Prepare data<br/>(temporal ordering, exclude bad controls)"]
    D --> E["5 · Diagnose overlap and balance<br/>(propensity distribution, SMD, trimming)"]
    E --> F["6 · Estimate effects<br/>(DML / DR / meta-learners / causal forest)"]
    F --> G["7 · Validate, refute, and test sensitivity<br/>(placebo, negative control, E-value)"]
    G -->|assumptions fail| B
    G --> H["8 · Decision layer<br/>(policy learning, what-if simulation, optimisation)"]
    H --> I["9 · Deploy and monitor<br/>(prospective A/B validation, drift, feedback)"]
    I -->|new evidence| A
```

### Stakeholder Summary: The Workflow in Plain Language

A causal analysis answers a different question from a predictive model. A predictive model answers *"Which students are likely to struggle?"*; a causal analysis answers *"If we offer tutoring, how much will it help, and for whom?"* Only the second question tells us what to do. The nine stages fall into four phases: **agree the question** (1–3), **measure the effect** (4–6), **challenge the result** (7), and **act and learn** (8–9).

| Stage                       | The question in plain words                                                              | What stakeholders contribute                                                                                                      | What comes out                                                   |
| --------------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| 1. Frame the question       | What exactly do we want to know, for whom, compared with what, and by when?              | Agree the decision to be made, the comparison (e.g., tutoring vs. no tutoring), and the success measure (e.g., June maths score). | A one-sentence question that everyone signs off.                 |
| 2. Map cause and effect     | What do we believe drives what?                                                          | Explain how things work in practice: why some students get tutoring, and what else affects their scores.                          | A diagram of assumptions that anyone can review and challenge.   |
| 3. Check answerability      | Can our existing data answer this fairly, or do we need a trial?                         | Accept that "we need a pilot first" is a valid result.                                                                            | A decision: analyse existing data, or run an experiment.         |
| 4. Prepare the data         | Are we using only information known *before* the decision, and comparing like with like? | Data owners confirm definitions, dates, and known data gaps.                                                                      | A clean, documented dataset.                                     |
| 5. Check comparability      | Do we have similar students both with and without tutoring?                              | Accept that conclusions may apply only to some groups.                                                                            | A clear statement of who the results apply to.                   |
| 6. Estimate the effect      | How much difference does it make, and does it differ between groups?                     | Little input needed; this is the technical core.                                                                                  | An effect size with a likely range, broken down by group.        |
| 7. Stress-test the result   | Would the result survive if we were wrong about something?                               | Judge whether a hidden factor (e.g., parental motivation) could plausibly explain the result.                                     | A confidence rating, or a return to Stage 2 if the result fails. |
| 8. Turn it into decisions   | Given our budget and constraints, what should we do?                                     | Set the constraints, costs, and priorities (e.g., 200 tutoring places, equity goals).                                             | Recommendations and what-if scenarios.                           |
| 9. Pilot, roll out, monitor | Does it work in practice, and does it keep working?                                      | Support a controlled pilot and act on what monitoring shows.                                                                      | A proven result and a system that updates as evidence arrives.   |

**Why the order matters.** The question and the assumptions (Stages 1–3) are fixed *before* anyone looks at the results. This prevents the analysis from being adjusted, consciously or not, until it produces a preferred answer.

**Three points where the project may legitimately change course:**

- **Stage 3:** the existing data cannot answer the question fairly, so an experiment is needed first.
- **Stage 7:** the result does not survive the stress tests, so the assumptions are revisited.
- **Stage 9:** the pilot disagrees with the analysis, so the model is corrected using the pilot results.

None of these is a failure. Each one prevents a confident but wrong decision.

**Three things to remember:**

1. **Prediction is not cause.** Students who receive tutoring may score lower simply because weaker students are referred to it. A causal analysis separates the effect of tutoring from the reasons students were chosen for it.
2. **Stakeholder knowledge is an input, not a courtesy.** The diagram in Stage 2 encodes how the school actually works. Errors there cannot be fixed later by better algorithms.
3. **Every result comes with a range and conditions.** An analysis of historical data gives a strong first estimate; a controlled pilot is what turns it into proof.

### Stage 1 — Formulate the Causal Question

The question must be specified with sufficient precision to define an estimand. Following the target trial emulation framework, the analyst states: the **eligible population**; the **treatment strategies** being compared (including the comparator); the **assignment mechanism** that would hold in an ideal trial; the **outcome** and its **time horizon**; the **time zero** at which eligibility, treatment, and follow-up begin; and the **causal contrast** (ATE, ATT, CATE, or LATE). *Example:* "Among Year 9 students enrolled in September, what is the ATT of enrolling in after-school tutoring by October, compared with not enrolling, on the June mathematics score?" If the primary outcome lies beyond the observation window, a surrogate is designated at this stage, together with an explicit argument for its validity.

### Stage 2 — Encode Domain Knowledge as a Causal Graph

The analyst constructs a DAG, as in Section 2.1, through consultation with domain experts (teachers, school leaders, education researchers), supplemented where appropriate by causal discovery algorithms (Spirtes et al., 2000; Zheng et al., 2018). Algorithmic output should inform, not replace, expert judgement. Every *absent* edge is a substantive assumption and should be justified as such. Testable implications of the DAG (conditional independencies implied by d-separation) can be checked against the data.

### Stage 3 — Identification

Given the DAG, the analyst determines whether and how the estimand is identified, and records each assumption explicitly:

- If a valid **back-door adjustment set** exists, proceed under unconfoundedness.
- If unobserved confounding is suspected, seek an alternative design: an **instrument**, a **regression discontinuity** (e.g., a test-score threshold for programme eligibility), **difference-in-differences** (e.g., a staggered roll-out across schools), or **front-door** adjustment through a fully mediating variable.
- If no identification strategy is credible, the appropriate conclusion is that the question cannot be answered from the available data, and that an experiment is required.

### Stage 4 — Data Preparation

Data preparation in causal analysis is governed by causal rather than predictive considerations:

- Enforce **temporal ordering**: covariates must be measured before treatment, and the outcome after it.
- **Exclude bad controls**: mediators, colliders, post-treatment variables, and (for adjustment estimators) instruments. Indiscriminately including "all available features", as is customary in predictive ML, is a principal source of bias in causal ML.
- Address **missing data** with methods appropriate to the assumed missingness mechanism, recognising that missingness may itself be causally related to treatment or outcome.
- Define the **unit of analysis** with interference in mind. If students within a class influence one another, the class may be the more appropriate unit.

### Stage 5 — Overlap and Balance Diagnostics

The analyst estimates propensity scores and inspects their distributions across treatment arms. Regions of poor overlap (scores near 0 or 1) signal that the data contain little information about counterfactual outcomes for those units; remedies include trimming, re-defining the target population (e.g., the *overlap-weighted* population), or restricting conclusions accordingly. After weighting or matching, covariate balance is assessed using standardised mean differences (a common heuristic threshold is $|\text{SMD}| < 0.1$).

### Stage 6 — Effect Estimation

The analyst selects an estimator aligned with the estimand and the data structure (Section 5). A robust default for observational data is a doubly robust or orthogonalised estimator (AIPW, TMLE, or DML) with **cross-fitted** nuisance models, which may be any well-tuned supervised learner (gradient boosting, random forests, regularised regression, or neural networks). For heterogeneous effects, CATE is estimated with meta-learners (R-, DR-, or X-learner) or causal forests. Nuisance models should be tuned for *predictive* accuracy on their own targets, whereas the causal estimator should be selected on *causal* criteria (Stage 7).

### Stage 7 — Validation, Refutation, and Sensitivity Analysis

Because ground-truth effects are unobservable, validation is indirect and should combine several complementary strategies:

| Purpose | Technique |
|---|---|
| Nuisance model quality | Cross-validated predictive metrics for $\hat\mu_t$ and $\hat e$; calibration of propensity scores |
| CATE model selection | R-loss or doubly robust pseudo-outcome loss on held-out data |
| Evidence of heterogeneity | Best linear predictor (BLP) tests and sorted group average treatment effects (GATES) (Chernozhukov, Demirer, Duflo, & Fernández-Val, 2018); Qini and uplift curves (AUUC) |
| Refutation | Placebo treatment (expected effect ≈ 0); negative-control outcome; random common cause (estimate should be stable); data subset (estimate should be stable) |
| Robustness to unobserved confounding | E-value (VanderWeele & Ding, 2017); robustness value and omitted-variable-bias bounds (Cinelli & Hazlett, 2020) |
| External benchmarking | Comparison with RCT results, where available, on overlapping populations |

Failure at this stage should return the analyst to Stage 2 or 3; it should not prompt a search over estimators until a desired result emerges.

### Stage 8 — Decision Layer: Policy Learning, What-If Simulation, and Optimisation

Validated effect estimates are translated into action. Typical outputs include: **targeting rules** that assign treatment where $\hat\tau(x)$ exceeds its cost (Athey & Wager, 2021); **what-if scenarios** that propagate hypothetical interventions through a fitted SCM or CATE model; and **constrained optimisation** of resource allocation under the formulation of Section 6.4 (e.g., allocating a fixed number of tutoring places to maximise aggregate attainment gain). Uncertainty in $\hat\tau$ should be propagated into the decision, for example through robust or distributionally robust optimisation, rather than treating point estimates as known.

### Stage 9 — Deployment and Monitoring

Where feasible, the recommended policy is validated prospectively through a randomised roll-out or A/B test, which also generates experimental data for subsequent model refinement. Monitoring should track covariate and effect drift, as well as *performative* feedback effects—cases in which deploying the policy alters the data-generating process (e.g., tutoring becomes oversubscribed, changing who enrols). New evidence feeds back into Stage 1.

### Supporting Software

| Library | Primary pipeline stages | Notes |
|---|---|---|
| DoWhy (Sharma & Kiciman, 2020) | 2, 3, 7 | Explicit model–identify–estimate–refute API; graph-based identification; built-in refuters |
| EconML (Microsoft Research) | 6, 7, 8 | DML, DR-learner, orthogonal forests, policy learners, CATE interpretation |
| CausalML (Chen et al., 2020) | 6, 7 | Uplift modelling, meta-learners, uplift evaluation curves |
| DoubleML (Bach, Chernozhukov, Kurz, & Spindler, 2022) | 6 | Reference implementations of DML for Python and R |
| grf (Athey, Tibshirani, & Wager, 2019) | 6, 7, 8 | Generalised random forests, causal forests, policy trees (R) |

## 8. Challenges and Open Problems

1. **Untestable assumptions.** Unconfoundedness and the correctness of the assumed DAG cannot be verified empirically; sensitivity analyses that bound the influence of unobserved confounding should accompany any observational estimate.
2. **Limited overlap.** In high-dimensional covariate spaces, positivity violations are pervasive, inflating variance and rendering CATE estimates unreliable in sparsely supported regions.
3. **Validation without ground truth.** Because individual effects are never observed, standard held-out evaluation is unavailable; model selection relies on surrogate criteria (e.g., R-loss, doubly robust pseudo-outcomes) or on semi-synthetic benchmarks.
4. **Surrogate validity.** Long-horizon outcomes—graduation, employment, lifetime earnings—are frequently replaced by short-term surrogates whose validity is rarely established, risking the surrogate paradox.
5. **Causal discovery.** Learning causal structure from observational data (Spirtes, Glymour, & Scheines, 2000; Zheng et al., 2018) remains fragile, sensitive to faithfulness violations, and typically identifiable only up to an equivalence class.
6. **Interference and dynamics.** Many real-world settings—classrooms, social networks, multi-period interventions—violate SUTVA or involve time-varying confounding, demanding more elaborate frameworks such as g-methods (Hernán & Robins, 2020).
7. **Causal representation learning.** Recovering high-level causal variables from unstructured inputs (images, text) is an emerging but immature research area (Schölkopf et al., 2021).

## 9. Conclusion

Causal inference supplies what associational ML lacks: a principled language for interventions and counterfactuals, explicit criteria for when such quantities are recoverable from data, and estimators with valid inferential guarantees. Conversely, ML furnishes flexible nuisance estimators that render causal methods tractable in high-dimensional settings. The synthesis of the two—causal machine learning—is particularly consequential wherever models inform action, including what-if simulation and constrained decision optimisation. Its responsible use requires a precise vocabulary for the roles of variables, a disciplined pipeline in which assumptions are fixed before estimation, and a culture in which causal claims are stated explicitly, defended substantively, and stress-tested through refutation and sensitivity analysis.

---

## References

Angrist, J. D., Imbens, G. W., & Rubin, D. B. (1996). Identification of causal effects using instrumental variables. *Journal of the American Statistical Association, 91*(434), 444–455.

Arjovsky, M., Bottou, L., Gulrajani, I., & Lopez-Paz, D. (2019). *Invariant risk minimization*. arXiv:1907.02893.

Athey, S., Chetty, R., Imbens, G. W., & Kang, H. (2019). *The surrogate index: Combining short-term proxies to estimate long-term treatment effects more rapidly and precisely* (NBER Working Paper No. 26463). National Bureau of Economic Research.

Athey, S., & Imbens, G. (2016). Recursive partitioning for heterogeneous causal effects. *Proceedings of the National Academy of Sciences, 113*(27), 7353–7360.

Athey, S., Tibshirani, J., & Wager, S. (2019). Generalized random forests. *The Annals of Statistics, 47*(2), 1148–1178.

Athey, S., & Wager, S. (2021). Policy learning with observational data. *Econometrica, 89*(1), 133–161.

Bach, P., Chernozhukov, V., Kurz, M. S., & Spindler, M. (2022). DoubleML: An object-oriented implementation of double machine learning in Python. *Journal of Machine Learning Research, 23*(53), 1–6.

Bareinboim, E., & Pearl, J. (2016). Causal inference and the data-fusion problem. *Proceedings of the National Academy of Sciences, 113*(27), 7345–7352.

Chen, H., Harinen, T., Lee, J.-Y., Yung, M., & Zhao, Z. (2020). *CausalML: Python package for causal machine learning*. arXiv:2002.11631.

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal, 21*(1), C1–C68.

Chernozhukov, V., Demirer, M., Duflo, E., & Fernández-Val, I. (2018). *Generic machine learning inference on heterogeneous treatment effects in randomized experiments* (NBER Working Paper No. 24678). National Bureau of Economic Research.

Cinelli, C., & Hazlett, C. (2020). Making sense of sensitivity: Extending omitted variable bias. *Journal of the Royal Statistical Society: Series B, 82*(1), 39–67.

Elwert, F., & Winship, C. (2014). Endogenous selection bias: The problem of conditioning on a collider variable. *Annual Review of Sociology, 40*, 31–53.

Hernán, M. A., & Robins, J. M. (2016). Using big data to emulate a target trial when a randomized trial is not available. *American Journal of Epidemiology, 183*(8), 758–764.

Hernán, M. A., & Robins, J. M. (2020). *Causal inference: What if*. Chapman & Hall/CRC.

Imbens, G. W., & Rubin, D. B. (2015). *Causal inference for statistics, social, and biomedical sciences: An introduction*. Cambridge University Press.

Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *Proceedings of the National Academy of Sciences, 116*(10), 4156–4165.

Kusner, M. J., Loftus, J., Russell, C., & Silva, R. (2017). Counterfactual fairness. In *Advances in Neural Information Processing Systems 30*.

Pearl, J. (2009). *Causality: Models, reasoning, and inference* (2nd ed.). Cambridge University Press.

Pearl, J., & Mackenzie, D. (2018). *The book of why: The new science of cause and effect*. Basic Books.

Peters, J., Janzing, D., & Schölkopf, B. (2017). *Elements of causal inference: Foundations and learning algorithms*. MIT Press.

Prentice, R. L. (1989). Surrogate endpoints in clinical trials: Definition and operational criteria. *Statistics in Medicine, 8*(4), 431–440.

Robins, J. M., Rotnitzky, A., & Zhao, L. P. (1994). Estimation of regression coefficients when some regressors are not always observed. *Journal of the American Statistical Association, 89*(427), 846–866.

Rosenbaum, P. R., & Rubin, D. B. (1983). The central role of the propensity score in observational studies for causal effects. *Biometrika, 70*(1), 41–55.

Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology, 66*(5), 688–701.

Schölkopf, B., Locatello, F., Bauer, S., Ke, N. R., Kalchbrenner, N., Goyal, A., & Bengio, Y. (2021). Toward causal representation learning. *Proceedings of the IEEE, 109*(5), 612–634.

Shalit, U., Johansson, F. D., & Sontag, D. (2017). Estimating individual treatment effect: Generalization bounds and algorithms. In *Proceedings of the 34th International Conference on Machine Learning* (pp. 3076–3085).

Sharma, A., & Kiciman, E. (2020). *DoWhy: An end-to-end library for causal inference*. arXiv:2011.04216.

Spirtes, P., Glymour, C., & Scheines, R. (2000). *Causation, prediction, and search* (2nd ed.). MIT Press.

Tchetgen Tchetgen, E. J., Ying, A., Cui, Y., Shi, X., & Miao, W. (2020). *An introduction to proximal causal learning*. arXiv:2009.10982.

VanderWeele, T. J. (2013). Surrogate measures and consistent surrogates. *Biometrics, 69*(3), 561–565.

VanderWeele, T. J., & Ding, P. (2017). Sensitivity analysis in observational research: Introducing the E-value. *Annals of Internal Medicine, 167*(4), 268–274.

Wachter, S., Mittelstadt, B., & Russell, C. (2018). Counterfactual explanations without opening the black box: Automated decisions and the GDPR. *Harvard Journal of Law & Technology, 31*(2), 841–887.

Wager, S., & Athey, S. (2018). Estimation and inference of heterogeneous treatment effects using random forests. *Journal of the American Statistical Association, 113*(523), 1228–1242.

Zheng, X., Aragam, B., Ravikumar, P., & Xing, E. P. (2018). DAGs with NO TEARS: Continuous optimization for structure learning. In *Advances in Neural Information Processing Systems 31*.
