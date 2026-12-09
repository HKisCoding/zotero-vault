---
title: A Causal Framework for Estimating Heterogeneous Effects of On-Demand Tutoring
related: []
collections:
  - TMRWX
citekey: vanacoreCausalFrameworkEstimating2026
zotero-key: YCZIAKA6
---
# A Causal Framework for Estimating Heterogeneous Effects of On-Demand Tutoring

[Zotero](zotero://select/library/items/YCZIAKA6) [2602.html](file:///Users/khoivo/Zotero/storage/HMG5WATU/2602.html) [Vanacore et al. - 2026 - A Causal Framework for Estimating Heterogeneous Effects of On-Demand Tutoring.pdf](file:///Users/khoivo/Library/CloudStorage/GoogleDrive-huykhoi123hv@gmail.com/My%20Drive/Zotero/Vanacore%20et%20al.%20-%202026%20-%20A%20Causal%20Framework%20for%20Estimating%20Heterogeneous%20Effects%20of%20On-Demand%20Tutoring.pdf)

## Summary

Vanacore, Thomas, Smith, Groot, Reich & Kizilcec (2026). DOI: 10.5281/zenodo.21039738

### Question
How much does requesting on-demand human tutoring inside an adaptive learning system (ALS) change a student's *immediate* performance, and how much does that effect vary across sessions and students? Students ask for help when they expect to fail, so naive comparisons are confounded by self-selection and time-varying knowledge. RCTs of individual help requests are impractical because they mean denying help to struggling students (p.2–3). The paper offers a scalable observational framework that gives session-level effect estimates (p.3).

### Data and method
- **Data:** The treatment arm of a multi-year school-randomized RCT of Eedi, a middle-school maths platform. Tutoring is synchronous, one-to-one text chat with 17 experienced tutors, using a Socratic style. Median session is 4.2 min and 14 messages (p.3–4, Table 1).
- **Analytic sample:** 1,886 students and 96,612 problem attempts. 5,163 treated attempts (1,221 students) and 91,449 control attempts (665 students) are on 1,466 shared problems (Table 2, p.4).
  - Treated unit = a problem where the student got tutoring. Only problems where someone was tutored are included.
  - Outcomes: next-problem correctness (immediate) and first attempt on the next skill (near transfer).
  - Controls are students who never received tutoring, to avoid SUTVA violations. A separate group of never-tutored students is held out to train the DKT model (p.4).
- **Knowledge-state estimation:** A Deep Knowledge Tracing (LSTM, 50-d hidden state) is trained on the held-out sample (197,332 attempts). The hidden state just before the intervention, plus predicted correctness on the current and next problem, serve as pre-treatment covariates, following the Rebar idea (p.4–5).
- **Estimation:**
  - Causal forest (grf, 500 trees, honest, clustered by student) with Robinson residualization.
  - ATE and ATT via AIPW, so they are doubly robust. Propensity scores range 0.03–0.89, mostly 0.05–0.20 (p.5–6).
  - CATEs are then regressed on moderators with a mixed model that has student random effects (p.6).
- **Robustness:** Adding external covariates (NWEA MAP pretest, gender, Pupil Premium Funding (PPF) eligibility as an SES proxy, school), a washout control group that includes previously tutored students, a pre-intervention placebo outcome, propensity trimming and model checks, and a Robustness Value sensitivity analysis (p.6–8, Appendix A).

### Main results
- **Average effects (Table 3, p.7):**

| Specification | ATE (pp) |
|---|---|
| Next problem (primary) | **4.01** [2.51, 5.51] |
| Next skill (near transfer) | **2.73** [1.12, 4.35] |
| External variables added | 3.93 |
| Washout sample included | 2.17 (smaller, still positive) |
| Placebo (pre-intervention) | −1.67, not significant after Bonferroni correction |

  - The negative placebo estimate is read as consistent with targeted selection, so the positive effects are unlikely to come from upward bias (p.8, p.10).
  - The sensitivity analysis suggests that an unmeasured confounder would need to be implausibly strong to overturn the effect (p.8).
- **Heterogeneity (p.8):** Session-level CATEs for the next problem have SD 3.53 pp and range from −20.58 to +19.95 pp. For the next skill, SD is 3.61 pp, range −23.25 to 18.24 pp. The two are moderately correlated (r = 0.46). The abstract reports −20.25 to +19.91 pp, which differs from the body text.
- **Session characteristics (p.8–9):**
  - Length: moderately long sessions (Q3 of message count) beat short ones (Q1, Q2), with diminishing returns in Q4.
  - Prior tutoring sessions: more earlier sessions go with monotonically larger effects.
  - Student talk share: minimal and inconsistent association, with only one significant contrast in the opposite direction from the usual literature.
- **Student characteristics (p.9):**
  - Lower prior mastery goes with larger effects (DKT β = −1.87 pp per SD, p < 0.001).
  - Low-SES (PPF) students benefit slightly less (β = −0.21, p < 0.05). The mastery–effect gradient is weaker for them, though lower-performing low-SES students still benefit more.
- **Interpretation (p.10):** The average effect (about 4 pp) is comparable to cheaper ALS features such as hints, but individual sessions range from clearly helpful to counterproductive.

### Limitations (p.10)
- Identification rests on conditional ignorability. Motivation or teacher practices are only partly captured by DKT features (p.8, p.10).
- Tutoring is treated as binary, which hides differences in conversation quality. The authors want transcript or process-level data.
- Outcomes are proximal (next problem, next skill) and do not show durable learning (the third limitation is cut off in my extract).
- Control-group choice matters: the washout control gave smaller effects (2.17 pp), and the right comparison group is hard to define when tutoring happens at different times (p.10).
- Moderator analyses are preliminary. The session-characteristic findings are associational, and prior-session effects could reflect student engagement rather than learning to use tutoring (p.9–10).
- Single platform, single country (Eedi, England).
- Reader's caveats (not from the paper): treated-unit sampling is restricted to problems that were ever tutored, which may limit generalization, and the moderator tests on estimated CATEs inherit the uncertainty in those estimates.

## Annotations

```zotquery
views:
  - type: annotations
    name: Annotations
    from: annotations
    filters: item == this.item
    cardWidth: 800
    sort:
      - property: sortIndex
        direction: ASC
  - type: annotations
    name: View
    from: annotations
    limit: 100
```

