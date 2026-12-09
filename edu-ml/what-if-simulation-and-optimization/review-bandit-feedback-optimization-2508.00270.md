# Paper Review: Learning to Optimize Feedback for One Million Students

**Full title:** *Learning to Optimize Feedback for One Million Students: Insights from Multi-Armed and Contextual Bandits in Large-Scale Online Tutoring*
**Authors:** Robin Schmucker, Tom Mitchell (Carnegie Mellon University); Nimish Pachapurkar, Shanmuga Bala, Miral Shah (CK-12 Foundation)
**Source:** arXiv:2508.00270v1 [cs.LG], 1 Aug 2025. <https://arxiv.org/pdf/2508.00270>
**Setting:** CK-12 Flexbook 2.0, adaptive practice in six middle and high school science courses (biology, chemistry, physics, life, earth and physical science).

---

## 1. Summary

When a student answers a practice question wrong, the system shows one **assistance action** before the student tries again. The action is one of several written by experts: a hint, a lesson paragraph, vocabulary definitions, removing a distractor, the first letter of the answer, or no assistance. The paper asks three questions:

1. **Which action works best for each question?** This is a *multi-armed bandit* (MAB) problem, solved separately for every question.
2. **What should the policy optimise?** Success on the reattempt and learning across the session pull in different directions.
3. **Does personalising the action with student features beat the best one-size-fits-all action?** This is the *contextual bandit* (CB) question. The authors answer it with causal machine learning on randomized data.

**Design.** A *uniformly randomized* logging policy served 23.8M assistance requests from about 1M students. Because assignment is random, every effect estimate is unconfounded by design. On these logs the authors:

- estimate the effect of each action on seven outcome measures;
- design a combined reward, R = 0.4 · reattempt correct + 0.6 · IRT ability;
- train per-question MAB policies offline, using a variance-aware rule that picks the training objective for each question;
- validate the result in a live A/B test over 166k sessions;
- test for heterogeneous treatment effects (HTE) and for CB gains, using interaction regressions and causal random forests (`grf`) with calibration and RATE tests.

**Headline findings**

| Finding | Evidence |
|---|---|
| Many expert-written actions are no better than giving no assistance | Effect histograms across 1,336 biology questions. The mean effect on reattempt correctness is +6.1 pp, and a large share of actions are ≤ 0 |
| Short-term and long-term objectives trade off | Pareto front between reattempt correctness and IRT ability. The action best for the current question is not always best for the session |
| Long-horizon outcomes are noisy | ANOVA finds differences between actions for 70.5% of questions on reattempt correctness, but only about 11% on ability or session success |
| No assistance type is universally best | The learned policy mixes types: paragraphs about 50%, hide distractor or first letter about 30%, hints, vocabulary, and sometimes no assistance |
| The learned MAB beats the random policy live, in every course and on every measure | Reattempt +5.2 to 15.0 pp, IRT ability +0.05 to 0.19, session success +1.1 to 4.3 pp. In biology, 11% fewer sessions fail to reach the practice target |
| HTE exists but is rare and small | Linear interactions: ≤ 10% of actions. Non-linear (causal random forest): ≤ 2.1% |
| Personalising (CB) rarely beats a well-tuned MAB | Significant CB gains for **4 of 7,458** actions |

**Main conclusion:** in this system, *improving the content* (adding better actions) is worth more than *a more complex policy* (personalisation).

---

## 2. Methodology Flow (Excalidraw)

![[Bandit feedback optimisation methodology.excalidraw]]

*Source file:* `Bandit feedback optimisation methodology.excalidraw`, in the same folder.

How to read the diagram:

- **Zones 1 and 2** run top to bottom.
- **Zone 2** then splits into two tracks:
  - **3A (amber/red):** the MAB pipeline, which was deployed.
  - **3B (teal/indigo):** the causal evaluation of personalisation.
- The amber arrow from 3A to 3B shows that the best MAB action becomes the *control arm* for the CB test.
- **Zone 4** holds the outputs.
- The dashed green loop shows that the system keeps collecting randomized logs and revising content.

---

## 3. Step-by-Step Methodology

### 3.1 Problem formulation (§4.1)

- **Questions and actions:** questions Q = {q₁ … q_k}. Each question q has an action set A_q = {a_q,1 … a_q,n_q}, usually with 3 to 7 actions.
- **Reward:** after an incorrect first answer, the policy π_q picks a ∈ A_q and observes a reward r_a, drawn from an unknown distribution that does not change over time.
- **MAB optimum:** a*_q = argmax_a E[r_a], the best action on average over all students.
- **CB optimum:** a*_q(x) = argmax_a E[r_a | x_s], the best action given student context x_s (ability, response times, usage and so on).
- **When CB can help:** CB beats MAB only if the best action *changes from one student to another*.

### 3.2 Data collection and preprocessing (§4.2)

- **Logging policy:** uniform random over A_q.
  - Biology ran from Aug 2022 to Jan 2023; the other five courses from Jan to May 2023.
  - In total: about 1M students, more than 36k questions and 119k actions, and 23.8M assistance requests.
- **Errors are concentrated:** 80% of incorrect answers fall on 15.4% of questions. Optimising a small set of questions therefore covers most real requests.
- **Preprocessing:**
  - sessions with at least 5 questions (to drop early dropouts);
  - only the first attempt per concept (to avoid memorisation);
  - no hint requested before the first answer (to avoid self-selection confounding);
  - at least 100 samples per action.
- **Resulting samples:** 10,210 questions and 43,355 actions for the MAB analysis. For the CB analysis, 1,753 questions and 7,458 actions, keeping only questions whose action set includes "no assistance".

### 3.3 Outcome measures and reward (§4.3, §5.1)

The authors defined seven measures that can be computed from logs, with domain experts. They are proxies for knowledge and engagement, which cannot be observed directly:

| Measure | Horizon |
|---|---|
| Reattempt correct (0/1) | Immediate, same question |
| Next question correct (0/1) | Next item |
| Future correct rate | Rest of session |
| IRT student ability (3PL, from first attempts in the whole session) | Session |
| Session success (reached 10 correct) | Session |
| Future response time | Rest of session |
| Self-reported confidence (1 to 3) | End of session |

**Diagnostics** guided the choice of reward:

- **Correlations within a question:**
  - Reattempt correctness correlates with ability (r = 0.27) but barely with next-question correctness (r = 0.04).
  - Ability correlates with future correct rate (r = 0.64).
- **Signal-to-noise:** reattempt correctness has a far better ratio of effect gap to variance (δ = 0.23, σ² = 0.22) than ability (δ = 0.30, σ² = 3.62). Long-horizon objectives therefore need much more data.
- **Pareto front:** the authors swept the weight w₁ over reattempt correctness vs ability on the 178 questions where ability differed between actions. They chose **R = 0.4 · reattempt + 0.6 · ability** with the course designers.

### 3.4 MAB track: optimisation, evaluation and deployment (§4.4, §5.2)

1. **Estimate each action's effect.** Take the mean of each measure per action, from the randomized logs. Because the logging policy picked actions uniformly at random, the plain mean is an unbiased estimate of each action's value.
2. **Choose the training objective per question.**
   - Find the best action under R and the best action under reattempt correctness.
   - Run a one-sided Welch t-test of whether the R-best action is significantly better on R.
   - If it is not, train on the lower-variance reattempt objective, which correlates positively with the other measures.
   - The p-value threshold for this test is itself tuned by cross-validation.
3. **Offline evaluation.**
   - Run 5-fold cross-validation, repeated 20 times, at the level of practice sessions: train π_q on 80% and score it on the held-out 20%.
   - This is "replay"-style off-policy evaluation, valid because the logs are uniform random (Li et al., 2011).
   - Baselines are no assistance and the random policy. The reward-trained policy beats an always-paragraph policy on every measure.
4. **Live A/B test.**
   - The final policy is trained on all the data.
   - Sessions were randomized by hash to the learned MAB or the random policy: biology in Apr 2023, the other courses in Jun–Jul 2023, 166k sessions in total.
   - The learned policy wins in all 6 courses on all 4 measures.

### 3.5 Causal track: HTE and contextual policies (§4.5, §5.3)

**Framework.** Each sample is (Xᵢ, Wᵢ, Yᵢ), with potential outcomes Yᵢ(1) and Yᵢ(0). Because assignment was randomized, (Y(1), Y(0)) ⊥ W. The ATE is a difference in means, and the CATE τ(x) = E[Y(1) − Y(0) | X = x] can be identified without adjusting for confounders.

**Step 1: detect HTE.** For each action, compare W = 1 (that action) with W = 0 (no assistance):

- **Linear test:** Y ~ β₀ + β_w·W + β_x·x + β_wx·W·x, run once per covariate. Logistic regression is used for binary outcomes, and β_wx ≠ 0 indicates HTE.
- **Non-linear test:** a causal random forest (Wager & Athey 2018; `grf`) with honest splitting, tuned by a random search over 100 configurations. Two tests are applied:
  - **Calibration test:** do the CATE predictions explain residual outcome variation beyond the ATE?
  - **RATE** (Yadlowsky et al. 2024): does ranking students by τ̂(x) find people who benefit more than a constant-effect model would?
- **Multiplicity:** Benjamini–Hochberg FDR control at 0.2 across thousands of tests.

**Step 2: can personalisation beat the MAB?**

- **Key insight (Fig. 4, Eqs. 6–8):** with optimal policy π*(x) = 1[τ(x) > 0], a contextual policy beats a non-contextual one *only if the CATE changes sign*. HTE alone is not enough.
- **Procedure:**
  1. Control (W = 0) is the MAB-best action for the question. Treatment (W = 1) is each alternative action.
  2. Fit a causal random forest to get τ̂(x), and define π̂(x) = 1[τ̂(x) > 0].
  3. Estimate v(π̂) vs v(MAB) and run a one-sided t-test.

**Results:**

- **Linear HTE** is detected mainly for:
  - question position in the session: up to 10.3% of actions, for the ability outcome;
  - current IRT ability: up to 8.0% of actions.
- **Non-linear HTE** (CRF): ≤ 2.1% of actions.
- **CB beats MAB** for 3 actions on reattempt correctness and 1 on ability, and for none on reward or session success.

### 3.6 System architecture (Appendix A)

The policies are served by the **SmartAssistance** service, built from these components:

| Component | Role |
|---|---|
| `AssistanceInterface` | Takes a (lesson, question) request, returns an action ID, and logs the decision |
| `MetaPolicy` | Hashes the session ID to one of several `CompositePolicy` objects. This is built-in A/B testing that keeps the policy stable within a session |
| `CompositePolicy` | Holds one `ConceptPolicy` per concept |
| `ConceptPolicy` | Runs MAB or CB policies |
| `PolicyGenerator` and `DataManager` | Run offline training and evaluation, and handle database access |

---

## 4. Critical Appraisal

**Strengths**

- **Randomization is designed in from the start.** Every causal claim rests on uniform-random logging, not on assumptions about observational data. This is the cleanest possible footing for off-policy evaluation and CATE estimation.
- **The scale is unprecedented:** hundreds of samples per action, compared with about 6.5 in Prihar et al. (2022). Effects for each question and each action are estimable.
- **Reward design is honest.** The paper shows the short-term vs long-term trade-off and the variance problem, and handles both explicitly. The per-question Welch-test switch and the Pareto weight are the mechanisms.
- **Offline results are confirmed live,** in a test randomized at the level of sessions.
- **The CB analysis is correctly framed:** HTE is necessary but not sufficient, and only a sign change in the CATE makes personalisation worthwhile. This is a reusable decision rule.

**Weaknesses and open questions**

- **Rewards are proxies.** IRT ability is computed over the whole session, including questions the system itself selects adaptively (outer-loop IRT sequencing). A post-treatment adaptive process therefore feeds into the outcome. Confidence correlates with almost nothing, possibly for the same reason.
- **Every decision is a separate MAB.** Interactions between assistance decisions across questions are ignored: there is no sequential or reinforcement-learning credit assignment, and no transfer between similar questions.
- **The CB test may have low power.** Each test is run separately per action, so samples are a few hundred per arm, with FDR at 0.2. The covariates are fairly coarse (no self-regulation, gaming or affect). The null result may partly reflect power and features rather than a true absence of HTE. The authors acknowledge this.
- **The domain is mostly shallow recall questions.** HTE may be larger for questions that need deep understanding.
- **The CB analysis is binary.** It compares each alternative with the MAB action one at a time, not a full multi-action contextual policy. A multi-action CATE or policy tree (e.g. `policytree`) could find gains that pairwise tests miss.
- **There is no online exploration yet.** The two-stage explore-then-commit design leaves value unused while data are collected. The authors plan online bandits but note that they raise false discovery rates.

---

## 5. Relevance to the What-If Simulation and Recommendation Architecture

| Our architecture | This paper |
|---|---|
| Current state **s** | Student context x: IRT ability, question position, response times, usage history |
| Control factor **c** | Choice of assistance action a ∈ A_q (discrete, per question) |
| Noise factors **n** | Unmodelled student variation, which makes the long-horizon reward noisy |
| Target Y* / objective | Combined reward R = 0.4·reattempt + 0.6·ability, chosen from a Pareto front |
| Causal layer | Randomized logging, so effects are identified by design, plus a CRF for the CATE |
| What-if simulator P(Y \| do(c), s) | Per-action mean outcomes (MAB) and τ̂(x) (CB): replay evaluation on randomized logs |
| Robust optimizer | argmax over actions, with a variance-aware choice of objective via a Welch t-test |
| Recommendation output | Per-question policy π_q, served by SmartAssistance |
| Adaptive loop | MetaPolicy A/B hashing, live evaluation, continued logging, content refinement |

**Takeaways for our pipeline**

1. **Randomize part of the traffic if you can.** A small uniform-exploration arm makes the what-if simulator unbiased by design and enables replay-style offline evaluation of any candidate policy.
2. **Check signal-to-noise before choosing an objective.** Long-horizon targets may need far more data. Use a proxy with lower variance, correlated with the target, when the data cannot separate actions on the true target.
3. **Make objective trade-offs explicit with a Pareto sweep,** and choose the weight with stakeholders, rather than fixing it in advance.
4. **Before personalising, test for CATE sign changes, not just HTE.** If τ(x) keeps the same sign everywhere, a single best action is optimal and needs less data.
5. **Measure actions against "do nothing".** Many expert-designed interventions do no better than no intervention, so the recommendation layer needs a null-action baseline.
6. **Build A/B testing into the serving layer** (session-hash policy routing) so the adaptive loop is a property of the system, not a one-off study.
