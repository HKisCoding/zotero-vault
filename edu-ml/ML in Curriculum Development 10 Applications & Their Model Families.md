---
created_date: 2026-11-10
updated_date: 2026-11-10
type: research
status: active
topic:
  - "[[Education ML Use Cases]]"
tags:
  - "recommender"
  - "irt"
  - "knowledge-tracing"
  - "llm"
sources:
  - "https://www.forasoft.com/blog/article/machine-learning-curriculum-development"
---


## Overview

The 10 applications run on six recurring model families. These are recommender systems, psychometrics (IRT), sequence models for knowledge tracing, LLMs with retrieval, tabular gradient boosting, and causal experimentation. Only two of the ten (skill graphs and generative authoring) need heavy new ML. The rest use mature, well-studied methods.

The source is Fora Soft's [Machine Learning in Education: 2026 Build Playbook](https://www.forasoft.com/blog/article/machine-learning-curriculum-development), updated 20 Oct 2026. The table below lists its 10 applications. The sections that follow explain how each model family works, cite its key papers and tools, and note practical points.

| # | Application | Model family (per article) | Effort | Typical impact |
| --- | --- | --- | --- | --- |
| 1 | Content recommendation | Collaborative filtering + content-based hybrid | Low | Higher engagement, smaller completion gains |
| 2 | Difficulty calibration | IRT (2PL / 3PL), AutoIRT | Low–Medium | Cleaner assessment, less frustration |
| 3 | Adaptive learning paths | Knowledge tracing (BKT / DKT / SAKT / AKT) | Medium | Shorter time-to-mastery |
| 4 | Knowledge-gap & misconception detection | Response-pattern clustering + LLM tagging | Medium | Targeted remediation |
| 5 | Lesson-plan & quiz generation | LLM + RAG + expert review | Medium–High | ~20% authoring efficiency (ALDA) |
| 6 | Outcome & dropout prediction | Gradient boosting / logistic regression | Medium | Earlier intervention |
| 7 | Skill-graph / prerequisite mapping | Graph neural networks | High | Cross-course transfer |
| 8 | Content sequencing | Bandits (Thompson sampling / UCB) | Medium | Faster iteration on pacing |
| 9 | Automated grading / rubric scoring | Transformer classifiers + regression | Medium | Faster feedback |
| 10 | Curriculum A/B testing | Experimentation platform + causal inference | Medium | Continuous optimisation |

## Applications 1–5: personalisation, assessment and authoring

### 1. Content recommendation: hybrid recommender systems

A hybrid recommender is the cheapest place to start. It combines collaborative filtering with content-based matching so each method covers the other's weak spot.

- **Collaborative filtering (CF):** learns from learner × item interactions. Matrix factorisation, such as ALS or SVD-style embeddings, finds latent "taste" vectors. It works well for established users but fails for new users and new items (cold start).
- **Content-based filtering:** embeds items from their metadata, text or standards tags. Today these embeddings usually come from a transformer model. New content can be recommended on day one.
- **Hybrid + re-ranking:** blends both scores, then applies business or pedagogy rules such as prerequisites, diversity or curriculum alignment.
- **Evidence:** education surveys name cold start, sparsity and over-specialisation as the main problems. They report that hybrids help most during cold start ([JATIT 2025 survey](https://jatit.org/volumes/Vol103No7/27Vol103No7.pdf), [JEDM course hybrid recommender](https://jedm.educationaldatamining.org/index.php/JEDM/article/view/608), [Electronics systematic review](https://doi.org/10.3390%2Felectronics10141611)).
- **Watch out:** engagement rises faster than learning. Report completion and mastery, not only clicks.

**Real use case: LinkedIn Learning course recommendations**

- **Problem:** learners face a large course catalogue, and many members have sparse profiles, so profile-based matching alone gives weak suggestions.
- **How it's applied:** a response-prediction model scores courses from member and course features (the content-based side). A neural collaborative filtering model learns from course-watch behaviour, and a course counts as relevant once watch time passes a threshold. The two lists are blended ([LinkedIn Engineering, part 1](https://engineering.linkedin.com/blog/2020/course-recommendations-ai-part-one), [part 2](https://engineering.linkedin.com/blog/2020/course-recommendations-ai-part-two)).
- **Result:** LinkedIn reports that CF gives good, diverse recommendations even for members with sparse profiles, and that blending the two models improves recommendation quality.

### 2. Difficulty calibration: Item Response Theory (IRT)

IRT is the standard psychometric model for test items. It is transparent and legally defensible for high-stakes testing.

- **1PL / Rasch:** one parameter per item (difficulty b).
- **2PL:** adds discrimination (a), meaning how sharply the item separates strong from weak learners.
- **3PL:** adds a guessing floor (c), which matters for multiple choice.

```latex
P(\text{correct} \mid \theta) = c + \frac{1 - c}{1 + e^{-a(\theta - b)}}
```

- **AutoIRT:** this is Duolingo's method, used on the Duolingo English Test. An AutoML model (a tree ensemble) predicts responses from item features, then item-level IRT parameters are fitted inside a Monte Carlo EM loop. The result keeps IRT's interpretability while needing far fewer responses per item. It beat both plain IRT and BERT-IRT on calibration and score accuracy ([Sharpnack et al., arXiv 2409.08823](https://arxiv.org/pdf/2409.08823)). A follow-up pairs it with bandit-based adaptive testing ([BanditCAT, arXiv 2410.21033](https://export.arxiv.org/pdf/2410.21033)).
- **Data need:** classical calibration needs about 50–100 responses per item. AutoIRT-style feature models lower that bar for new items.

**Real use case: Duolingo English Test item calibration**

- **Problem:** a high-stakes adaptive English test needs a steady flow of new items. Each item must be calibrated, but piloting every item on 50–100 test-takers is slow and exposes it before use.
- **How it's applied:** AutoIRT predicts each new item's IRT parameters from its features, such as text and task type, using AutoML. Live responses then refine those parameters. The adaptive engine picks each next item close to the test-taker's estimated ability ([AutoIRT](https://arxiv.org/pdf/2409.08823)).
- **Result:** better calibration, prediction and score accuracy than plain IRT and BERT-IRT on yes/no vocabulary and vocab-in-context tasks.

### 3. Adaptive learning paths: knowledge tracing

Knowledge tracing estimates a learner's mastery of each skill from their answer history. The adaptive engine then picks the next activity from that estimate.

- **BKT (Bayesian Knowledge Tracing):** a hidden Markov model per skill with four parameters: prior, learn, slip and guess. It is interpretable and cheap, and it is the right default.
- **DKT (Deep Knowledge Tracing):** an RNN/LSTM over the whole interaction sequence (Piech et al., 2015). It captures links between skills.
- **SAKT:** self-attention (a transformer) over past interactions.
- **AKT (Context-Aware Attentive KT):** attention with monotonic time decay plus Rasch-style item embeddings ([Ghosh et al., arXiv 2007.12324](https://arxiv.org/pdf/2007.12324)).
- **Evidence:** the pyKT benchmark covers 10 models on 7 datasets. AKT is the most consistent top performer. Many newer models beat the original DKT only marginally, and evaluation leaks can inflate results ([pyKT, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/75ca2b23d9794f02a92449af65a57556-Abstract.html)). Top models are often within about 0.02 AUC of each other ([replication study, arXiv 2112.15072](https://arxiv.org/pdf/2112.15072)).
- **Rule of thumb:** start with BKT. Move to deep KT only with millions of response events and a measured gain over BKT.

**Real use case: Carnegie Learning MATHia (US middle and high school maths)**

- **Problem:** in one class, students master algebra skills at very different speeds. Fixed pacing bores fast learners and leaves slower ones behind.
- **How it's applied:** every problem step is mapped to a knowledge component (skill). After each step, BKT updates the probability that the student knows that skill. The student keeps getting problems on a skill until BKT judges it mastered, and a "Skillometer" shows progress ([MATHia DataShop documentation](https://www.stat.cmu.edu/~brian/nynke/726-2021/project%20HCI%20Prereqs%20(Elaine,%20Smeet%20&%20Zhou)/2021-03-09/Carnegie%20Learning%20MATHia%202019-2020%20DataShop%20Documentation.pdf)).
- **Result:** a 2025 fairness study found low bias overall. For some skills, though, BKT may not serve emerging readers well, which is why audits by subgroup matter ([EDM 2025](https://educationaldatamining.org/EDM2025/proceedings/2025.EDM.long-papers.158/index.html)).

### 4. Knowledge-gap and misconception detection: clustering + LLM tagging

This application finds *why* learners are wrong, not just *that* they are wrong. It combines unsupervised pattern mining with LLM labelling.

- **Response-pattern clustering:** groups learners by which wrong answers they choose, for example with k-means, latent class analysis or embeddings of answer vectors. Well-designed distractors map each wrong option to one misconception.
- **LLM tagging:** the model reads free-text or worked answers and assigns a misconception label from a taxonomy.
- **Generate → retrieve → rerank:** in Eedi's pipeline, an LLM writes a misconception hypothesis, embedding search matches it to tutor-defined labels, and an LLM reranks the candidates ([Eedi](https://www.eedi.com/news/misconception-diagnosis-from-student-tutor-dialogue-generate-retrieve-rerank)).
- **Limits:** accuracy drops sharply as the number of candidate misconceptions grows. Public labels are coarse, and random splits leak labels. Newer work also targets "hidden" misconceptions behind correct answers ([arXiv 2606.23205](https://arxiv.org/pdf/2606.23205)). Eedi found purpose-built models beat general LLMs at predicting student responses ([Eedi benchmark](https://www.eedi.com/news/we-benchmarked-llms-against-purpose-built-models-it-wasnt-close)).

**Real use case: Eedi diagnostic questions (UK secondary maths)**

- **Problem:** a right/wrong mark tells a teacher *who* struggled but not *why*, and marking homework takes hours each week.
- **How it's applied:** quizzes use multiple-choice diagnostic questions in which each wrong option maps to one known misconception. Eedi marks them automatically and groups the class by misconception. The teacher then sends targeted feedback to everyone who made the same mistake ([EEF project page](https://educationendowmentfoundation.org.uk/projects-and-evaluation/projects/diagnostic-questions)). Eedi now also uses an LLM generate–retrieve–rerank pipeline to diagnose misconceptions from tutoring dialogue.
- **Result:** in the EEF evaluation, teachers reported 28 minutes a week less homework workload. Some pupils guessed answers, and pupils eligible for free school meals were less likely to finish quizzes.

### 5. Lesson-plan and quiz generation: LLM + RAG + expert review

Generative authoring uses a frontier LLM grounded in the institution's own content. A subject expert approves the output before it is published.

- **LLM:** a frontier model drafts objectives, lesson plans, items and distractors. The article names GPT-6.1 Sol, Claude Sonnet 5.5 and Gemini 3.1 Pro.
- **RAG (retrieval-augmented generation):** curriculum documents and standards are chunked and embedded into a vector store. Relevant passages are retrieved into the prompt so output follows local content.
- **Guardrails:** a fact-check or self-critique pass, alignment to standards tags, and mandatory expert review for high-stakes material. RAG reduces hallucination but does not eliminate it.
- **Evidence:** ALDA (AI Learning Design Assistant) interviews an educator, then drafts course materials for human editing. The project reported about 20% efficiency gains. That figure began as a design target and has no peer-reviewed measurement ([e-Literate](https://eliterate.us/lessons-learned-from-the-ai-learning-designer-project/), [POCIT](https://peopleofcolorintech.com/articles/hbcus-experiment-with-ai-chatbot-that-helps-educators-plan-lessons/)). ALDA is now owned by 1EdTech.

**Real use case: Oak National Academy's Aila (England)**

- **Problem:** teachers spend hours a week planning lessons. Generic chatbots produce material that is not aligned to the national curriculum and may be unsafe for pupils.
- **How it's applied:** Aila uses RAG to retrieve similar lessons from Oak's teacher-written, expert-reviewed corpus. It then drafts a full lesson in Oak's template, covering objectives, slides and quizzes. A separate LLM moderates the output, and the teacher edits the result. It launched in September 2024 ([UK algorithmic transparency record](https://www.gov.uk/algorithmic-transparency-records/oak-national-academy-aila-oaks-ai-lesson-assistant), [Oak FAQ](https://support.thenational.academy/aila-faqs)).
- **Result:** still under evaluation. An NFER trial in 86 schools measures Key Stage 2 planning time and resource quality, and an EEF randomised controlled trial covers primary schools ([EEF](https://educationendowmentfoundation.org.uk/projects-and-evaluation/projects/aila-teacher-choices-trial)).

## Applications 6–10: prediction, structure, sequencing and evaluation

### 6. Outcome and dropout prediction: gradient boosting / logistic regression

Tree ensembles on tabular event features are the accuracy workhorse here. Logistic regression is the explainable baseline.

- **Features:** logins, time-on-task, submission lateness, grade trends and forum activity, aggregated weekly from the event stream.
- **Models:** XGBoost, LightGBM and CatBoost usually lead. Logistic regression gives coefficients that teachers and regulators can read. SHAP values explain individual tree-model flags.
- **Evidence:** a bias-aware dropout study found CatBoost most accurate before rebalancing. Subgroup analysis then exposed gaps, and rebalanced XGBoost narrowed them ([Teesside University](https://research.tees.ac.uk/en/publications/bias-aware-machine-learning-for-student-dropout-prediction-balanc/)). An OULAD study maps accuracy–fairness trade-offs across demographic groups ([Journal of Learning Analytics](https://learning-analytics.info/index.php/JLA/article/view/8543)). Another study warns that random splits leak future data. It recommends validating on a later, held-out cohort ([arXiv 2401.06498](https://arxiv.org/html/2401.06498v1)).
- **Practice:** evaluate by subgroup, validate over time, and have a teacher review every flag before any action.

**Real use case: Georgia State University GPS Advising (US)**

- **Problem:** many students, especially low-income and first-generation students, drifted off track and dropped out before an advisor noticed. Common causes were taking the wrong courses or failing a course their major required.
- **How it's applied:** a system built with EAB checks every student's record daily against more than 700 risk flags. Examples include a poor grade in a course the major requires, or a required course not taken on time. A flag triggers an advisor conversation, never an automatic penalty. The university also hired 42 more advisors, bringing caseloads to 300 students each ([NPR, 2016](https://www.npr.org/sections/ed/2016/10/30/499200614/how-one-university-used-big-data-to-boost-graduation-rates)).
- **Result (university-reported):** graduation rates rose 6 points from 2013 to 2016. Students graduated about half a semester sooner, saving an estimated $12 million in tuition, and graduation gaps for low-income, first-generation and minority students closed. GPS is a risk-flag system, not a gradient-boosting model. A boosted model on the same event data is the modern way to rank those flags.

### 7. Skill-graph and prerequisite mapping: graph neural networks

GNNs treat a curriculum as a graph of concepts. Finding missing prerequisites then becomes link prediction on that graph.

- **Graph:** nodes are skills or standards, and directed edges mean "A is a prerequisite of B". Node features come from text embeddings of concept descriptions and from learner traversal statistics.
- **Models:** GCNs combined with pairwise concept features ([Xia et al. 2023, World Wide Web](https://api.crossref.org/works/10.1007%2FS11280-023-01194-8), which built the Australian Course Map dataset). Also permutation-equivariant directed GNNs ([Qu et al., AAAI 2024](https://proceedings.mlr.press/v257/qu24a.html)), and heterogeneous and context-aware GNN variants.
- **Practice:** this is high effort with a high ceiling, and usually premature for a first product. The pragmatic version is a human-curated skill graph. LLMs suggest new edges and curriculum experts accept or reject them.

**Real use case: Squirrel AI knowledge-point graph (China)**

- **Problem:** a syllabus topic such as "linear equations" hides many smaller skills. A student who fails it may really be missing an earlier prerequisite.
- **How it's applied:** the curriculum is split into fine-grained "nano" knowledge points, with one syllabus point becoming up to 13. These points are linked by prerequisite edges. When a student fails a point, the system traces back to unmastered prerequisites and teaches those first ([Squirrel AI, 2018](https://www.globenewswire.com/news-release/2018/12/20/1669985/0/en/Squirrel-AI-Learning-Appears-at-World-Summit-AI-Founder-Derek-Haoyang-Li-Presents-How-AI-Revolutionizes-Traditional-Educatio), [Compass List](https://compasslist.com/insights/squirrel-ai-edtechs-ai-based-personalized-tutoring-eases-load-for-students-and-teachers)).
- **Result:** the graph is mostly built by experts. GNN link prediction is the next step: it would use student traversal data to suggest missing prerequisite edges at this scale. Squirrel AI's outcome claims are company-reported.

### 8. Content sequencing: multi-armed bandits

Bandits choose the next activity while still learning which choice works best. They balance exploration and exploitation online, so they adapt faster than a fixed A/B split.

- **Thompson sampling:** keeps a posterior over each option's reward, samples from it and plays the best sample. It is robust and easy to tune.
- **UCB (Upper Confidence Bound):** plays the option with the highest optimistic estimate. It is deterministic and has strong theoretical guarantees.
- **Contextual bandits:** examples are LinUCB and contextual Thompson sampling. They use learner features, such as the knowledge-tracing mastery estimate, to personalise the choice. A typical decision is a hard version versus a scaffolded version of a problem.
- **Evidence:** ZPDES (Inria, Oudeyer's group) runs a bandit whose reward is *learning progress*, not correctness. Expert knowledge bootstraps the early choices. It improved learning and motivation for 7–8-year-olds learning number decomposition ([Clement et al. 2013](https://arxiv.org/pdf/1310.3174v2), [2024 follow-up](https://arxiv.org/html/2402.01669v2)).
- **Watch out:** pick a learning reward (mastery gain), not only correctness or time-on-task. Otherwise the bandit learns to serve easy items.

**Real use case: Adaptiv'Math (French primary schools)**

- **Problem:** one teacher cannot hand-pick the next exercise for every 6–8-year-old in the class. A fixed sequence is too hard for some pupils and too easy for others.
- **How it's applied:** a diagnostic of about 15 questions groups the pupils. The ZPDES bandit then picks each next exercise type and difficulty, favouring activities where the child's success rate is rising fastest. An expert-built activity graph limits the choices. The French Ministry of Education selected the system in 2019, built by EvidenceB with Inria's FLOWERS team ([Adaptiv'Math flyer](https://pedagogie-archive.ac-orleans-tours.fr/fileadmin/user_upload/maths/Au_tour_des_maths/Adaptiv_Math_Flyer_Version_print_191125.pdf)).
- **Result:** a 2024 randomised trial with 265 children aged 7–8 in 11 schools found ZPDES improved learning and the learning experience compared with a hand-designed sequence ([arXiv 2402.01669](https://arxiv.org/html/2402.01669v2)).

### 9. Automated grading and rubric scoring: transformer classifiers + regression

A fine-tuned transformer encoder reads the response. A classification or regression head then predicts a rubric score.

- **Encoder models:** BERT-family models fine-tuned on scored essays or short answers, with regression, ranking or multi-task losses. Multi-scale BERT and BERT+SVR reach about 0.79–0.81 QWK (quadratic weighted kappa) on the ASAP essay benchmark, comparable to agreement between human raters ([Wang et al. 2022](https://arxiv.org/pdf/2205.03835.pdf), [Yang et al. 2020](https://web.comp.polyu.edu.hk/labimcl/paper/Yang-2020-FindingsEMNLP-AES.pdf)). Cross-paper QWK comparisons are unreliable because the papers use different splits.
- **LLM rubric scoring:** an LLM is prompted with the rubric and anchor examples and returns a score plus written feedback. It needs no training data, but it must be calibrated against human scores before use.
- **Practice:** use the model for routine, low-stakes items. Keep humans on edge cases and appeals, and give hints rather than answers so feedback does not replace learning.

**Real use case: ETS e-rater (GRE and TOEFL writing)**

- **Problem:** very large numbers of essays must be scored fast and consistently. Two human raters per essay is costly, and human raters drift over time.
- **How it's applied:** e-rater scores each essay from linguistic features such as grammar, usage, organisation and vocabulary. On GRE Analytical Writing and TOEFL iBT writing, its score is combined with a human rating, so a human always stays in the loop. The same engine gives instant scores in practice tools such as GRE ScoreItNow! ([ETS e-rater](https://www.ets.org/erater/about.html)).
- **Result:** ETS reports that e-rater agreed with a human rater more closely than two humans agreed with each other on GRE Issue and TOEFL Independent tasks. e-rater is a feature-based regression model. Transformer graders are the newer version of the same idea.

### 10. Curriculum A/B testing at scale: experimentation + causal inference

Curriculum changes should be tested as randomised experiments. In schools, the unit of randomisation is usually the class or cohort, not the individual student.

- **Cluster randomisation:** students in one class talk to each other and share a teacher, which breaks the independence between units that individual-level A/B tests rely on. Randomising whole classes or schools avoids this, and results are analysed with hierarchical (multilevel) models. Larger clusters reduce interference bias but raise variance ([Leung, arXiv 2310.18836](https://arxiv.org/pdf/2310.18836)).
- **Variance reduction:** CUPED/CUPAC adjust for pre-period covariates such as prior scores. They were designed for individual randomisation and need adapting for cluster designs ([arXiv 2602.08569](https://arxiv.org/pdf/2602.08569)).
- **Causal tools beyond RCTs:** difference-in-differences, synthetic control and uplift models for changes that cannot be randomised.
- **Platforms:** GrowthBook, Eppo and Statsig (named in the article) handle assignment, metrics and analysis.

**Real use case: Carnegie Learning UpGrade (US schools)**

- **Problem:** MATHia's designers want to know which version of a lesson, such as a hint style or problem order, helps students learn. Randomising individual students within one class contaminates results and confuses teachers.
- **How it's applied:** UpGrade is an open-source experimentation platform funded by the Gates Foundation and Schmidt Futures. It randomises whole classes using MATHia's rosters and provides a dashboard for designing and monitoring experiments ([Carnegie Learning](https://carnegielearning.com/blog/upgrade-ab-testing), [UpGrade](https://upgradeplatform.org/)).
- **Result:** in 2022, Carnegie Learning ran 10 experiments reaching nearly 45,000 students. In April 2026, Digital Promise grants extended UpGrade to RightOn Education and Teachley ([Digital Promise](https://digitalpromise.org/2026/04/01/new-grants-advance-math-education-research-through-integration-of-carnegie-learnings-upgrade-tool/)).

## Cross-cutting takeaways

The usual winning pattern is a simple, explainable model first, a deep model only after measured gains, and a human in the loop for anything high-stakes.

- **Simple baselines are hard to beat.** BKT, IRT, logistic regression and plain matrix factorisation are strong defaults. In knowledge tracing, newer deep models often add only about 0.02 AUC.
- **The applications stack.** IRT calibrates items. Knowledge tracing estimates mastery from them. Bandits and recommenders choose the next item using that mastery. The skill graph limits what can come next, and A/B testing checks that the whole system improves learning.
- **Buy vs build:** frontier LLMs (for authoring and tagging) and experimentation platforms are best bought. Learner models such as IRT, knowledge tracing and dropout risk depend on your own data and are worth building.
- **Optimise for learning, not engagement.** Recommenders and bandits drift toward easy, clickable content unless the reward or metric is mastery gain.
- **Risks:**
  - **Bias:** risk scores and graders can be unfair to some learner groups. Audit every model by subgroup and validate on later cohorts.
  - **Privacy:** event streams about minors fall under FERPA, COPPA and GDPR. Minimise data and keep RAG corpora inside your own controlled environment.
  - **Explainability:** high-stakes decisions such as placement, grading or flags need interpretable models (IRT, BKT, logistic regression) or SHAP-level explanations, plus a human reviewer.
  - **Over-reliance:** generated content and automated feedback can raise scores without raising learning. Offer hints rather than answers, and require expert review.

## Sources

Most entries below were found through web search, and many were read only as search excerpts, not in full. Verify specific numbers against the original papers before citing them.

- Fora Soft, [Machine Learning in Education: 2026 Build Playbook](https://www.forasoft.com/blog/article/machine-learning-curriculum-development) (primary source, opened in full)
- Recommenders: [JATIT 2025 survey](https://jatit.org/volumes/Vol103No7/27Vol103No7.pdf) · [JEDM course hybrid recommender](https://jedm.educationaldatamining.org/index.php/JEDM/article/view/608) · [Electronics systematic review](https://doi.org/10.3390%2Felectronics10141611)
- IRT: [AutoIRT, arXiv 2409.08823](https://arxiv.org/pdf/2409.08823) · [BanditCAT and AutoIRT, arXiv 2410.21033](https://export.arxiv.org/pdf/2410.21033)
- Knowledge tracing: [pyKT, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/75ca2b23d9794f02a92449af65a57556-Abstract.html) · [AKT, arXiv 2007.12324](https://arxiv.org/pdf/2007.12324) · [Replication study, arXiv 2112.15072](https://arxiv.org/pdf/2112.15072) · [DKT2, arXiv 2501.14256](https://arxiv.org/pdf/2501.14256)
- Misconceptions: [Eedi generate-retrieve-rerank](https://www.eedi.com/news/misconception-diagnosis-from-student-tutor-dialogue-generate-retrieve-rerank) · [Eedi LLM benchmark](https://www.eedi.com/news/we-benchmarked-llms-against-purpose-built-models-it-wasnt-close) · [Correct Answer Trap, arXiv 2606.23205](https://arxiv.org/pdf/2606.23205)
- Generative authoring: [e-Literate, ALDA lessons learned](https://eliterate.us/lessons-learned-from-the-ai-learning-designer-project/) · [POCIT on ALDA](https://peopleofcolorintech.com/articles/hbcus-experiment-with-ai-chatbot-that-helps-educators-plan-lessons/)
- Dropout prediction: [Teesside bias-aware dropout study](https://research.tees.ac.uk/en/publications/bias-aware-machine-learning-for-student-dropout-prediction-balanc/) · [Journal of Learning Analytics, accuracy–fairness](https://learning-analytics.info/index.php/JLA/article/view/8543) · [arXiv 2401.06498](https://arxiv.org/html/2401.06498v1)
- Prerequisite GNNs: [Qu et al., AAAI 2024](https://proceedings.mlr.press/v257/qu24a.html) · [Xia et al. 2023](https://api.crossref.org/works/10.1007%2FS11280-023-01194-8)
- Bandits: [ZPDES, arXiv 1310.3174](https://arxiv.org/pdf/1310.3174v2) · [ZPDES 2024, arXiv 2402.01669](https://arxiv.org/html/2402.01669v2)
- Grading: [Multi-scale BERT AES, arXiv 2205.03835](https://arxiv.org/pdf/2205.03835.pdf) · [Yang et al. 2020](https://web.comp.polyu.edu.hk/labimcl/paper/Yang-2020-FindingsEMNLP-AES.pdf)
- Experimentation: [Leung, cross-cluster interference](https://arxiv.org/pdf/2310.18836) · [Spillover-contained clustering + CUPAC](https://arxiv.org/pdf/2602.08569)

Real use cases:

- [LinkedIn Engineering, course recommendations part 1](https://engineering.linkedin.com/blog/2020/course-recommendations-ai-part-one) · [part 2](https://engineering.linkedin.com/blog/2020/course-recommendations-ai-part-two)
- [MATHia DataShop documentation](https://www.stat.cmu.edu/~brian/nynke/726-2021/project%20HCI%20Prereqs%20(Elaine,%20Smeet%20&%20Zhou)/2021-03-09/Carnegie%20Learning%20MATHia%202019-2020%20DataShop%20Documentation.pdf) · [Fairness of BKT, EDM 2025](https://educationaldatamining.org/EDM2025/proceedings/2025.EDM.long-papers.158/index.html)
- [EEF, Eedi evaluation](https://educationendowmentfoundation.org.uk/projects-and-evaluation/projects/diagnostic-questions)
- [Aila transparency record](https://www.gov.uk/algorithmic-transparency-records/oak-national-academy-aila-oaks-ai-lesson-assistant) · [Aila FAQ](https://support.thenational.academy/aila-faqs) · [EEF Aila trial](https://educationendowmentfoundation.org.uk/projects-and-evaluation/projects/aila-teacher-choices-trial)
- [NPR, Georgia State GPS](https://www.npr.org/sections/ed/2016/10/30/499200614/how-one-university-used-big-data-to-boost-graduation-rates)
- [Squirrel AI press release, 2018](https://www.globenewswire.com/news-release/2018/12/20/1669985/0/en/Squirrel-AI-Learning-Appears-at-World-Summit-AI-Founder-Derek-Haoyang-Li-Presents-How-AI-Revolutionizes-Traditional-Educatio) · [Compass List](https://compasslist.com/insights/squirrel-ai-edtechs-ai-based-personalized-tutoring-eases-load-for-students-and-teachers)
- [Adaptiv'Math flyer](https://pedagogie-archive.ac-orleans-tours.fr/fileadmin/user_upload/maths/Au_tour_des_maths/Adaptiv_Math_Flyer_Version_print_191125.pdf)
- [ETS e-rater](https://www.ets.org/erater/about.html)
- [Carnegie Learning UpGrade blog](https://carnegielearning.com/blog/upgrade-ab-testing) · [UpGrade](https://upgradeplatform.org/) · [Digital Promise, 2026 grants](https://digitalpromise.org/2026/04/01/new-grants-advance-math-education-research-through-integration-of-carnegie-learnings-upgrade-tool/)
