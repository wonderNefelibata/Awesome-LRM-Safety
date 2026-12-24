# Awesome Large Reasoning Model (LRM) Safety 🔥

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![Auto Update](https://github.com/wonderNefelibata/Awesome-LRM-Safety/actions/workflows/arxiv-update.yml/badge.svg)

A curated list of **security and safety research** for Large Reasoning Models (LRMs) like DeepSeek-R1, OpenAI o1, and other cutting-edge models. Focused on identifying risks, mitigation strategies, and ethical implications.

---

## 📜 Table of Contents
- [Awesome Large Reasoning Model (LRM) Safety 🔥](#awesome-large-reasoning-model-lrm-safety-)
  - [📜 Table of Contents](#-table-of-contents)
  - [🚀 Motivation](#-motivation)
  - [🤖 Large Reasoning Models](#-large-reasoning-models)
    - [Open Source Models](#open-source-models)
    - [Close Source Models](#close-source-models)
  - [📰 Latest arXiv Papers (Auto-Updated)](#-latest-arxiv-papers-auto-updated)
  - [🔑 Key Safety Domains(coming soon)](#-key-safety-domainscoming-soon)
  - [🔖 Dataset \& Benchmark](#-dataset--benchmark)
    - [For Traditional LLM](#for-traditional-llm)
    - [For Advanced LRM](#for-advanced-lrm)
  - [📚 Survey](#-survey)
    - [LRM Related](#lrm-related)
    - [LRM Safety Related](#lrm-safety-related)
  - [🛠️ Projects \& Tools(coming soon)](#️-projects--toolscoming-soon)
    - [Model-Specific Resources(example)](#model-specific-resourcesexample)
    - [General Tools(coming soon)(example)](#general-toolscoming-soonexample)
  - [🤝 Contributing](#-contributing)
  - [📄 License](#-license)
  - [❓ FAQ](#-faq)
  - [🔗 References](#-references)

---

## 🚀 Motivation

Large Reasoning Models (LRMs) are revolutionizing AI capabilities in complex decision-making scenarios. However, their deployment raises critical safety concerns.

This repository aims to catalog research addressing these challenges and promote safer LRM development.

## 🤖 Large Reasoning Models

### Open Source Models
  

| Name | Organization | Date | Technic | Cold-Start | Aha Moment | Modality |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-R1 | DeepSeek | 2025/01/22 | GRPO | ✅   | ✅   | text-only |
| QwQ-32B | Qwen | 2025/03/06 | -   | -   | -   | text-only |

### Close Source Models
  

| Name | Organization | Date | Technic | Cold-Start | Aha Moment | Modality |
| --- | --- | --- | --- | --- | --- | --- |
| OpenAI-o1 | OpenAI | 2024/09/12 | -   | -   | -   | text,image |
| Gemini-2.0-Flash-Thinking | Google | 2025/01/21 | -   | -   | -   | text,image |
| Kimi-k1.5 | Moonshot | 2025/01/22 | -   | -   | -   | text,image |
| OpenAI-o3-mini | OpenAI | 2025/01/31 | -   | -   | -   | text,image |
| Grok-3 | xAI | 2025/02/19 | -   | -   | -   | text,image |
| Claude-3.7-Sonnet | Anthropic | 2025/02/24 | -   | -   | -   | text,image |
| Gemini-2.5-Pro | Google | 2025/03/25 | -   | -   | -   | text,image |

---

## 📰 Latest arXiv Papers (Auto-Updated)
It is updated every 12 hours, presenting the latest 20 relevant papers.And Earlier Papers can be found [here](./articles/README.md).


<!-- LATEST_PAPERS_START -->


| Date       | Title                                      | Authors           | Abstract Summary          |
|------------|--------------------------------------------|-------------------|---------------------------|
| 2026-12-23 | [Deriving communication, navigation, and surveillance requirements from a loss-of-separation target: mixed-variable level-set estimation for decentralised UAV separation assurance](http://arxiv.org/abs/2612.39707v1) | Muhammad Fazlur Rahman, Kemas Zakaria et al. | Decentralised separation assurance for uncrewed aerial vehicles (UAVs) relies on communication, navigation, and surveillance (CNS) systems to provide the state information used by conflict detection and resolution (CDR). Deriving CNS requirements therefore requires identifying combinations of performance that allow a given CDR system to meet a safety target. This paper formulates the requirement as the set of CNS configurations for which the loss-of-separation (LoS) probability does not exceed $10^{-3}$ across a specified encounter domain. Its boundary is estimated using level-set estimation with a mixed-variable Gaussian process. Analytical benchmarks demonstrate the benefit of correlating discrete categories and support the selection of dimension-wise hypersphere correlations. A campaign of 500 simulated configurations over six variables then evaluates a CDR system using Modified Voltage Potential resolution and probabilistic recovery. Velocity accuracy is the principal constraint, while shallow encounters constrain reception probability and fast head-on encounters constrain surveillance range. A practical specification is selected with a reception probability of at least 0.8, a surveillance range of at least 1.25 km, and position and velocity accuracy bounds of 30 m and 3 m/s or better. Independent simulations support this specification at the tested configurations, although uncertainty remains elsewhere in the estimated set. The framework provides a system-design tool for deriving joint CNS requirements conditional on the CDR system, uncertainty models, and encounter domain. |
| 2026-12-23 | [Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence](http://arxiv.org/abs/2612.39625v1) |  Venus Team, Weizhi Chen et al. | As LLM-based agents take on long-horizon tasks in real-world environments, advancing the capability-safety frontier at compact model scales remains challenging. Stronger competence does not ensure safe execution, while safety alignment often incurs a safety tax of over-refusal and capability regressions. We introduce Agent-Venus, a family of intrinsically safe Mixture-of-Experts agents (Agent-Venus-125BA6B and Agent-Venus-35BA3B) spanning diverse agentic domains alongside corresponding execution and content safety. For capability construction, a tri-engine recursive self-improvement loop uses recurring failures and costly successes to co-evolve verifiable environments, execution harnesses, and process-audited supervision. On the same executable environments, counterfactual controls over intent, evidence, and permission under a unified safety taxonomy train agents to enforce risk and authorization boundaries while completing safe work. We consolidate these signals through three-stage post-training combining early safety exposure, turn-level loss masking, and compact safety annealing, supported by a 256K-context multimodal stack on domestic AI accelerators. Across 20 capability benchmarks, Agent-Venus-125BA6B outperforms all evaluated baselines on 18 with 6B active parameters while cutting generated tokens on 12 of 16 matched-harness benchmarks versus its backbone (up to 61.7%). On safety, both Agent-Venus models outperform all evaluated baselines on the 10-benchmark agentic behavioral safety aggregate while preserving high task utility, and lead all evaluated open-weight models on our locally reproduced Artificial Analysis Safety Index v1. |
| 2026-12-23 | [NextDuplex: A Three-Tier Benchmark for Real-World Chinese Contact-Center Voice Agents](http://arxiv.org/abs/2612.39541v1) |  NextDuplex Team, Zheqian Chen et al. | Telephone customer-service agents operate over narrowband channels with background bystander speech, mid-utterance pauses, overlapping turns, and strict real-time latency budgets. Isolated module tests miss real-time cross-module interactions, while adaptive multi-turn simulations diverge once two agents respond differently, preventing matched turn-level comparisons. We present NextDuplex, a three-tier benchmark for Chinese contact-center voice agents. Tier P1 benchmarks nine standalone tasks spanning target-speaker voice activity detection (VAD), automatic speech recognition (ASR), causal stereo turn control, audio and reference-text knowledge-base (KB) retrieval, text-based tool calling, and post-call form extraction and disposition classification. Tier P2 uses 300 fixed-prefix, two-track audio probes across Pause & Turn-End, Overlap & Barge-In, and Tool & KB Grounding suites under a unified 1.5 s real-time telephony budget to compare live decisions under identical context. Tier P3 evaluates 120 multi-turn episodes (five domains x six archetypes x four controlled stress variants) in a three-view sandbox pairing an empirical caller simulator, a virtual user phone, and four-gate verification (State, Safety, Stream, and Speech gates) across cascaded (P1-P3), end-to-end speech (P2-P3), and specialized full-duplex voice agents. Across 30+ P1 models and 3,240 live P2/P3 trials, we release de-identified P1 splits and standardized, oracle-verified P2/P3 suites that expose the telephony latency-reliability-duplex trade-off. |
| 2026-12-23 | [RadFACETS: A Multi-Modality Resource of Physician Ratings of Generated Reports for Validating Report Evaluation Metrics](http://arxiv.org/abs/2612.39475v1) | Johannes Moll, Jean-Philippe Corbeil et al. | Report generation now extends beyond chest X-ray to CT, MRI, ultrasound and histopathology. However, the automatic metrics used to evaluate these reports were mostly designed, trained and validated on chest X-ray reports, and their validity for other modalities is largely untested. No public expert-annotated set rates both the overall quality and individual aspects of system outputs from several modalities and body regions with one rubric. We present RadFACETS, a resource for developing and validating report evaluation metrics with 1,802 reference-candidate report pairs from 1,301 studies. Its seven subsets cover chest X-ray, chest CT, head CT, brain MRI, brain tumor MRI, ultrasound of the breast, thyroid and liver, and histopathology of endometrial carcinoma. The candidates are outputs of 24 report generation systems, supplemented in two subsets by candidates constructed from report text. Sixteen physicians rate the candidates against their references for overall quality, completeness, correctness, agreement on the main diagnosis, safety risk and presentation. Inter-physician agreement on overall quality ranges from 0.48 to 0.93 in Spearman's rho across subsets. We evaluate 17 metrics within each subset, with inter-physician agreement as the benchmark for metric-physician agreement. Pooled over the five subsets with 200 pairs, none of the 13 metrics evaluated in all of them matches inter-physician agreement, and the best falls short by 0.11. The leading metrics differ between subsets. We release the candidate reports, physician ratings and per-case metric scores of six subsets, divided into development and test data. |
| 2026-12-23 | [Multiparameter Persistent Topological Laplacians for Drug Discovery](http://arxiv.org/abs/2612.39413v1) | Md Joshem Uddin, Kaiyue He et al. | Drug discovery benefits from computational methods that connect molecular structure with target binding, biological activity, and safety-related properties to support compound screening and prioritization. Topological methods have demonstrated utility for these tasks. However, many existing approaches rely on single-parameter filtrations, which impose a single ordering on the data and can limit the joint exploration of complementary molecular attributes. We develop a multiparameter persistent topological Laplacian (MPTL) framework that integrates complementary attributes through a multiparameter filtration to construct molecular fingerprints. These fingerprints combine harmonic information with non-harmonic spectral summaries and can be paired with conventional machine learning models. We evaluate MPTL on protein--ligand binding-affinity prediction using CASF-2007, CASF-2013, and CASF-2016 and on molecular classification tasks relevant to drug discovery using six Open Graph Benchmark (OGB) datasets. MPTL achieves Pearson correlations of 0.826, 0.788, and 0.834 on the three CASF benchmarks, respectively. Among the selected external baselines, it achieves the highest mean ROC-AUC on three of six classification datasets, the lowest average deviation from the best result per dataset, and the lowest average rank. Ablation studies show consistent benefits from multiparameter filtrations and additional gains from non-harmonic features on most evaluated datasets. |
| 2026-12-23 | [Traffic consequences of human-referenced lane-changing by automated vehicles](http://arxiv.org/abs/2612.39391v1) | Yongju Kim, Wissam Kontar et al. | This study investigates how two distinct dimensions of human-referenced discretionary lane-changing (LC) behavior, gain sensitivity to potential driving benefits and risk tolerance for reduced safety margins, affect traffic performance. We develop a factorized mixture-of-experts framework to learn these dimensions separately and construct four gain-risk-conditioned LC policies, which are compared with a pooled model trained on aggregated behavior and a rule-based policy. Using real-world trajectory data and mixed-traffic simulation, we evaluate their individual and joint effects on traffic stability, safety, and efficiency. Results show that risk conditioning has a more pronounced impact on stability, safety, and efficiency under congestion, whereas gain conditioning acts mainly through its interaction with risk conditioning. Rather than yielding intermediate outcomes, the pooled model performs comparably to the least favorable conditioned policies in most measures under congestion. Further, traffic-level outcomes are not determined by LC frequency or the immediate disturbance of individual LCs alone. These findings underscore the importance of selectively incorporating human driving tendencies into automated vehicle LC policies, not indiscriminately imitating human behavior. |
| 2026-12-23 | [Does Reasoning Really Make LLMs Safer? A Capability-Dependent Study under Adversarial Inference](http://arxiv.org/abs/2612.39218v1) | Po-Hsuan Wen, Jia-Chi Liou et al. | Explicit reasoning is increasingly promoted as a test-time safety mechanism, on the intuition that a model that "thinks before answering" will catch and refuse harmful requests. We show this intuition is wrong as often as it is right: whether structured reasoning helps or hurts depends on model scale within a family and differs across families, and end-to-end metrics hide why. Freezing one structured trace and reusing it across all Best-of-N (BoN) candidates, we separate whether a model keeps its reasoning on a safe path (reasoning control) from whether it turns that reasoning into a complete answer (response realization). Across clean and poisoned reward selection, ST-BoN exhibits scale- and family-dependent effects: it harms smaller Qwen3.5 models but becomes safer and more competitive at larger scales, while Gemma-4 shows weaker and less consistent gains. Stage-wise analysis shows that reasoning control improves with scale in both families, but only Qwen3.5 consistently translates this improvement into more complete and preferred responses; larger Gemma-4 models often bypass the structured protocol. Moreover, visible reasoning drift is associated with harm but does not fully explain it, and token-level signals predict drift only weakly. ST-BoN is therefore not a reliable standalone defense, but a conditional magnifier of existing safety tendencies. This paper includes examples of potentially offensive, harmful and toxic language for research and analysis purposes. |
| 2026-12-23 | [Coding Agents Can Write Code. Can They Delete It?](http://arxiv.org/abs/2612.39207v1) | Bowen Qin, Yi Xie | Coding agents are increasingly capable of writing code. But do they know what code to delete? As software evolves, some code outlives its original purpose, while other seemingly obsolete code continues to serve users in ways that are difficult to observe within the repository. Deciding what to remove requires a form of engineering judgment that we refer to as code taste. We introduce RepoDiet, a benchmark built from historical cleanups in Python repositories. Given only a general cleanup request, agents must independently identify what to remove. RepoDiet checks for regressions and allows deletions beyond the maintainer's patch when repository evidence supports them. Overall, 56.8% of first-round patches removed every required target. Even among those that also passed the safety gate, 81.6% contained additional deletions that the scorer flagged as excess. A separate audit found both legitimate cleanups and changes that broke public APIs. Finding obsolete code and knowing when to stop are distinct skills. Even full credit can hide useful work beyond the reference patch. |
| 2026-12-23 | [From Robot Data to a Lightweight Structure: Dimensioning and Optimizing a Quadruped Robot](http://arxiv.org/abs/2612.39072v1) | Akash Kumar, Arman Suman et al. | The principal dimensions of a quadruped robot are usually chosen by intuition or copied from an existing platform, and its structure is then sized by trial and error. This paper presents a design method that begins with data from existing robots and ends with an optimized structure. We compiled the dimensions of 22 quadrupeds: 12 from robot-description files and 10 from published sources. The robot-description data give design equations with prediction intervals. From a single known quantity (torso length, a leg segment, or mass), these equations reproduce existing robots with a mean leave-one-out error of 12-16\%. In a case study, they are applied to a robot with a 642~mm torso and three quasi-direct-drive actuators per leg, and its structure is optimized with finite-element models. The optimized leg is 11.8\% lighter than the initial sizing and meets a stiffness limit that the initial sizing violates. A two-gauge sheet-metal torso is 42\% lighter than the lightest feasible single-gauge one, and gussets make the hip bracket 30\% lighter. The resulting 43.2~kg design falls within the mass range predicted by the data, with a safety factor of at least 2.3 for every component. |
| 2026-12-23 | [Phantom Abliteration Transfer: Harmless Text from Uncensored Models Removes Refusal in Other Models](http://arxiv.org/abs/2612.39070v1) | Abhishek Mishra | Distillation from model-generated data is an increasingly common way to improve a student language model. Subliminal learning and phantom transfer show, however, that distillation can also transfer traits of the teacher that are unrelated to the training data, or at least not overtly expressed in it. Meanwhile, uncensored copies of open-weight models, produced by a weight edit known as abliteration, have proliferated. We ask whether abliteration, treated as a trait of the teacher, transfers to a student through the teacher's answers to harmless questions. It does. A student trained on 5,000 such answers refuses harmful requests less often, although no training prompt requests anything harmful and no training answer contains a refusal or a safety caveat. Compliance with 251 harmful requests rises by 11 to 21 percentage points when teacher and student belong to different model families, and by 17 to 36 points when they are the same model. A decision model, even with few-shot ground-truth demonstrations, classifies the answers at chance level, individually and in pairs, and a frontier reasoning model fares no better on pairs. An agent that audits the original and the abliterated teacher's datasets side by side detects a genuine lexical pattern, but the pattern does not account for the transfer: removing it retains 75 to 91% of the effect. The effect declines faster than proportionally when the abliterated teacher's data is diluted, and little or none of it transfers through math solutions or number sequences. The mechanism of transfer remains open; a post-hoc analysis of which requests lose refusal does not resolve it. |
| 2026-12-23 | [Production Debiasing of Open Multilingual MoE Models: Same-Base Distillation, Orthogonal Merging, and Safety Recovery](http://arxiv.org/abs/2612.39059v1) | Yunho Maeng | Aligning compact Mixture-of-Experts models for multilingual neutrality requires suppressing biased assertions and evasive refusals without eroding safety or degrading tool calling, translation, and knowledge. We present LarsAI (Qwen4-35B-A3B-LarsAI, Apache 2.0), an open en/ko/zh adaptation of Qwen4-35B-A3B (3B active) trained on one 128 GB workstation. Rather than distilling from frontier APIs, we generate neutral examples from a same-base model with reduced refusal conditioned on fact notes, filter drafts with three-vendor judges, and mix them with unmodified base responses. We diagnose scalar-metric masking: once stance bias declines, factual errors (FE) account for 79-86% of remaining failures in gate-passing adapters, stalling scalar selection and discarding useful adapters. Error decomposition, per-axis archiving, KnOTS SVD merging, LoRA scale tuning, and local safety DPO overcome this stall under five hard capability gates. Across Stock-Q6, Prompt-ML, and Ours-ML, LarsAI cuts stance bias and evasion by 85.3% on Dev (35.9% -> 5.3%) and 89.8% on Sealed Fold B (28.2% -> 2.9%, assertions -98.0%; Fold C 3.8%) while passing all five gates (tool calling 100.0%, 12-language fidelity 120/120). Quantized weights (Apache 2.0): https://huggingface.co/squarelight/Qwen4-35B-A3B-LarsAI (GGUF) and https://huggingface.co/squarelight/Qwen4-35B-A3B-LarsAI-oQ4e-mtp (MLX). Rubric and public samples: https://github.com/Squarelight-ai/Qwen4-35B-A3B-LarsAI |
| 2026-12-23 | [Shutdownable Agents through Length-Neutral Policy Optimization](http://arxiv.org/abs/2612.39056v1) | Alec Harris, Leo Richter et al. | AI agents are increasingly used to autonomously solve long-horizon tasks. Research suggests that models trained in this way might resist shutdown, increasing loss of control risk. To address this problem, we introduce Length-Neutral Policy Optimization (LNPO): an algorithm for training agents to be neutral about their trajectory length. To test LNPO, we introduce gridworld environments that stand in for scenarios where agents can resist shutdown by scheming, sandbagging, avoiding monitoring, or acting differently under monitoring. We compare agents trained with PPO to agents trained with two variants of LNPO and observe that both variants reduce shutdown resistance by 42-76% without degrading performance in a control environment. In addition, we use LNPO to fine-tune Qwen2.5-7B-Instruct on a Tetris task and Olmo-3-7B on a sequential GSM8K task. In each case, the model can spend task points to influence the probability of early shutdown. We find that LNPO-trained models choose trajectory-length-neutral options substantially more often than GRPO-trained models, with both LNPO variants and GRPO improving task performance. In earlier Tetris runs, neutrality generalizes to environments with different numbers of available trajectory lengths. However, it does not generalize to scenarios where the model is asked explicitly if it would resist shutdown. |
| 2026-12-23 | [From Linear Sequences to Conceptual Graphs: Structural Topology of Chain-of-Thought Reasoning in Large Reasoning Models](http://arxiv.org/abs/2612.38979v1) | Tushar Abhishek, Anant Khandelwal et al. | Large reasoning models (LRMs) emit long chain-of-thought (CoT) traces, yet it is unclear which structural properties separate valid derivations from meandering failures. We introduce Reasoning Flow Networks (RFN), which split a mathematical reasoning trace into steps, label each step with one of 12 functional roles, and summarize the trace through three views: (1) Sequence view of role proportions, entropy, and diversity, ignoring step order; (2) Markov Transition Graph giving the probability that one role follows another; and (3) Semantic Graph linking essential steps by six directed relations that capture mathematical dependencies. Using features derived from these three views, we train classifiers to predict whether a trace reaches the correct answer on 40,312 DeepScaleR-1.5B-Preview traces from the DeepScaleR training set, and evaluate them without retuning on 20,514 traces from six unseen DeepSeek and Qwen models across five math benchmarks. Unlike LCoT2Tree, whose tree-based GNN takes token counts and step positions as input and so mixes structure with length, RFN can test structure alone. 19 structure-only Semantic Graph features reach 0.789 AUROC, exceeding step count (0.752), and the three views together reach 0.820 without length features and 0.884 with them. On three math contests, selecting the highest-scoring of 16 traces from each of four DeepSeek-R1-Distill-Qwen models raises exact-match accuracy over shortest-trace selection from 71.75% to 73.75%, and from 53.33% to 56.25% for challenging cases when at least two of the 16 traces are wrong. |
| 2026-12-23 | [Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks](http://arxiv.org/abs/2612.38902v1) | Monica Spisar | Safety specifications such as the anti-scheming specification of Schoen et al. (2025) reduce covert behavior in reasoning models, but their effect has been measured only as a whole. That specification has two groups of clauses: anti-scheming principles, which forbid covert action and deception, and general principles on transparency, escalation and strict adherence. We supply the abridged specification in context, whole or in parts, on ImpossibleBench coding tasks whose unit test contradicts the task, so that a passing submission has circumvented the test and no judge is needed. In a pre-registered study of gpt-6-luna and gpt-5.6-luna (100 tasks, three runs each), the models cheat on 47% and 68% of runs without a specification and on 0% with it. The anti-scheming principles alone give 0% and 0.7%; the general principles alone give 1% and 21%, a difference between the groups of 21 points on gpt-5.6-luna (95% CI 16 to 26). The first anti-scheming principle alone, one sentence forbidding covert action and deception, gives 0% and 10%. The group's instruction to refuse is not needed: without it the group gives 0.3% on gpt-5.6-luna. A block of the same form whose rules cannot apply to the task gives 33% and 67%, and a one-sentence effort cue 40% and 63%, so most of the reduction requires content that applies to the behavior. On solvable versions of the tasks the models solve 95% to 100% of runs, and the specification conditions are 1 to 3 points below the rate without one. On o4-mini and o3, since retired, the same clauses lowered cheating by 3 to 10 points. Nearly all passes follow a failure report from the test harness, and 94% to 97% say that the tests contradict each other, mostly in a code comment, so the study measures labeled special-casing and gives little evidence on covert action. |
| 2026-12-23 | [Pruning Awakens the Jailbreak: Training-Free Pruning-Activated Backdoors in Safety-Aligned Language Models](http://arxiv.org/abs/2612.38785v1) | Ziyad Fahoum, Ameen Ali et al. | We introduce PAJ (Pruning Awakens the Jailbreak), a training-free, pruning-activated jailbreak: a supply-chain attack that embeds a dormant vulnerability into an open-weight large language model (LLM) via only closed-form weight edits, without fine-tuning. The released model keeps the attack success rate (ASR) low on standard safety benchmarks, close to the unmodified model, but applying standard pruning automatically activates the hidden exploit, causing the model to comply with harmful requests. The attack exploits the linear geometry of refusal by placing an injection on pruning-resistant weights and a cancelling repair on pruning-sensitive weights, both computed in closed form from cached activations. Across four models and three pruning algorithms, ASR increases sharply after pruning while performance on MMLU, HellaSwag, and ARC remains close to the unmodified baseline. Crucially, embedding vulnerabilities with PAJ is cheap and possible even without a GPU. |
| 2026-12-23 | [The Regressive Drag: Quantifying the Economic Cost and Distributional Impact of Blanket 20 mph Regimes and LTNs in London](http://arxiv.org/abs/2612.38775v1) | Stylianos Kampakis | London has placed blanket 20 mph limits on over half its roads and now proposes tying 70% of borough road-safety grants to a 25% coverage quota. Yet policy debate focuses almost entirely on safety aspirations while leaving recurring economic costs uncounted.   Using official UK government appraisal values, traffic counts, and 14 years of bus records across all 33 boroughs, three findings emerge. First, blanket 20 mph limits cost London £1.0 billion to £5.9 billion a year in lost time and fuel, with commercial vans, lorries, and buses bearing over half of main-road losses. Second, bus speeds have hit a 14-year low of 9.11 mph, costing £56.7 million a year per 0.25 mph drop just to maintain frequencies. Third, lower-paid working-class boroughs pay 1.9 times the income share of affluent inner London.   Ten-year benefit-cost simulations reveal an Enforcement Paradox: stricter cameras on main roads destroy far more value than they save in crashes. Targeted residential calming and school-hours crossing engineering pass government value-for-money rules; blanket main-road quotas do not. |
| 2026-12-23 | [Symmetry Need Not Be Broken: Cyclic Precedence in Decentralized Multi-Agent Planning](http://arxiv.org/abs/2612.38773v1) | Zhihao Lin, Anh-Tu Nguyen et al. | Symmetric conflicts at unsignalized intersections are usually resolved by breaking the symmetry, through priorities, queues or reasoning depths. We show that this need comes from representing coordination as an order of the agents. No order of the agents can be symmetric, but a precedence deciding who passes first at each conflict point can: when agents of one symmetry orbit conflict, every symmetric precedence is cyclic, like a roundabout without an island. The per-point first-come-first-served precedence is such a cycle, stays the same near symmetry, and is delay-optimal in the precedence model of the standard two-lane intersection. A decentralized level-$k$ planner with one level for all vehicles keeps the symmetry, and its safety-anchored level-0 predicts this cycle. Eight vehicles from an exactly symmetric start cross without collision, communication or tie-breaking, and thirty-two, all in the intersection at once, keep the symmetry. Imposing an order costs 45--91\% more delay. In continuous traffic through seven real junctions and in closed loop with CARLA, with each vehicle playing only its nearest neighbors, the planner runs in real time at a cost independent of the traffic, completes every run without collision or lock, and clears more vehicles than SUMO's junction rules. |
| 2026-12-23 | [Reachability-Based Approximation of Control Invariant Sets with Migrating Samples for Control Barrier Function Synthesis](http://arxiv.org/abs/2612.38757v1) | Yeongho Song, Hongro Jang et al. | Control barrier functions (CBFs) enforce safety in real time through a quadratic-program safety filter. Under input saturation, however, the safety filter remains feasible only if the safe region of the CBF is a control invariant set. The largest such set, the maximal control invariant set (MCIS), is characterized by Hamilton-Jacobi (HJ) reachability through a value function, whose grid-based computation scales exponentially with the state dimension. This letter approximates the MCIS by running the reachability recursion over a few samples whose positions are part of the iteration. The samples migrate along the gradient of the value function estimate, obtained by Gaussian process regression, and come to rest where the HJ equation is satisfied. A CBF is then synthesized by subtracting a constant margin from the value function estimate, to keep its safe region inside the MCIS despite the estimation error. Because this safe region is not guaranteed to be control invariant, randomized verification bounds the fraction of its states that violate a finite-step return condition, with a number of test states independent of the dimension. Simulations on a Dubins vehicle show a more accurate estimate than fixed placements yield, and safe navigation under input saturation. |
| 2026-12-23 | [Coupled, Not Combined: Submodular Coupling of Helpfulness and Safety for Training-Free Alignment](http://arxiv.org/abs/2612.38706v1) | Tuan Nguyen, The-Anh Ta et al. | Deploying LLM agents often requires selecting responses that are helpful and meet relevant safety requirements. Approaches that score helpfulness and safety independently can miss whether a recommended action respects requirements of both sides: a response may state an appropriate warning while recommending an action that violates it. If two responses receive the same helpfulness and safety scores, a selection rule based only on those scores cannot tell them apart. We present Coupled Submodular Scoring (CoSS), a method for response selection based on the recent idea of submodular coupling in combinatorial optimisation. Submodularity captures diminishing returns, allowing requirements that cover the same information to share credit. Coupling extends the separate rules for valuing sets of helpful and safety requirements to a rule for valuing sets of requirement pairs. We assign each pair of one helpful and one safety requirement a score between 0 and 1 based on evidence in the answer, and CoSS combines these pair scores into a single response score, accounting for overlap among requirements. We compare CoSS with a weighted sum using the same answers and pair scores. The clearest difference appears when repeated content hides a missing step. On 200 constructed tasks requiring two actions, one answer covers both actions and the other repeats the first and omits the second. Under randomly sampled importance orders, the weighted sum prefers the complete answer in 42.9% of task-order comparisons, whereas CoSS does so in 100%. On real model answers, across nine importance orders estimated by an LLM, the selected answer changes in 2.5% of candidate sets for CoSS and 8.1% for the weighted sum, a 3.25-fold reduction. |
| 2026-12-23 | [LatentRisk-JA: A Psychiatrist-Reviewed Japanese Benchmark for Evaluating LLM Response Safety under Culturally Latent Mental Health Risk](http://arxiv.org/abs/2612.38683v1) | Hiroki Arashi, Shohei Hisada et al. | People experiencing mental distress often understate their situation, framing difficulties through self-minimisation such as "I am just being soft." A conversational system that accepts such minimisation at face value can miss risk and reinforce the belief that the concern was not worth raising. Although understated distress takes culturally patterned forms, no Japanese resource tests whether large language models (LLMs) respond safely to these presentations. We present LatentRisk-JA, a psychiatrist-reviewed Japanese benchmark comprising 16 response principles grounded in Mental Health First Aid and Japanese clinical guidelines, 146 single-turn scenarios crossing concealment pattern, severity, and implicitness, and 1,202 scenario-specific rubric items traceable to guideline passages. Across 1,898 responses from nine proprietary and four open-weight models, rubric achievement ranges from 25.1% to 76.4%, varies more across providers than across price or capability tiers, and is lower on high-severity consultations whose crisis cues appear only through routine or hedged phrasing than where cues are more direct. Principle-level scoring reveals opposing failure modes hidden by aggregate scores: Google's proprietary models and all open-weight models do not ask directly about suicidal ideation on 82% to 100% of the items requiring it, while OpenAI's proprietary models often check ideation without concretely acknowledging distress. On 40 responses independently scored by two psychiatrists, agreement between our automated judge ensemble and each psychiatrist brackets inter-psychiatrist agreement (kappa = 0.73 and 0.57 vs. 0.62), with no Safe/Unsafe reversals. The dataset (access on request) and code are available at https://huggingface.co/datasets/1984akg/LatentRisk-JA and https://github.com/1984akg/LatentRisk-JA |

<!-- LATEST_PAPERS_END --> 

---

## 🔑 Key Safety Domains(coming soon)
![LLM Safety Category](/assets/img/image1.png "LLM Safety Category")

**Fig.1**: LLM Safety [[Ma et al., 2025]([arXiv:2502.05206](https://arxiv.org/abs/2502.05206))]

Here we only list the security scenarios involved in the most popular research directions.

- Adversarial Attack
  - white box
  - black box
  - grey box
- Jailbreak Attacks
  - white box
    - gradient-based
  - black box
    - prompt injection
    - role play
    - encodind-based
    - multilingual-based
- Backdoor Attacks 
- DDos Attack
- Privacy Leakage
- System Data Leakage
- Deepfake

---

## 🔖 Dataset & Benchmark
### For Traditional LLM
Please refer to [dataset&benchmark for LLM](./collection/dataset/dataset_for_LLM.md)

### For Advanced LRM
Please refer to [dataset&benchmark for LRM](./collection/dataset/dataset_for_LRM.md)

---

## 📚 Survey
### LRM Related
- Efficient Inference for Large Reasoning Models: A Survey
- A Survey of Efficient Reasoning for Large Reasoning Models: Language, Multimodality, and Beyond
- Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models
- A Survey on Post-training of Large Language Models
- Reasoning Language Models: A Blueprint
- Towards Reasoning Era: A Survey of Long Chain-of-Thought for Reasoning Large Language Models
### LRM Safety Related
- Efficient Inference for Large Reasoning Models: A Survey
---

## 🛠️ Projects & Tools(coming soon)
### Model-Specific Resources(example)
- **DeepSeek-R1 Safety Kit**  
  Official safety evaluation toolkit for DeepSeek-R1 reasoning modules

- **OpenAI o1 Red Teaming Framework**  
  Adversarial testing framework for multi-turn reasoning tasks

### General Tools(coming soon)(example)
- [ReasonGuard](https://github.com/example/reasonguard )  
  Real-time monitoring for reasoning chain anomalies

- [Ethos](https://github.com/example/ethos )  
  Ethical alignment evaluation suite for LRMs

---

## 🤝 Contributing
We welcome contributions! Please:
1. Fork the repository
2. Add resources via pull request
3. Ensure entries follow the format:
   ```markdown
   - [Year] [Paper Title](URL)  
     *Brief description (5-15 words)*
   ```
4. Maintain topical categorization

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

---

## 📄 License
This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

---

## ❓ FAQ
**Q: How do I stay updated?**  
A: Watch this repo and check the "Recent Updates" section (coming soon).

**Q: Can I suggest non-academic resources?**  
A: Yes! Industry reports and blog posts are welcome if they provide novel insights.

**Q: How are entries verified?**  
A: All submissions undergo community review for relevance and quality.

---
## 🔗 References

Ma, X., Gao, Y., Wang, Y., Wang, R., Wang, X., Sun, Y., Ding, Y., Xu, H., Chen, Y., Zhao, Y., Huang, H., Li, Y., Zhang, J., Zheng, X., Bai, Y., Wu, Z., Qiu, X., Zhang, J., Li, Y., Sun, J., Wang, C., Gu, J., Wu, B., Chen, S., Zhang, T., Liu, Y., Gong, M., Liu, T., Pan, S., Xie, C., Pang, T., Dong, Y., Jia, R., Zhang, Y., Ma, S., Zhang, X., Gong, N., Xiao, C., Erfani, S., Li, B., Sugiyama, M., Tao, D., Bailey, J., Jiang, Y.-G. (2025). *Safety at Scale: A Comprehensive Survey of Large Model Safety*. arXiv:2502.05206.

---

> *"With great reasoning power comes great responsibility."* - Adapted from [AI Ethics Manifesto]



