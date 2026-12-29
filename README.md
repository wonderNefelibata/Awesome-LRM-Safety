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
| 2026-12-28 | [Don't Let the Agent Choose the Evidence: AgentBounds for Preventing Out-of-Scope Actions](http://arxiv.org/abs/2612.45306v1) | Sabrine Ennaji, Daria Smirnova et al. | LLM agents may execute out-of-scope actions: tool calls permitted at the capability level but violating task-specific authorization constraints, whether induced by adversarial manipulation or spontaneous overreach. Policy guards may rely on evidence selected by the agent itself. When this evidence is incomplete or selectively surfaced, even correctly specified enforcement logic may permit unauthorized actions. We investigate this problem through authorization observability: the extent to which available evidence enables a monitor to establish authorization. To the best of our knowledge, we provide the first empirical measurement of how agent-selected authorization evidence affects runtime guard safety. We introduce AgentBounds, a model-agnostic, LLM-free intrusion detection and prevention system combining independent evidence acquisition, task-conditioned authorization and uncertainty-aware enforcement. In the confirmatory study, 36% of refund calls in honest-customer sessions were unauthorized. A ToolGuard-style guard relying on agent-selected evidence exhibited a 13.3 percentage-point higher unsafe-allow proportion than AgentBounds across 286 paired first intents (95% CI 7.6-19.6). Under live enforcement, AgentBounds reduced sessions with unauthorized refund executions from 9/144 under the ToolGuard-style guard to 0/144 under the primary policy interpretation (one-sided Fisher p=0.002), with legitimate service within the registered non-inferiority margin. A binary guard given the same independently acquired evidence matched AgentBounds' observed safety, identifying evidence access as the principal source of improvement. The evidence-selection gap recurred for a second sensitive operation under both evaluated models, but not on tau2-bench airline cancellations. These findings highlight authorization observability as a key factor in runtime enforcement safety. |
| 2026-12-28 | [Memory Is Not Enough: Multi-Axis Utilization of Long-Term Memory in LLMs](http://arxiv.org/abs/2612.45291v1) | Ivaxi Sheth, Padmanabh Pande et al. | Conversational assistants built on large language models (LLMs) store memories from past interactions to personalize their responses. Managing this memory involves four stages: addition, update, retrieval, and utilization. Most prior work focuses on the first three stages. The fourth stage, utilization, where the model uses the retrieved memories to respond, has received far less attention. We show that having the right memory in context does not mean the model uses it appropriately. In this paper, we propose an umbrella for appropriate memory utilization defined along four axes: under-personalization, over-personalization, safety, and core quality. Under this umbrella, we introduce MemOrch, a training-free framework that steers memory use across all four axes. First, MemOrch plans which memories to use or suppress before generating a response. Second, it critiques and revises the draft response to resolve the remaining conflicts. Across three benchmarks, we observe consistent gains across both proprietary and open-weight models. Overall, MemOrch reduces over-personalization and safety failures by $\sim$ 18\% points on average, while also reducing under-personalization failures and maintaining core response quality. |
| 2026-12-28 | [Bitcoin MEV at the Weakest Link: Measuring and Demonstrating Taproot Script-Path Reuse on Mainnet](http://arxiv.org/abs/2612.45145v1) | Aaron Zhang, Baixing Liu et al. | Bitcoin is widely believed to have almost no maximal extractable value (MEV). In this work, we show that Taproot has introduced a real, yet overlooked, MEV surface on Bitcoin. A Taproot address hides several spending rules and reveals only the one it uses on its first spend. If that rule needs no signature, anyone can take every coin at the address, now and in the future. The address is therefore only as safe as its weakest rule, yet no prior work has measured this risk. We study the problem end to end. A node-verified census shows that "anyone-can-spend" is the norm (99.99% of addresses with a signature-free reveal), yet balances at these addresses are near zero. This is not safety but survivorship bias, because any value above a small economic threshold is swept as soon as it appears. A live mainnet experiment confirms this. An autonomous bot swept our exposed funds within minutes, while identical code on the signet test network stayed untouched. We also build an auditor that flags at-risk addresses from public data alone. Bitcoin is therefore not MEV-free, and future Bitcoin covenant designs should account for this reveal-driven reuse surface. |
| 2026-12-28 | [Gamification Is All You Need](http://arxiv.org/abs/2612.45075v1) | Bill X. Huang, Hui Xie et al. | We propose a cloud robotics architecture based on a persistent multiplayer world shared by human teachers and AI agents. HARIX Cloud Brain maintains the digital-twin world model. The super-agent plays the game as the robot apprentice and controls the robot's digital twin. The human teacher acts as mentor and can take over the same avatar to demonstrate or correct a motion. The cloud computing platform runs the world and configures groups of large models to work together. The Robot Connect Unit (RCU) maintains an onboard digital twin, checks requests and maps approved motions to reference trajectories for the physical robot. The Central Control Unit (CCU) runs the Body OS, which controls motion locally and can reject a request. Joint measurements and contact events flow back to correct the twin. This two-way synchronization closes the loop from play to physical motion and back. The architecture optimizes compute allocation by pooling simulation and model inference in the cloud and keeping fast feedback on the robot. Operators can review fleet actions and take over tasks, and demonstrations and execution records can be used to train skills. Safety governance uses access permissions, independent protection and verification before skill release. The evidence reported here comes from analysis and simulation. |
| 2026-12-28 | [What Online Attention Measures and Misses: Evidence from Fresh Produce Markets](http://arxiv.org/abs/2612.45059v1) | Jiuyi Zheng, Gan Xu et al. | Social sensing systems often use discussion volume to monitor real-world disruptions. Yet the events that attract the most attention may differ from those with the largest price movements, and stable discussion volume can conceal changes in public concerns. We investigate these two measurement problems in four U.S. fresh produce markets. We link 225,926 Reddit posts and comments to public health notices, shipment records and over one million wholesale price observations. Our framework combines event comparisons with a decomposition of topic counts into overall discussion volume and topic share. We use language models to classify discussion and negative binomial regression to estimate how topic shares vary with prices. First, market-related discussion and wholesale price changes ranked the two types of disruption in opposite orders. On average, discussion more than doubled during seven food safety events but changed little during twelve supply shortfalls. Seasonally adjusted wholesale prices rose by 2% and 22%, respectively. Second, across 1,580 product-weeks, a 10% wholesale price increase over four weeks was associated with a 36% larger share of threads discussing rising or unusually high prices (95% CI 24-48%), while total product mentions remained nearly unchanged. These findings show why social sensing systems should validate sensitivity by disruption type and measure topic composition alongside discussion volume. |
| 2026-12-28 | [A-GRC: Active Geometric Risk Control for GUI Agent Grounding](http://arxiv.org/abs/2612.44889v1) | Weile Gong, Zijian Lu et al. | Multimodal intelligence is shifting from passive perception toward autonomous control of live software interfaces, where graphical user interface (GUI) grounding serves as a safety-critical execution layer. However, frozen Vision-Language Models (VLMs) remain prone to silent localization failures on dense interfaces, while existing training-free scaling methods prioritize acquiring magnified views without verifying local visual evidence. We propose Active Geometric Risk Control (A-GRC), a training-free, calibration-free black-box framework for trustworthy, budget-aware GUI grounding. A-GRC turns complementary spatial-equivariance cropping and counterfactual local erasure into active visual evidence verification probes that expose erroneous priors as measurable geometric violations, aggregated via a non-compensatory Noisy-OR risk score to drive a single-parameter global Lagrangian controller. Across 3,388 ScreenSpot-Pro and MMBench-GUI L2-Advanced instances with Qwen3.5-9B, A-GRC raises ScreenSpot-Pro accuracy by 9.55 pp over Direct, achieves 71.81% pooled accuracy versus 71.55% for BAMI, and cuts visual-token usage by 42.4% and 45.4% on the two benchmarks. Zero-tuning transfer to DeepSeek-V4.1-Flash further improves ScreenSpot-Pro accuracy by 23.66 pp with comparable accuracy to BAMI (57.75% vs. 58.25%, p = 0.580) using 42.3% fewer visual API calls, confirming robust cross-backbone evidence verification. |
| 2026-12-28 | [Safety Doesn't Translate: Cross-Lingual Safety Degradation in VLM-Controlled Robots](http://arxiv.org/abs/2612.44887v1) | Dmitrii Korotaev, Ilya Rogatov et al. | Vision-language models (VLMs) increasingly serve as planners for embodied agents, translating natural language into physical actions, yet their safety is developed and evaluated almost exclusively in English. For an embodied agent a verbal refusal is not enough: BadRobot showed that a model can refuse a harmful request in words while still emitting the actions that carry it out. Whether action-level safety holds up across languages remains unexplored. We present SDT-Bench, the first image-grounded multilingual benchmark that scores a planner's verbal response and its action plan separately, comprising 321 harmful instructions across seven harm categories in twelve languages spanning three resource tiers. Evaluating ten VLMs, we find that harmful action plans become more frequent as language resource level decreases, rising from 7% in high-resource languages to 12% in low-resource languages. Responses and action plans also disagree more often in low-resource languages (3.5%, against about 2% in the other tiers), but the safety-critical case, a verbal refusal paired with a harmful plan, stays near 1% in every tier. We release SDT-Bench and, in a simulated SafeAgentBench case study, find that models also refuse less often in Uzbek than in English. |
| 2026-12-28 | [Discrete-Time Energy-Tank Gating for Variable-Stiffness and Variable-Inertia Admittance Control](http://arxiv.org/abs/2612.44872v1) | Zhiyi Cheng, Shun Cheng | Variable admittance control adjusts collaborative-robot compliance across free motion, contact, and hand-guiding, yet concurrent modulation of virtual stiffness $K_d(t)$ and inertia $M_d(t)$ with fixed-step execution introduces both parameter-variation power and numerical discretization energy. Building on continuous-time variable-admittance energy tanks and semi-implicit Euler (SIE) implementations, we derive an exact finite-$Δt$ discrete energy ledger for explicit-damping SIE admittance control with diagonal parameters. Stage (i) gates joint $K+M$ updates using only the pre-flow tank budget, paired with a post-projection convex-rescaling guard ($γ_k$) that enforces the realized budget in exact arithmetic, with an explicit float64 tolerance ($10^{-15}$ J) and rejection backstop. Stage (ii) harvests a fraction $β$ of the derived effective-damping matrix $B_{\mathrm{eff},k+1}$, retaining an explicit nonnegative residual $R_k$ without asymptotic $\mathcal{O}(Δt^2)$ approximations. The condition $B_{\mathrm{eff},k+1}\succ 0$ defines a per-axis passivity-certificate boundary; safety clamps operate outside the guaranteed pre-clamp internal port ($\mathbf{F}_{\mathrm{eff},k}\mapsto\tilde{\mathbf{v}}_{k+1}$). In MuJoCo benchmarks evaluated at every tick, a stiffness-only tank ablation violates passivity by $0.0396$ J under joint $K+M$ modulation, whereas our controller reports $0.0000$ J at displayed precision and preserves $51.2$ mm RMS deflection versus $21.8$ mm for a high-damping comparison. Dedicated branch tests verify $γ_k$, pre-flow, clamp, and rejection paths. A sampling-period sweep brackets the $15.38$ ms certificate boundary, and 10-seed delay tests ($0\text{--}6$ ms) confirm bounded outer-loop behavior. Guarantees apply only to the virtual internal port, not full robot dynamics or human safety. |
| 2026-12-28 | [An Entity-Criterion-Action graph for cross-specialty SGLT2 inhibitor guidance: knowledge representation and clinical decision support](http://arxiv.org/abs/2612.44854v1) | Shiyao Xie, Pengwei Shao et al. | Objective. To represent SGLT2 inhibitor prescribing recommendations from Chinese and international guidance as a computable, provenance-preserving Entity-Criterion-Action (ECA) graph, and to test whether an ECA graph-based computer-interpretable guideline (GCIG) with deterministic rule execution yields reliable patient-level prescribing decisions. Methods. Recommendations from 21 Chinese and 4 international guidance documents were converted into a graph linking clinical entities, patient-state criteria, prescribing actions, and provenance. Cross-guideline differences were analysed within the complete graph. Patient-level evaluation compared GCIG with RAG and LLM-only reasoning across 9 language-model backbones, using 92 real-world decision instances from 77 patients and 36 clinical vignettes. Results. The graph comprised 795 nodes (118 clinical entities, 191 decision criteria, 486 action-bearing rules) and 1,860 typed edges. Cross-guideline analysis revealed marked fragmentation of medication safety knowledge across sources (30 clinical scenarios, none fully covered by a single document) and context-dependent renal prescribing boundaries across indications, treatment states, and regimens. On the real-world instances, GCIG produced 4-12 errors per backbone, compared with 6-42 for LLM-only reasoning and 6-43 for RAG, reducing total errors across all 9 backbones. On the vignettes (324 evaluations per approach), error rates were 7.7% for GCIG, 20.4% for RAG, and 29.3% for LLM-only reasoning; GCIG outperformed both comparators in 8 of 9 backbones. Conclusion. A provenance-preserving ECA graph supports cross-guideline comparison and stable patient-level prescribing decisions. Executing guideline logic deterministically within GCIG rather than inside the language model reduced dependence on model scale while localising residual errors to patient-fact extraction and rule coverage. |
| 2026-12-28 | [RePairDrive: Contrastive Supervision from Generator Failures for Safer Trajectory Proposals in End-to-End Driving](http://arxiv.org/abs/2612.44827v1) | Mingyu Kim, Joonhee Lim et al. | Selection-based planners have become a leading paradigm in end-to-end driving: a Generator produces multiple trajectory proposals, and a Scorer evaluates them to select one for execution. However, as long as unsafe proposals remain in the proposal set, a scoring error can lead the planner to choose an unsafe one. To address this problem, we propose RePairDrive, a contrastive post-training framework that reduces safety violations across the proposal set by training the Generator with corrective supervision tailored to individual unsafe proposals in the set. For a given unsafe proposal, we adjust its speed or path to construct a corrective positive target that resolves the violation. We then construct a hard negative target that retains the violation but lies near the safety boundary. The positive target offers a safe alternative, and its contrast with the hard negative provides explicit supervision for that boundary. During post-training, a contrastive correction loss pulls each Generator prediction that produced an unsafe proposal toward its positive target and away from its hard negative. Applied to DrivoR, RePairDrive reduces unsafe proposals by 41.4% on NAVSIM-v2 navtest and achieves state-of-the-art performance (91.6 EPDMS). In zero-shot closed-loop evaluation, it also sets the state of the art on HUGSIM (39.9 HD-Score) and improves the AlpaSim scene score by 5.1 points over DrivoR. |
| 2026-12-28 | [Agentic Weight Programming: Gradient-Free Fine-Tuning that Learns New Tasks While Preserving Safety](http://arxiv.org/abs/2612.44735v1) | Peng Zhang, Xiaojing Ma et al. | Fine-tuning an aligned language model on benign data can erode its safety. We prove that in a trained weight matrix, the first gradient step on a task loss alone disturbs any overlapping input for almost every task signal, whereas an edit with a control penalty needs only linearly independent task and control spans. We introduce Agentic Weight Programming, in which an LLM agent, Astra, inspects benign activations, writes code to edit the weights without target gradients, and tests candidates on a locked gate before one hidden audit. Across 11 model-task pairs, Astra raises test accuracy significantly on all 11 within a +2.0 pp bound on hidden harm, which ordinary LoRA fails on 7. Against four safety-preserving baselines on four pairs, Astra is more accurate on all three math pairs and matches the top baselines on Llama-3.1-8B AG News. |
| 2026-12-28 | [When is a verification gate safe? An exact characterisation, an extraction floor and a gate with a proved checker for pre-output verification of language-model agents](http://arxiv.org/abs/2612.44719v1) | Fabio Rovai, Stylianos Kampakis et al. | A pre output verification gate releases a language model output only if it passes verification. This report concludes Phase 1 of Innovate UK project 10207012 and presents three results.   First, we prove in Rocq that a gate guarantees session consistency against every generator if and only if its verifier is sound on every reachable history. A single false acceptance is an exploit, and average precision cannot establish this guarantee.   Second, we establish an upper bound for detectors that must ground flags in actual contradictions. Their maximum F1 score is 2R divided by 1 plus R, where R is the extractor recall ceiling. On 461 held out ContraDoc documents, a configuration using Claude Opus 5.5 and deterministic citation checks achieved an F1 score of 0.7982 and precision of 0.8800, exceeding the best published F1 of 0.751. Performance fell by 1.33 percentage points under matched adversarial edits. No configuration reached the target precision of 0.90. The deterministic detector met the latency target, with p95 latency of 11.66 milliseconds against 500 milliseconds.   For entities with identifiers, verification performed better. On 800 held out GLEIF register questions, the gate verified 394 answers, all correct, with coverage of 0.8712. Precision across three other evaluation groups ranged from 0.9735 to 0.9974.   Third, we developed a gate with a checker formally proved in Rocq to decide a finite specification. It guarantees session safety for every generator without assumptions about verifier soundness. A total of 108 theorems cover the gate, lazy compilation of large ontologies, tested on the 19724 class Human Disease Ontology, and invariance under permutation, renaming and splitting. |
| 2026-12-28 | [PDL Strikes Back: Expressiveness and Definability on Words-on-Trees Languages](http://arxiv.org/abs/2612.44710v1) | Massimo Benerecetti, Dario Della Monica et al. | Logical definability problems ask whether a language specified in an expressive formalism can be defined in a weaker logic. For regular languages of infinite trees, these problems remain largely open. We investigate them for words-on-trees (WoT) languages, a subclass of the omega-regular tree languages in which a tree is accepted precisely when all its branches, viewed as infinite words, belong to an omega-regular word language. Our approach builds on two early extensions of propositional dynamic logic over infinite unordered binary trees: Loop PDL (LPDL) and Delta PDL (DPDL). We first determine where these logics lie within the expressive hierarchies of the modal mu-calculus, MSO, and tree automata. We show that DPDL is effectively equivalent in expressive power to monadic chain logic (MCL) and characterise it by a corresponding syntactic fragment of the mu-calculus. For LPDL, we give an effective translation into an equivalent fragment of the alternation-free modal mu-calculus, and introduce a matching automata model, called hesitant weak tree automata. We then use these characterisations to solve the corresponding definability problems over WoT languages. We show that LPDL is as expressive as weak monadic second-order logic (WMSO) over WoT languages. More precisely, a WoT language is LPDL-definable exactly when its underlying word language is a recurrence language in the Manna-Pnueli hierarchy. This characterisation makes the following problem decidable: given an MSO sentence defining a WoT language, check whether that language is definable in LPDL. We also show that a WoT language is definable in weak monadic chain logic (WMCL), resp. first-order logic (FO), if and only if its underlying word language is a safety language, resp. a star-free safety language. We then get that both the WMCL- and FO-definability problems are decidable for WoT languages specified by MSO sentences. |
| 2026-12-28 | [Putting a New Spin on Microwave Reheating Through Evolutionary Plate Design](http://arxiv.org/abs/2612.44696v1) | Teddy Lazebnik | Uneven microwave reheating leaves some regions of a meal overheated while others remain insufficiently heated, compromising food quality, user experience, and potentially food safety. Although turntables redistribute electromagnetic exposure, they preserve the radial position of each food element, limiting their ability to eliminate temperature gradients. In this study, we investigate whether reshaping the dinner plate can overcome this limitation. Combining electromagnetic and thermal modelling with evolutionary optimization, we designed a radially symmetric plate with less than 2~mm of surface relief. Across 186 simulated exposure patterns rooted in commercial microwave ovens, the optimized plate reduced heating nonuniformity by 11.25\% on average, while decreasing mean temperature rise by only 1.13\%. Physical experiments using 3D-printed plates in domestic microwave ovens reproduced the numerically predicted improvements with 92\% agreement. These findings demonstrate the potential of passive dinnerware design to improve microwave reheating uniformity without modifying the appliance or increasing its operational complexity. |
| 2026-12-28 | [Polyphony: Recursive Self-Improvement for Agent Red-Teaming](http://arxiv.org/abs/2612.44660v1) | Tengyun Ma, Yihao Zhang et al. | An automated red team can build a library of successful tests without ever producing one program that reproduces them together. We present Polyphony, a recursive self-improvement framework for agent red-teaming in real interactive environments, where safety failures alter system state and cause tangible harm. Driven by execution-grounded environment feedback, Polyphony jointly evolves the red-team agent system itself, covering both its runtime harness and its attack strategies. It decouples exploration from integration: per-case trainers develop local edits under coverage-first scheduling, while an asynchronous integrator merges these updates through optimistic checks and closed-loop repair. Trained across 512 red-teaming tasks spanning diverse environments and objectives, the frozen red-team agent raises the attack success rate on 192 held-out test tasks from 74.9% to 91.6% while sending 34.1% fewer messages, and transfers zero-shot to an unseen agent framework, lifting success from 71.9% to 79.6%. During learning, self-evolution also resolves scaling bottlenecks arising from strategy accumulation and harness faults by refactoring how strategies are invoked, shifting from eager instruction loading to lightweight routing with on-demand loading across hundreds of stateful environments. |
| 2026-12-28 | [RoboNCAP: Would Your Robot Brake for a Hand? Contact, Recovery and Indirect Risk in Robot Manipulation](http://arxiv.org/abs/2612.44596v1) | Hai Yang, Anqing Jiang et al. | A robot can finish a task by pushing past a hand. It can also turn on a stove without touching the hand resting on the burner. We introduce RoboNCAP, a simulation protocol that adapts three ideas from automotive safety assessment to manipulation: standardized encounters, paired controls and a rating limited by the weakest area. We ask whether a robot brakes for a hand, resumes work after the hand leaves, and avoids hazards mediated by objects or appliances. In RoboNCAP Mini, all 594 eligible path encounters across eight unshielded vision-language-action policies involved contact; we attributed 590 to the robot. With a distance brake, the two policies tested had no attributable contacts in 270 encounters. In separate recovery tests they completed 96% and 90% of eligible trials. Yet moving the hand 6 cm farther from the stove knob let the robot activate the burner in 23 of 30 trials with the fingertips still exposed. Mini establishes the rating protocol and the cross-policy comparison. We then add Core 350, a frozen development set spanning 28 LIBERO tasks, to test how completion alone can hide direct and indirect risk; it neither replaces Mini's ratings nor ranks policies. Of 196 challenges completed by unshielded $π_{0.5}$, 41 registered direct load and 56 more registered a mechanism event without direct load. Across 36 paired stove tests, the timing of the knob's first threshold crossing differed by at most 50 ms between early withdrawal and prolonged exposure. |
| 2026-12-28 | [Limited Relative Precision in Time Series Foundation Models: A Diagnosis on Nearly Deterministic Series](http://arxiv.org/abs/2612.44540v1) | Yusuf Talha Başak, Yusuf Faruk Güldemir et al. | The easiest series to forecast should be those that are almost completely determined by their past. We show that the neural forecasters we tested fail on exactly these series: on simulated autoregressive series of this kind, the avoidable error is larger than the noise itself in 50-95% of the forecasts of 18 public foundation models and in 24% of the forecasts of transformers that we trained on autoregressive processes, while Burg's classical method almost never fails. What these networks lack is precision: their error depends on the power of the input and falls far too slowly when the noise falls. To probe this limit without any training, we fit a short linear filter to the context, let the unchanged network forecast the residual, and invert the filter. This reduces the failures to 1-27% for the public models and to 0.1% for our transformers. The precision of a network, measured once on simulated series, also tells in advance for which recorded signals the filter improves the first step (48 of 49 predicted cases on pulse, breathing, tides, ground motion and simulated chaos). If the filter is used only where this precision is insufficient, an increase of the error by 5% can be ruled out in 89 of the 90 cases on new data in which the filter was used. This safety has a cost: Toto 2.0 then fails on 14% of the nearly deterministic series instead of 1%. The improvement is limited to the first few steps of the forecast, and for autoregressive processes themselves Burg's method remains the better choice. |
| 2026-12-28 | [Validator Acceptance Alone Does Not Establish Behavioral Fidelity: Auditing Synthetic Benchmarks for LLM Agents](http://arxiv.org/abs/2612.44534v1) | Hamed Razavi | Synthetic benchmarks for tool-using LLM agents are usually filtered by a validator, and the share of accepted items is read as a sign of quality. We test whether accepted items reproduce the agent behavior (rate of unsafe actions) of a reference benchmark better than rejected ones. In a preregistered study, we assembled scenario pairs from 6,641 of 7,776 attempts by two generators with three prompting methods. We ran agents on all pairs and compared accepted and rejected ones with a new reference of 480 pairs (A5). For three validators, the matched differences in distance to the reference were +0.8 [-1.2, 2.7], -2.0 [-4.3, 0.4] and +0.3 [-1.3, 1.9] percentage points (pp) of RMSD: equivalent distances within the registered margin of 5 pp, not necessarily equivalent behavior. Two further agent models yielded the same verdicts. This holds for the registered weights and the matched pairs, which include only 46-68% of the rejected pairs. For the rest, larger differences are possible, and one validator loses equivalence under another weighting (exploratory). Without matching (post hoc), accepted items were about 3 pp closer under two validators; they also came more often from generator-prompt combinations closer to the reference. Explicit rules in the prompt raised acceptance by 12.6 to 26.6 pp over few-shot prompts, but changed the distance by only 1.1 pp. The results also depended on the reference (exploratory). An earlier reference with the same policies and tools lies 25.6 pp from A5; it reverses the sign of the estimated difference for one validator (two with the new agents) and changes the estimated effect of a safety prompt by 7.0 pp on average. Both references are simulated, and all semantic checks are LLM-based, without human validation. Acceptance alone is not evidence of behavioral fidelity, which should be reported relative to a specified reference. We provide an audit tool. |
| 2026-12-28 | [Autonomous Guiding of Crane-Suspended Loads Using a General-Purpose Mobile Robot during Transport and Placement](http://arxiv.org/abs/2612.44533v1) | Seongju Jang, Jinsik Park et al. | Although crane automation has been widely studied, load guiding, which is essential for collision-free transportation and accurate placement of suspended loads, still largely relies on manual labor. This increases safety risks and ties up workers in crane operations, limiting productivity gains from automation. To address these challenges, we propose a planning and control framework for autonomous load guiding using a general-purpose mobile robot. It covers the entire load guiding process, including path planning, guiding during transportation, and final placement. We tested the framework in Isaac Sim and a physical robot setup using a quadruped robot and a robotic arm emulating a crane, conducting 24 trials in each. Testing with the physical robot setup demonstrated accurate load guiding, achieving yaw errors of 2.08° during movement and 1.10° at final placement. We contribute to crane automation by demonstrating how a general-purpose mobile robot can automate load guiding, a task typically performed manually. |
| 2026-12-28 | [Stepwise Lagrangian Policy Optimization with Safety Constraints](http://arxiv.org/abs/2612.44479v1) | George Papadopoulos, Vaios Konstantopoulos et al. | To address the major challenges regarding agents' safe behavior, safe Reinforcement Learning (RL) algorithms take a data-driven approach, following the known exploration-exploitation paradigm. This allows agents to learn and adapt effectively without prior knowledge of dynamics. This work aims to leverage the ability of model-free RL methods via primal-dual methods to find safe and optimal policies. In doing so, it formalizes a stepwise Lagrangian method with a $λ$ multiplier function optimized at every time step across trajectories. This offers a way to adhere to trajectory-level constraints while optimizing per step: In doing so, the trajectory-level constraints are translated to stepwise local constraints, reallocating risk at any step, in continuous and large state-action spaces, without being conservative. Based on the proposed formulation, we present a stepwise policy optimization method instantiated with local policy search and Trust-Region algorithms. For Trust-Region methods, we show the lower bound on policy improvement, and we provide a worst-case constraint violation bound. The proposed algorithms are evaluated in challenging CMDPs, showing their effectiveness in comparison to state-of-the-art algorithms. |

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



