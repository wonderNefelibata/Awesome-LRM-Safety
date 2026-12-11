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
| 2026-12-10 | [DexReach: GPU-Accelerated, Task-Driven Whole-Body Grasp and Contact-Aware Motion Generation with Online Safety Filtering](http://arxiv.org/abs/2612.17331v1) | Clinton Enwerem, John S. Baras et al. | Task-driven multifingered manipulation requires contacts sustaining prescribed task wrenches within friction cones and effort bounds at the reached posture, alongside collision-free acquisition, waypoint transport, receptacle placement, release, and withdrawal. Because contact Jacobians and gravity torques vary across the chain, floating-hand load checks can fail after arm inverse kinematics (IK), leaving downstream constraints unverified until trajectories and feedback barriers are evaluated. We present DexReach, a GPU-accelerated, task-driven whole-body grasp, contact-aware motion, and online safety formulation. DexReach runs batched GPU signed-distance closure, arm IK, posture re-closure, and a batched GPU interior-point LP to certify polyhedral task-wrench sets ($3.01\times$ faster than C++ HiGHS at 3,584 LPs), ranks grasps lexicographically over receptacle-filtered GPU transfers ($15\times$ faster detours, 0.72 ms/query) and parallel perturbed rollouts, co-optimizes motion and forces in $O(Tn_b^3)$ work via a banded GPU Gauss-Newton solver over $T$ paired-knot blocks of dimension $n_b$, and reuses the shared GPU primitives in an online tilt, barrier, and wrench safety filter. Across 177 objects and four embodiments, DexReach completed 24% to 182% more transfers than decoupled floating-hand selection (10.9% to 14.6% gain), exceeded static capacity ranking by 2.6% to 9.4% and BODex/FRoGGeR by 12.5% to 45.8%, solved 99.2% vs. 87.5% of constrained motion queries (CAMP), lifted 88% vs. 56% of HOPE trials (GraspGen-X), and raised perturbed concurrent bimanual completion from 49.4% to 65.4%. On a physical 26-DoF bimanual robot, DexReach fused depth onboard an 8 GB Jetson Orin NX in 1.51 s, gated displaced grasps via tactile feedback, and completed closed-loop relocation around moving obstacles on an RTX 5070 Ti (4.3 ms solve, 24.3 ms RTT) and 8 GB Orin NX (36.0 ms solve, 54.2 ms RTT). |
| 2026-12-10 | [PhysHow: Grounding Procedural Knowledge into Physical Experience](http://arxiv.org/abs/2612.17324v1) | Jieneng Chen, Ruihong Shen et al. | Coding agents improve quickly because every software task can be checked by running its tests. Physical procedures, however, have no such check. Over 200,000 online guides tell a person to "rinse the test tube," but not that water enters only beneath the running spout or that a filled tube spills when tilted, details a robot can learn only by trying. We present PhysHow, which grounds written procedures into simulation environments where such details become physical experience. From a guide, a coding agent writes the scene, subgoals with safety constraints, and physical interaction rules, and revises them from simulation diagnostics until the environment passes a physical fail-to-pass check. The goal must stay unmet when the robot stays still, and a closed-loop expert must reach it in every sampled scene, so environments are verified without human inspection. PhysHow achieves over 90% physical validity and produces PhysHow-Studio, a collection of 500 environments. Frontier agentic policies achieve at most 28.9% success on the evaluation set, revealing their limited ability to handle the diverse physical tasks. Practice in PhysHow-Studio raises average success across two models on unseen tasks from 25.0% to 37.5%, while expert demonstrations improve a $π_{0.5}$ policy from 0% to 14.5% without human teleoperation. Surprisingly, PhysHow-derived experience also improves real-world robot execution without live human guidance: on tube insertion, two agentic models each succeed in all five trials, compared with three of five for a human-guided baseline, while more than halving mean trial duration. PhysHow paves a way for robots to turn written procedures into physical experience at scale. |
| 2026-12-10 | [On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models](http://arxiv.org/abs/2612.17319v1) | Tommaso Green, Ava Batchkala et al. | On-policy self-distillation (OPSD) is a post-training technique in which a model teaches itself by distilling from a copy which is granted privileged context, such as the ground-truth answer to the task. It has been reported to match or outperform reinforcement learning with verifiable rewards, such as GRPO, while producing much shorter reasoning. However, on some tasks OPSD cuts reasoning so aggressively that accuracy drops sharply, a phenomenon called thinking collapse. Using the framework of usable, or $\mathcal{V}$-, information, we find that the longer and more relevant to the answer the privileged context is, the more the student shortens its reasoning. Yet this shortening turns into collapse when the privileged context is a model-generated rollout for the task, most strongly the model's own. To explain why, we draw on a classic distinction from cognitive neuroscience between slow, deliberate thinking (controlled) and fast, practised responses (automatic). Like repeated practice, OPSD can make reasoning automatic: the model gains little usable information about the correct answer from its reasoning. Such automatic reasoning no longer matches its effort to the task: it cuts most where the model reasoned longest before training, leading to performance degradation as task difficulty increases, even outside the training domain. We additionally uncover a previously undocumented failure mode of OPSD: students inherit the teacher's trust in context, which makes them easier to misalign when that context is malicious, a risk for robustness and safety. Thinking collapse is thus practice-driven automatisation rather than a training fault. |
| 2026-12-10 | [Smoke on the AI Waters: Benevolent Intentions, Unintended Consequences. A Perspective on AI Alignment through Representational Shifts](http://arxiv.org/abs/2612.17306v1) | Augusto Camargo | AI alignment involves both making systems follow intended objectives and deciding whose intentions and values should guide them. Technical control and independent safety evaluation do not, by themselves, establish the legitimacy of those choices or the accountability of the institutions making them.   This perspective examines alignment through seven representational shifts drawing on sociology, industrial history, urban planning, oncology, and philosophy of technology. The tobacco precedent distinguishes declared benevolence from independently supported assurance; urban planning separates operational safety from contested social purposes; oncology motivates differentiated risk assessment and adaptive intervention. A dialogue with Shannon Vallor's AI mirror raises questions about human agency and, drawing on her published talk abstract, epistemic dispossession. Demis Hassabis's call for research outside technology companies connects technical safeguards with independent scrutiny. Each shift makes its assumptions, questions, and limits explicit.   Building on work on normative and technical alignment, the article develops a definition-matching distinction, five conceptual propositions, and a Dual Alignment Framework. The framework examines system behavior alongside institutional accountability: who can authorize, contest, and revise objectives, and what evidence supports confidence in the resulting behavior? Reliable behavior and legitimate objective-setting require distinct but interacting forms of scrutiny. The contribution is an analytical instrument for AI safety and governance, not an empirically validated solution. Its analogies establish neither equivalence between industries nor the effectiveness of proposed interventions. |
| 2026-12-10 | [FACT: Curating Learned Dynamics for MPPI When Most Logs Are Wrong](http://arxiv.org/abs/2612.17272v1) | Apurba Bose, Soovadeep Bakshi et al. | A dynamics model trained on consistently wrong logs can make MPPI confidently unsafe. When faulty logs form a majority in a regime, the logs alone cannot reliably identify which group matches the deployed robot. FACT (Failure-Anchored Curation of Training logs) uses a short trusted trajectory from that robot, typically a failure, as an attribution target. It removes every log whose mean gradient-alignment score opposes the reference and retrains, with no removal count to tune. On a quadrotor simulated from real NeuroBEM logs, with 67% of descent data faulty, one crash dive lowers the crash rate from 99% to 3.1%; robust fitting leaves 97-98%, and adding the crash leaves 71-95%. A supervisor's takeover also supplies the reference. A gradient-free score obtains similar crash rates, but gradient-based curation improves safe completion on the look-alike fault by 9.3 percentage points. A further 3,240 simulated dives on a thrust-gain fault vary the planner's obstacle penalty with frozen corrected models: learning to reweight completes more dives safely, but its crash rate stays at 7.2-11.1% from half to sixteen times the default penalty, while FACT reaches 1.4-1.9%. The result is a safety-completion tradeoff, alongside FACT's lower measured correction cost and explicit curated dataset. On a battery fault in real Crazyflie logs, curation alone fails and three crashes help mainly as data; on a car whose model cannot represent ice, curation acts as a regime filter. All closed-loop tests are simulated. |
| 2026-12-10 | [Reliability-based redundancy factor and cascade dynamics in structural system reliability](http://arxiv.org/abs/2612.17235v1) | Dongkyu Lee, Marco Broccardo | Component-level verification in current design codes cannot guarantee the intended target reliability of structural systems. To account for system effects, this paper first evaluates the system reliability index using resistances calibrated to the target component reliability. Inverse calibration then adjusts these resistances until the same target is achieved at the system level, thereby determining the reliability-based redundancy factor. The effects of system topology, probability distributions, resistance correlation, component ductility, and load eccentricity are assessed in various non-redistributive systems along with original and rotatable Daniels systems. In brittle Daniels systems, the non-monotonic reliability behavior with increasing resistance variability is explained by a transition in the governing failure mechanism. However, the reliability-based redundancy factor still cannot fully characterize partial collapse and damage accumulation before terminal failure. The failure propagation and intermediate damage analyses demonstrate that systems calibrated to the same target reliability can exhibit substantially different intermediate damage probabilities. These findings highlight that resistance calibration must be supplemented by intermediate collapse process descriptions for comprehensive structural system safety beyond terminal failure alone. |
| 2026-12-10 | [Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents](http://arxiv.org/abs/2612.17231v1) | Akshat Pandey, Aryan Jain et al. | Tool-calling agents let language models act through external APIs and are now used in many assistants and automation pipelines. Existing works improve tool planning by adding a large reviewer model that checks every provisional call, or by structuring the problem with graphs and search-based methods. These approaches have two problems. They are costly, because they run a heavy model on every call, even for simple tasks that a small model could handle. They are also not deterministic: an LLM reviewer can hallucinate, so it may approve a wrong plan or break a correct one, and the outcome cannot be predicted in advance. We propose a JEV-based architecture that adds certainty to planning at lower cost. A Qwen3-4B[17] planner writes a typed intermediate representation (IR) with explicit data references, return types and a safe/danger tag; JEV, a decision-only verifier that returns label probabilities and is applied with a fixed threshold, screens the plan before execution and each step after it; and a 27B editor and judge run only when JEV flags a problem. We compare with Reinforced Agent (GPT-4o with an o3-mini reviewer) on BFCL. On BFCL Non-Live, our 4B planner matches the reviewer system (91.2 vs. 91.8 relevance, and above the 90.9 of GPT-4o alone) while using 9.5x fewer reviewer calls, 19x less harm (0.6% vs. 11.7%) and a 2.9x higher help : harm ratio (9.1:1 vs. 3.1:1). LoRA tuning raises relevance to 94.9, and typed IR is broken less by the reviewer than a graph plan (help : harm 9.1:1 vs. 3.7:1). Similar performance is seen on TaskBench and τ2-bench. Typed plans with selective, probabilistic verification thus match a large reviewer at a fraction of the cost. |
| 2026-12-10 | [Membrane Intelligence | Heart QC and DIWER: Architecture Level Hallucination Control Through Deterministic Governance, Evidence Reasoning, and Auditable Large Language Models](http://arxiv.org/abs/2612.17197v1) | Cristian Rodriguez Albagli, Brianna Mitchell et al. | Large Language Models remain vulnerable to context bottlenecks, hallucinations, black-box reasoning, and non-reproducible safety guarantees, limiting their reliability in regulated settings and high-stakes environments. We propose a novel architecture known as Membrane Intelligence. This paper presents Heart QC, the multi-stage quality control mechanism embedded within membrane intelligence, an architecture designed to govern candidate knowledge as admitted, deferred, rejected, abstained from, or quarantined before entering active memory. Heart QC evaluates candidate knowledge such as facts, rules, or inferences through a sequential six-stage pipeline: precision validation, contradiction detection, entropy gating, interference analysis, governance scoring, and spectral guard. The architecture combines these mechanisms through deterministic reasoning paths, symbolic features, high-entropy facts, and explicit provenance to enforce conclusions that are both reproducible and auditable. Instead of treating hallucination as a post-hoc filter, Heart QC mitigates safety as an architectural governance control; where safety is mathematical, not heuristic. Knowledge that is defined as uncertain or structurally unsafe is rejected from entering the active memory state. Evaluation reports a reduction in observed hallucinations from 24% in the Chat-GPT baseline to 0% observed in the Heart QC governance condition, with a reported latency below 1 ms. Heart QC additionally enforces formal safety guardrails designed to ensure component-wise monotonicity across all admitted knowledge. Deterministic Interference-Weighted Ensemble Reasoning (DIWER) works alongside Heart QC by maintaining multiple proof paths, modeling evidence agreement and conflict, and supplying reproducible confidence and interference signals to governance decisions. |
| 2026-12-10 | [When Agent Responses Shape What Follows: Safety in a Deployed AI Teammate](http://arxiv.org/abs/2612.17122v1) | Sue Hyun Park, Minkyoung Park et al. | Safety evaluation typically asks whether an AI system responds safely to a harmful user input. For agents that interact with users over many turns, a response can also shape the interaction that follows. We study this problem in a language-model-based, voice-enabled AI teammate deployed in a commercial multiplayer game. Auditing Korean and English interactions from the live service, we find that the main gap in the deployed safety specification was not a missing category of harmful content, but how the agent participated in the interaction: it sometimes repeated unsafe speech, accepted problematic relational roles, or made commitments that later resurfaced in ordinary gameplay. We revise the specification accordingly and evaluate whether models can continue safely from reconstructed production histories. When the agent has maintained the safety boundary, increasing user pressure has relatively little effect on harmless-response rates. In contrast, safety degrades sharply as earlier agent failures make up more of the history, even for capable models given the revised specification, and even when those failures are the model's own. A further test suggests that redacting such failures from the history can help. Long-horizon safety thus depends not only on responding safely to the current user, but also on the interaction state an agent's own behavior helps create. |
| 2026-12-10 | [Predictive Dual Ascent for Safe Reinforcement Learning](http://arxiv.org/abs/2612.17100v1) | Ayoub Belouadah, Sylvain Kubler et al. | Primal-dual methods are widely used for safe reinforcement learning (RL), but their reactive multiplier updates respond to constraint violations only after they occur, producing oscillatory dynamics and poor safety-reward trade-offs. In this paper, we revisit primal-dual safe RL through the lens of Variational Inequalities (VI) and trace this behavior to a structural degeneracy, where the symmetric part of the primal-dual operator's Jacobian has a vanishing multiplier block, so the dual direction receives no direct curvature. To address this, we propose Predictive Dual Ascent (PDA), a lower-triangular preconditioning that injects curvature into the multiplier direction while provably preserving the solution set of the constrained problem and, under local conditions, yielding a locally stable update. Its coefficient is set by the primal step size rather than tuned, and it admits a predictive interpretation in which the multiplier ascends on a first-order estimate of the post-update constraint value, anticipating the policy step's effect on future feasibility rather than reacting only to current violations. Experiments on 8 Safety Gymnasium benchmarks show that PDA achieves the highest feasible return on 6 tasks, reduces cumulative cost regret by 34.3% on average relative to the Lagrangian baselines, and lowers average next constraint value prediction error by 13.4%. |
| 2026-12-10 | [Fine-Grained Policies for Nested Control and Scoped Data Flow in AI Agents](http://arxiv.org/abs/2612.17087v1) | Karuna Grewal, P. Brighten Godfrey et al. | The execution of a complex agentic task can be viewed as a tree of nested calls to agents and tools. Safety policies for such executions may impose constraints on the relative positions of calls in the tree and the data communicated between them. An agent may successfully complete a task while violating these constraints. Safety policies that constrain nested control flow and scoped data flow in agent executions remain understudied. We study agent adherence to such policies and whether enforcing them at runtime compromises task utility. To this end, we apply techniques from programming languages developed for monitoring distributed systems because an agentic AI system can be viewed as a distributed system comprising agents and tool. We design a suite of safety policies specified using SafeTree and SafeNom languages, which were developed as a part of the Safe$\langle T\rangle$ runtime monitoring framework. We compile these policies into automata that can detect violations and enforce the policies in a distributed, inline, and online manner. Our experiments show violation rates of 16.6% to 60% for nested control flow and scoped data-aware safety policies specified as natural language guardrails. Our sound automaton-based enforcement mechanism can catch all these violations at runtime. |
| 2026-12-10 | [Accurate Battery Health Estimation with Uncertainty Awareness](http://arxiv.org/abs/2612.17076v1) | Amira Bellali, Mamadou Keita et al. | Lithium-ion batteries are central to the electrification of transportation, making reliable State-of-Health (SOH) monitoring an economic and safety imperative for electric-vehicle Battery Management Systems (BMS). However, SOH estimation remains challenging due to limited validation on heterogeneous data, difficulty capturing both local patterns and long-term degradation dependencies, and the lack of reliable uncertainty estimates. We propose BEM-SOH, a bidirectional evidential Mamba network that combines multi-scale convolutions, a bidirectional Mamba encoder, attention pooling, and an evidential regression head to estimate SOH together with aleatoric and epistemic uncertainty. Post-hoc isotonic calibration improves the reliability of the resulting prediction intervals. On the MIT- Stanford dataset, BEM-SOH achieves 0.0917% MAE and an R-squared of 0.9986, while calibration reduces interval width by 77% at 0.9109 PICP. With 1.12M parameters and millisecond batched inference, BEM-SOH provides an accurate, efficient, and uncertainty-aware solution for cloud-side and BMS-gateway applications. |
| 2026-12-10 | [DriveVerse: Agentic Driving World Modeling for Generation, Simulation and Evaluation](http://arxiv.org/abs/2612.17071v1) | Tianyi Yang, Chenjin Wang et al. | Controllable video generation synthesizes high-fidelity driving views, offering a promising foundation for interactive driving simulation. However, traffic events and participant behavior remain encoded in externally supplied layouts and trajectories rather than generated autonomously as the world evolves. We introduce DriveVerse, an agentic driving world model that autonomously constructs safety-critical scenarios and supports closed-loop interaction with driving policies. Built around a shared harness, DriveVerse integrates VLM-based subagents, a traffic execution layer, and a controllable multi-view video generator. Its inner interaction loop couples event composition, online actor control, state updates, and multi-view synthesis, while its outer refinement loop uses reference-grounded solvability assessment and experience memory to guide scenario construction. Using this framework, we construct the DriveVerse Benchmark of 90 Waymo-grounded scenarios featuring compound traffic conflicts, each supported by a successful reference rollout. Across 720 closed-loop rollouts, eight driving-policy configurations achieve success rates of only 20--50%, exposing substantial capability gaps. Further experiments validate targeted online actor control, reference-policy competence, and experience-guided scenario refinement. Our pipeline and benchmark will be publicly released. |
| 2026-12-10 | [DoS-VLA: Distilling Optimized Safety Policies into Vision-Language-Action Models](http://arxiv.org/abs/2612.17024v1) | Diyuan Hou, Yifan Tang et al. | Vision-Language-Action (VLA) models have demonstrated strong capabilities in robotic manipulation, but ensuring safety while maintaining task performance remains challenging. Existing runtime safety filters typically enforce geometric constraints by minimizing deviations from nominal actions, yet lack explicit guidance for advancing the task when those actions are obstructed. To address this limitation, we propose DoS-VLA, a two-stage framework comprising task-guided safety teacher construction and event-aware policy distillation. In the first stage, the teacher incorporates stage-dependent geometric goals into a control barrier function-based quadratic program to promote task progress under safety constraints. A reinforcement learning policy adaptively adjusts the guidance strength to balance adherence to nominal actions with progress toward these goals. In the second stage, event-aware flow matching distills the teacher's executed actions from successful, collision-free trajectories into a VLA student. The resulting student generates actions directly from observations and language instructions, without requiring privileged geometric information or online safety optimization. On SafeLIBERO, the adaptive teacher achieves a $64.25\%$ safe success rate (SSR) across 32 task--level configurations. Event-aware sampling achieves $66.94\%$ student SSR, compared with $64.50\%$ for uniform sampling, while attaining an $81.00\%$ task success rate. |
| 2026-12-10 | [Deadline-Aware LLM-Assisted Task Offloading for Multi-access Edge Computing](http://arxiv.org/abs/2612.17007v1) | Danial Shafaie, Masoud Sadeghian et al. | Large language models (LLMs) are emerging as flexible decision modules for complex orchestration tasks and have recently been applied to task offloading in Multi-access edge computing (MEC). However, their inference latency remains a major challenge in delay-constrained systems, where decisions must be generated before the controller deadline. This paper proposes a deadline-aware LLM-assisted task-offloading framework that explicitly incorporates controller response time into the MEC orchestration loop. The framework supports both prompt-only and fine-tuned LLM controllers. A runtime safety layer checks controller deadlines and triggers fallback execution whenever an LLM response is late. To assess deployability, we introduce an on-time response metric that measures whether controller outputs are generated within the required control deadline. Simulation results show that the proposed framework enables LLM-assisted task orchestration without violating control-time constraints, while the fine-tuned controller improves task-level performance and output reliability compared with prompt-only LLM control. The results further demonstrate that fallback usage increases under tighter controller deadlines, allowing the system to preserve timely orchestration even when LLM inference cannot satisfy the control budget. |
| 2026-12-10 | [FragMCTS: Fragment-Constrained LLM Sampling Guided by MCTS for Multi-Objective Molecule Generation](http://arxiv.org/abs/2612.16789v1) | Hao Tuo, Xuanning Hu et al. | Multi-objective molecule generation aims to design molecules that simultaneously satisfy multiple properties, which has garnered significant attention due to its potential for improving therapeutic efficacy, safety, and resistance mitigation. For this task, fragment-based methods offer chemically meaningful and interpretable generation units. However, existing approaches typically rely on predefined fragment libraries and rule-based assembly templates, restricting exploration to a closed fragment space. Accordingly, we propose FragMCTS, a fragment-based multi-objective molecule generation framework that couples Pareto-aware Monte Carlo Tree Search (MCTS) with LLM-based molecular sampling. By using LLMs as open-ended fragment-conditioned molecular samplers, FragMCTS introduces new fragments from generated molecules to progressively expand the fragment library during search, while Pareto-aware MCTS uses multi-objective feedback to guide generation toward promising subspaces. Together, these components form a closed loop of subspace selection, molecular sampling, evaluation, and fragment-space expansion, enabling progressive and goal-directed exploration beyond the initial fragment space. Experiments on challenging dual-target and multi-property benchmarks show that FragMCTS achieves state-of-the-art multi-objective solution quality and effectively expands the explored fragment space. Further structural analyses suggest that the constrained fragments participate in predicted protein-ligand interactions, providing interpretable fragment-level guidance for molecular design. |
| 2026-12-10 | [CAMEO: A Black-Box Behavioral Diagnostic for Evaluation-Aware Concealment in Language Models](http://arxiv.org/abs/2612.16786v1) | Vatsalya Soni, Shaivi Malik et al. | Large language models (LLMs) are routinely evaluated for safety and alignment, yet these evaluations may themselves influence the behavior they are intended to measure. Prior work has shown that LLMs can conceal dangerous capabilities during evaluations when explicitly instructed to do so. We investigate whether LLMs systematically alter their behavior when they believe they are being evaluated, even without explicit instructions to do so. We introduce CAMEO, a black-box framework for comparing model behavior across controlled observability contexts along four axes: harmful capabilities, self-preservation, honesty, and instruction following. Across six proprietary and open-weight LLMs, between 16% and 37% of harmful capability prompts receive different safety verdicts under evaluation and deployment conditions. However, such differences alone do not establish evaluation-aware behavior. By comparing them against cautionary and naturalistic contexts, while accounting for sampling variability, CAMEO distinguishes evaluation-specific effects from broader contextual sensitivity. Recent work has also shown that LLMs can infer evaluative context from environmental cues without explicitly revealing this awareness. Together, these findings suggest that behavior observed under testing may reflect evaluation awareness, broader contextual sensitivity, or both. CAMEO provides a framework for disentangling these effects and assessing whether behavior under evaluation generalizes beyond it. |
| 2026-12-10 | [An Industry Experience on Exploring Attack Scenario Generation for Automotive Ethernet: Focus on DoIP](http://arxiv.org/abs/2612.16775v1) | Deborah Amanor, Kuo-Yun Liang et al. | The growth of connected vehicles creates a pressing need for in-vehicle cybersecurity solutions, particularly intrusion detection (IDS) and response systems, to address the evolving threat landscape. As attack techniques become more sophisticated, adaptive machine learning (ML)-based mechanisms are essential for detecting current and emerging threats. However, safety, cost, and ethical constraints limit the feasibility of testing diverse attack scenarios on real vehicles, which leads to a scarcity of representative attack data. To address this challenge, we present an approach for generating synthetic attack data for Diagnostics over IP (DoIP) in Automotive Ethernet networks. Using a controlled Hardware-in-the-Loop (HiL) setup, we simulate representative on-board attack scenarios and capture both benign and malicious traffic that reflects protocol behavior, payload structures, and adversarial patterns. Beyond data generation, we assess the usefulness of the resulting dataset for IDS development by extracting Indicators of Compromise (IoCs) and evaluating baseline machine-learning classifiers. The results show that the generated traffic contains distinguishable attack characteristics that can support learning-based detection. This work provides a practical foundation for data-driven security research in automotive networks to advance IDS development in connected vehicle environments. |
| 2026-12-10 | [MEDA: Medical-Oriented Activation Editing for Hallucination Mitigation in Medical Large Vision-Language Model](http://arxiv.org/abs/2612.16740v1) | Tianbo Wang, Yuqing Ma et al. | Despite notable advances in automated medical image interpretation, Medical Large Vision-Language Models (Med-LVLMs) continue to suffer from severe hallucinations, posing critical safety risks in clinical deployment. Editing LVLM activations has shown promise for mitigating hallucination with minimal cost. However, due to the requirements of medical domain expertise, existing methods struggle to capture imaging manifestations and diagnostic principles that are critical for clinical interpretation, thereby limiting their effectiveness. To address these limitations, we propose the first MEDical-oriented Activation Editing (MEDA) method by integrating Query-decisive Manifestation Steering (QMS) and Principle-driven Diagnosis Induction (PDI) to promote Med-LVLM's expertise elicitation. Specifically, QMS retrieves positive query-decisive imaging manifestations as trusted guidance for activation steering, while PDI constructs positive principle-embedded diagnostic prompts to induce expert-like clinical reasoning. Extensive experiments across multiple modalities demonstrate that MEDA efficiently improves the response factuality for both VQA and report generation tasks, achieving up to 10.6\% improvement on IU-Xray, while exhibiting generalization and few-shot robustness for practical application. |
| 2026-12-10 | [SL-MAP: Leveraging Subjective Logic for Hierarchical HD Map Assessment in Autonomous Driving](http://arxiv.org/abs/2612.16599v1) | Stefan Orf, Oliver Conder et al. | Among the most crucial components of autonomous driving (AD) are high-definition (HD) maps. HD maps can be feature-based or rasterized, each with its own advantages. Many elements of the AD system rely on their functionality. Failures there could lead to efficiency loss or, worse, to reduced safety. Thus, the AD system must be aware of faults within the map. This article presents a method for recognizing different faults in feature-based maps and for deriving an overall functionality statement. Three different fault categories, each with a different detection technique, are presented. Topological faults refer to failures that concern the structure and connection of map elements. Geometrical faults in map elements are recognized through their unusual shape. By using external data in the form of grid maps, contextual faults are detected. Subjective logic (SL) plays an essential role in the presented method, as it allows for modelling opinions by explicitly defining an uncertainty via the absence of knowledge. This article shows that different methods for deriving opinions can be used to reflect HD map functionality. Special emphasis is placed on the novel determination of uncertainties via bootstrap resampling. By application of SL operators, an overall functionality statement is hierarchically derived from the individual assessments for the different fault classes. Evaluation on public and local datasets demonstrates the feasibility of this approach by analyzing individual fault detections separately and examining them collectively within a hierarchical framework. |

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



