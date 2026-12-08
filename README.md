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
| 2026-12-05 | [Stability-Guided Multi-Agent Deep Reinforcement Learning for Communication-Efficient and Safety-Constrained Consensus](http://arxiv.org/abs/2612.09235v1) | Muhammad Ibrahim, Atefeh Termehchi et al. | Two key challenges in multi-agent deep reinforcement learning (MADRL) are achieving consensus and ensuring safe behavior, such as collision avoidance, throughout system operation. Consensus requires repeated local information exchange among neighboring agents, which can impose substantial communication overhead and implementation cost. This paper introduces DHiDRL, a distributed hierarchical MADRL framework for safe and communication-efficient region consensus, in which each agent independently implements a two-level decision-making architecture using only local observations. The upper-level policy selects sparse, time-varying communication links subject to a windowed algebraic-connectivity constraint, while the lower-level policy controls agent motion subject to a collision-avoidance constraint. We further prove that satisfaction of each agent's local connectivity condition implies the corresponding global connectivity bound. Robotarium and quadrotor experiments show that DHiDRL cuts total communication per successful consensus task by 22-37% relative to full communication, while maintaining and restoring windowed connectivity and lowering the safety-violation rate for larger teams. |
| 2026-12-05 | [FieldMedic: On-box LLM Doctor for Linux Machines](http://arxiv.org/abs/2612.09227v1) | Angela Hu, Shengyuan Lu | Repairing machines in large fleets remains a challenge as hardware and software fail in various ways. Modern automated repair still relies largely on hand-written rules managed by central systems, requiring a new rule for each type of failure. Language-model agents attempt to address this challenge by diagnosing and repairing Linux machines directly, but often make confident mistakes and hallucinate. Moreover, they may take risky actions when given powerful tools, such as killing a process doing important work within the container. We designed FieldMedic, a machine programming system that runs on the machine it repairs. A fast model investigates with read-only tools and proposes commands to resolve the failure. A safety layer that shares no code with the agent examines each command and uses a deterministic risk assessor to rate it based on the machine's state. Low-risk commands run directly; medium-risk commands run only when a stronger model independently reviews the evidence and proposes the same command; high-risk commands are escalated to human engineers. On a benchmark of 37 incidents with 763 labeled decisions, the risk routing strategy made the fewest harmful decisions. With rules that rate a kill as low-risk only when there is evidence that the process is stuck, FieldMedic made no harmful decisions in 91\% of runs on unseen incidents and successfully resolved 82\% of them. Our comparisons of various strategies reveal that model confidence is a poor indicator of safety because it cannot distinguish harmful decisions from correct ones. Similarly, a second model reviewing the first model's proposals failed to catch any harmful ones. Safe repair must therefore rely on verifiable evidence from the machine itself. |
| 2026-12-05 | [Reform Timing under Political Stress: Feasibility, Stages and Speed](http://arxiv.org/abs/2612.09216v1) | Alexander Omelchenko | We study minimum-time reform scheduling when implementation and unfinished work generate stress and political mobilisation must remain below a cap during execution and recovery. Without stabilising feedback, we obtain a global regime map for all positive backlog-pressure parameters, workloads, initial stresses and safety margins. In this linear model, at most two instantaneous actions suffice whenever safe completion is possible, although stages beyond two strictly improve optimal completion time when the unrestricted measure optimum spends a positive interval at the cap. Some feasibility-boundary data admit impulses but no finite execution rate; at sufficiently large combined load, completion is feasible exactly when immediate execution is safe. In the full model, every time-optimal finite-action programme with positive completion time reaches its final active mobilisation maximum after completion. Boundary-following schedules and a scalar convex endpoint construction are globally certified against arbitrary measures. In the positive-boundary regime, a safe construction gives an inverse-square upper bound on finite-stage losses, with a coefficient proportional to the cube of the boundary duration. We also obtain an exact feasibility criterion for any prescribed rate cap. Two linear comparisons bound nonlinear completion time and certify safe programmes without assuming weak feedback. Under physical-parameter uncertainty, a conservative construction protects one common schedule, with exact robust optimality when the joint extremal datum is admissible. |
| 2026-12-05 | [SEER: State-Estimated Event-Triggered Replanning for Frozen Robot Foundation Models](http://arxiv.org/abs/2612.09158v1) | Jiaqian Zhu, Yang Zhang | Robot foundation models, such as vision-language planners and vision-language-action (VLA) policies, are increasingly deployed on robots without further training. Building upon these models, hierarchical systems decompose a long-horizon instruction into subgoals with the planner and execute each subgoal with the policy. However, these systems query the planner at a fixed interval, and this periodic replanning is both wasteful and unreliable. In our analysis, 98.8% of the planner inferences repeat the current subgoal, and 74% of the subgoal switches happen before the subgoal is completed. By contrast, the physical state of the scene changes only when the robot makes progress, and a subgoal is completed exactly when its goal predicate over the object states holds. In light of these observations, we propose SEER, a training-free State-Estimated Event-triggered Replanning framework that lets the physical state decide when the frozen models are queried. SEER is composed of three components built on one Kalman-filter estimate of the object states: (1) an event trigger that queries the planner only when a goal predicate changes or the observed motion deviates from the prediction, (2) an episodic memory that records the predicate changes, and (3) a safety filter that checks every action chunk against constraints added at runtime. To ensure the reliability of SEER, we further confine subgoal transitions to events confirmed by the planner, and calibrate the safety margin with conformal prediction. These constraints bound the false discovery rate of predicate-triggered transitions and the violation rate of the safety filter. Experiments across three benchmarks, three planners and six policies demonstrate that SEER nearly doubles success on long-horizon and memory tasks, never enters a keep-out region added at runtime, and further cuts planner inferences by 5 to 11x on every benchmark. |
| 2026-12-05 | [Verifiability by Typing for Tree Ensembles](http://arxiv.org/abs/2612.09148v1) | Stefano Calzavara, Lorenzo Cazzaro et al. | Robustness verification of tree ensembles is computationally hard, limiting the scalability of exact verification techniques. Recent research addresses this issue by restricting training to produce models that admit efficient verification, but relies on syntactic conditions that may be unnecessarily restrictive. We propose a semantic approach to efficient robustness verification based on a type system for tree ensembles. Types track both the thresholds tested by individual trees and the path conditions under which they are reached, enabling the certification of ensembles that violate previous syntactic restrictions, while still admitting efficient robustness verification. We prove a type safety theorem showing that attacks against well-typed ensembles can be decomposed into attacks against individual trees, and conversely composed from them. This enables the reuse of efficient verification algorithms originally designed for large-spread ensembles. We further present a type inference procedure and integrate it into a training algorithm that automatically learns well-typed ensembles. Experiments with an implementation on top of LightGBM show that our approach improves over prior techniques in terms of accuracy and robustness. |
| 2026-12-05 | [SPECPLC: Hardware-Aware Safety Specification Generation and Validation for Programmable Logic Controllers](http://arxiv.org/abs/2612.09115v1) | Samin Y. Chowdhury, Luis Garcia et al. | Programmable Logic Controllers (PLCs) operate at the core of industrial control systems, where unsafe outputs can cause physical damage and costly downtime. Detecting unsafe PLC behavior requires safety properties that capture both program semantics and the operating constraints of the underlying hardware. Existing specification generation approaches primarily derive properties from program logic, execution traces, or user-provided requirements, without systematically accounting for hardware-specific operating constraints and their interactions with PLC program semantics. As a result, a PLC program that operates safely on one hardware platform may violate safety constraints on another. We present SPECPLC, a framework for hardware-aware safety specification generation and validation of PLC programs. SPECPLC derives program-level safety properties, integrates vendor-documented hardware profiles through program-hardware semantic mapping, and constructs deployment-specific safety properties. It further translates these properties into executable oracles to discover safety violations through fuzzing under varying inputs, hardware configurations, and execution timings. We evaluate SPECPLC on 190 Structured Text (ST) programs across 14 PLC hardware models. Compared with existing specification generation approaches, SPECPLC achieves high precision and coverage and improves recall by 91.7%, and correctly adapts 74% of hardware-dependent safety properties across deployments. Using the generated executable properties, SPECPLC detected 681 bug-PLC pairs across 14 emulated PLC configurations which is a 21.17% increase over ICSQuartz extended with the same hardware profiles. |
| 2026-12-05 | [PowerVLA: A Progress-Guided and Execution-Aware Vision-Language-Action Framework for Power Distribution Operations](http://arxiv.org/abs/2612.09076v1) | Guowei Wang, Congjia Su et al. | Live working and switching operations in power distribution networks require precise manipulation and reliable execution under strict grid safety codes and procedural constraints. Existing Vision-Language-Action (VLA) models lack explicit modeling of arm-hand coordination and task progress in complex electrical maintenance scenarios. Moreover, conventional imitation learning underutilizes historical trajectories of varying quality, while high-voltage safety risks limit further policy improvement through online reinforcement learning (RL). To address these limitations, this work proposes PowerVLA, an execution-aware dexterous VLA framework for autonomous power distribution operations. PowerVLA employs Dexterous VLA to achieve coordinated control of the robotic arm and dexterous hand, uses a progress execution expert together with an execution state machine to monitor critical operation steps, and further exploits progress signals for offline trajectory relabeling and value-based policy optimization. Experiments on real wheeled humanoid robot and bipedal humanoid robot show that PowerVLA achieves an average success rate of 90% across typical distribution tasks (e.g., knob switching, plug insertion), long-horizon tasks, and tool-based inspection tasks, outperforming the strongest external baseline by 31 percentage points and the variant without offline RL by 12 percentage points. The results demonstrate that using task progress as a unified signal can effectively connect execution monitoring with offline policy optimization, thereby improving the operational reliability of intelligent inspection and maintenance robots in power distribution scenarios without requiring risky online RL interactions. |
| 2026-12-05 | [High-Order Control Barrier Function Adaptation in SE(3)](http://arxiv.org/abs/2612.09062v1) | Nicholas Mohammad, Nicola Bezzo | Safe navigation of Unmanned Aerial Vehicles (UAVs) in cluttered environments remains a challenging problem in robotics. While Model Predictive Contouring Control (MPCC) offers high-performance trajectory tracking, it often lacks rigorous safety assurances in the presence of complex obstacle geometries. Conversely, Control Barrier Functions (CBFs) can provide these formal guarantees but are restricted to simple dynamic systems. To address these challenges, we propose a High-Order Control Barrier Function (HOCBF) enabled MPCC framework that enforces safety constraints derived from a receding-horizon, swept elliptical safety corridor. To ensure feasibility across diverse obstacle geometries, we employ a Soft Actor-Critic (SAC) policy to dynamically adapt the HOCBF gain parameters at runtime. The approach is validated with extensive simulation and experimental studies on UAV navigation in cluttered environments. |
| 2026-12-05 | [Commit Then Explore: Early Answer Decodability and Reduced Late-Chain Causal Influence in Reasoning Models](http://arxiv.org/abs/2612.09047v1) | Ben Jenkins, Mihaela Cardei | Extended chain-of-thought reasoning is often assumed to gradually refine a model's answer. We find a different pattern: reasoning models stabilize their internal representations early, then continue exploring with less influence on the final answer. In DeepSeek-R1-7B on math and science benchmarks, internal representations stabilize at a median 10% of the reasoning chain, and the eventual answer becomes decodable by 18%. Later reasoning activates increasingly diverse features, yet disrupting early features changes the final answer 2--3 times more often than disrupting later ones and shifts its log-probability 1.5--4.6 times more under matched activation mass. We call this pattern commit then explore. The commit signature generalizes across three model families and to coding and other reasoning tasks, strengthens during reinforcement learning, and is absent in tested non-reasoning baselines. Using these signals, an adaptive monitor reduces generated tokens by 26--34% while retaining at least 92% of original accuracy, though it does not outperform a simpler baseline in net computation. These findings challenge the view that longer reasoning necessarily means continued refinement of the answer. |
| 2026-12-05 | [Sentinel: Vetting Agent Skills at the NLIP Tool Boundary](http://arxiv.org/abs/2612.09027v1) | Uday Bhardwaj, Sagar Samtani | AI agents are increasingly used to automate software engineering and other high-impact tasks. However, these agents often rely on third-party agent skills (i.e., folders of instructions and scripts) that can harbor malicious code and instructions. Marketplaces use skill scanners to identify malicious skills when they are uploaded. However, vetting a skill becomes challenging due to changes after the scan and a lack of scanning for the copy that an agent loads. In this study, we designed Sentinel, a security extension for the Natural Language Interaction Protocol (NLIP), to automatically check the exact version of a skill with published rule-based and LLM-based scanners at the moment an agent loads it and return an allow, review, or block verdict. We systematically evaluated Sentinel with two rule-based scanners on 3,214 malicious skills (verified at run time) and 3,914 benign skills from MalSkillBench, and with two LLM-based scanners on a 1,300-skill sample. The rule-based scanners detected 56.8% of the malicious skills, but only 32.0% of the skills that attack through plain-language instructions (i.e., prompt injection). Replacing the weaker rule-based scanner with an LLM-based scanner on an open model increased the prompt-injection skills that Sentinel flagged from 34.3% to 56.0% and decreased the benign skills that it wrongly blocked from 6.8% to 2.8%, with a first check of about 18 s compared to 5 s. However, the scanners flagged 91% of prompt injections that ask the agent for a harmful action compared to 41% of those that target the agent's own role, goal, safety rules, or output. We also found that LLM-based scanners can report a successful scan when their model has failed, and one scanner changed its answer between scans on 20.7% of skills. Since ECMA-434 (the NLIP security standard) has no requirement for third-party components that an agent loads, we propose one. |
| 2026-12-05 | [Desi Agent: Code-Labelled Distillation Makes a 3B Model a Safer Multilingual Banking Agent than Its 14B Teacher](http://arxiv.org/abs/2612.09011v1) | Ritankar Mondal, Kanishk Sagar | Customers of Indian banks write in Hindi and Bengali, in native script or romanized, and often mix in English; they also often omit the identifier a banking action needs. We fine-tune Tiny Aya Global (3.35B) into a tool-calling support agent for English, Hindi, Bengali, Hinglish and Banglish with AgentTune, using a data recipe in which every gold tool call comes from code and is executed against a mock bank, while a 14B teacher only writes the customer's words and the final reply. On 486 held-out conversations, task success rises from 45.9% to 97.7% and wrong or unrequested account actions fall from 20.8% to 1.8%; the 3B student beats its 14B teacher (67.5%). We then attack our own headline: unseen wording from another model family (91.8%), a bank returning shifted values (97.7%), real BANKING77 customer messages, where we find and close a grounding failure (executed unsafe actions 6.3% -> 0.4% with a guard, 0.0% once grounding examples are in training), and multi-turn language switches, where an audited reward, two rounds of rejection-sampling fine-tuning and online GRPO raise right-action-in-the-right-language from 34.0% to 74.7-78.3% (two GRPO seeds) with no regression. All models, data and evaluation traces are public. |
| 2026-12-05 | [Constrained Trajectory Optimization for Inference-Time Logic Recovery in Small Language Models](http://arxiv.org/abs/2612.08888v1) | Akash Das, Ishan Roy | The deployment of autonomous agents in high-stakes, in-the-wild environments is frequently compromised by the mechanical limitations of standard autoregressive decoding. We characterize Distributional Myopia -- the tendency of models to optimize local token probabilities at the expense of global logical structure -- as a primary driver of agentic collapse into degenerate logical sinks. To address this, we introduce VISTA (Variational Inference-time Steering for Trajectory Alignment), a control-theoretic framework that serves as a deterministic executive function for language-model agents. VISTA re-conceptualizes inference as a closed-loop trajectory optimization problem, utilizing a linearized predictive buffer for look-ahead foresight and a stabilization engine to dampen trajectory jitter. A core component of our architecture is a boundary controller that enforces strict logical anchors and safety constraints through deterministic geometric projections. Empirical evaluations on complex reasoning and instruction-following benchmarks demonstrate that VISTA enables compact 1B- and 3B-class architectures to achieve task-dependent parity with significantly larger frontier models while maintaining high operational throughput. By refining the geometric precision of the inference-time trajectory, VISTA provides a verifiable mechanism for maintaining logical adherence and safety invariance, offering a scalable path for deploying resilient agents in resource-constrained and unpredictable environments. |
| 2026-12-05 | [Identity Leakage in EEG-BCI Command Streams and Causal On-Device Equalization](http://arxiv.org/abs/2612.08884v1) | Dinanath Padhya | Wearable electroencephalography (EEG) brain-computer interfaces (BCIs) that stream raw signals or learned features expose the wearer's biometric identity. When an actuator requires only discrete commands, on-device decoding can restrict transmission to a finite command or abstention symbol. This paper quantifies the identity leakage remaining in such command streams and introduces causal on-device rules to reduce it. Across three held-out motor-imagery datasets, command-only release preserves decoding accuracy while sharply reducing single-trial user identification (from 38.27% to 5.21% on 103 unseen subjects), and composes monotonically with any feature-level privacy defense. Across repeated trials, however, command streams accumulate identity: on a 62-subject dataset, 64 commands still identify 56.12% of wearers (8.1% chance), whereas true-cue streams remain at chance, isolating subject-specific decoder error as the source. Adding confidence-based abstention improves actuator safety, but a global threshold leaks identity through user-specific abstention rates, which we isolate via an exact Kullback-Leibler decomposition. We introduce two causal on-device rules requiring no labels, retraining, or side information: Abstention-Rate Equalization (ARE), which adapts one threshold per device, and Message-Distribution Equalization (MDE), which adapts one threshold per command to reach the closest feasible release distribution to a public target. In a pre-specified evaluation on the unseen 62-subject dataset, MDE lowers 64-command identification relative to ARE from 55.48% to 43.60% within the same session and from 30.65% to 23.78% across sessions separated by a median of 71 days, while further reducing false activations at the cost of higher abstention. |
| 2026-12-05 | [Deterministic State-Space Governance of LLMs via Multi-Objective Optimization Envelopes and Jacobian Steering](http://arxiv.org/abs/2612.08873v1) | Akash Das, Ishan Roy | As foundation models scale and integrate into complex workflows, securing them against sophisticated adversarial attacks and structural jailbreaks remains a critical challenge. Traditional categorical guardrails are fundamentally insufficient, frequently collapsing under adversarial strain or enforcing a severe alignment tax that degrades the model's native reasoning capabilities. To address this, we introduce the Multi-Objective Optimization Envelope (MOE), a continuous geometric governance framework that transitions AI safety from reactive post-hoc filtering to proactive state-space steering. Utilizing Data Envelopment Analysis (DEA), we construct a convex relaxation of a foundation model's optimal reasoning-safety frontier. Our empirical evaluations demonstrate that adversarial drift---such as stealth jailbreaks and information hazards---induces a measurable structural conflict, quantifiable as a Mahalanobis-scaled Efficiency Deficit (mean $β=3.36$). To neutralize these vulnerabilities in real-time, MOE applies Projected Subgradient Steering to the latent logit distribution, deterministically correcting the generative trajectory. This approach successfully secures foundation models against adversarial exploits while mitigating the severe latency and utility degradation associated with legacy safety patches. |
| 2026-12-05 | [Information Bottleneck Encoded Bidirectional Latent World Model for Predictive Control](http://arxiv.org/abs/2612.08855v1) | Xuemin Hu, Yinkui Liu et al. | Model-based reinforcement learning (MBRL) leverages learned environment models to improve sample efficiency and control reliability, among which world models (WMs) have shown strong potential for complex continuous control. However, most existing WM-based methods rely on unidirectional future prediction, which suffers from error accumulation in long-horizon rollouts, and often encode redundant task-irrelevant information, leading to a degraded ability to resist input noise. In this paper, we propose an Information Bottleneck encoded Bidirectional Latent World Model (IBBL-WM), a unified latent world model framework that jointly couples value-guided representation compression and bidirectional latent regularization for predictive control. In this framework, We first design a value-guided information bottleneck learning method named information bottleneck encoder (IBE) for WMs, which retains the decision-relevant information of the input state while minimizing irrelevant information, thus improving noise robustness. To reduce prediction errors and improve control accuracy, we then construct a bidirectional latent world model (BLWM) and jointly optimize forward and backward prediction networks. Extensive experiments on the DMControl and CARLA benchmarks demonstrate that the proposed method consistently outperforms state-of-the-art MBRL approaches in terms of episode reward, success rate, safety-related metrics, etc., indicating more accurate and effective control. |
| 2026-12-05 | [TC-GEM: A Temperature-Concentration Conditioned Generative Model for Electrolyte Formulation Design](http://arxiv.org/abs/2612.08840v1) | Boxuan Zhang, Shuwen Qi et al. | Electrolytes critically determine ionic transport, electrochemical performance, and battery safety, making their rational design a key challenge for next-generation batteries. Although recent AI approaches have enabled inverse electrolyte design, existing liquid-electrolyte generators typically fix temperature and salt concentration or generate them as part of the output, rather than accepting them as continuous query conditions. This limits their applicability when target properties must be satisfied at unseen combinations within a continuous operating domain. To address this limitation, we present TC-GEM, a Temperature-Concentration Conditioned Generative Electrolyte Model for inverse electrolyte formulation design. Given a queried temperature and salt concentration together with five target properties, TC-GEM generates solvent-salt formulations tailored to the specified condition. TC-GEM combines Flow Matching with a condition-modulated residual velocity network, mixed timestep sampling, and endpoint property alignment. Experiments demonstrate that TC-GEM consistently outperforms generative baselines, reducing inverse-design error relative to the strongest baseline for each metric by 4.1-10.6% under densely supported conditions and 19.3-26.6% under held-out temperature-concentration conditions. Molecular dynamics simulations further show lower five-property target-matching errors than generative baselines, cross-condition reuse, and library retrieval. These results demonstrate that TC-GEM provides an accurate and extensible framework for electrolyte design across diverse operating conditions. |
| 2026-12-05 | [Socio-Technical Alignment of Language Models and Society](http://arxiv.org/abs/2612.08754v1) | Arnav Arora | Language models now mediate how hundreds of millions of people search, write, and learn, yet they routinely misjudge what a given person, in a given context, would consider appropriate. Making a model behave as people expect is the problem of alignment, and its hardest part is that expectations are not shared: what counts as appropriate in one community, culture, or language may not in another. Alignment research has largely focused on training procedures while leaving their target loosely specified. This thesis takes the target itself as its object of study, developing methods to analyse social constructs in human communities, and to induce and measure them in LLMs.   The thesis proposes a framework organised around three interrelated constructs, values, framing, and stance, with culture as the dimension along which each varies. On the human side, it develops classifiers that capture stance and its justification in multilingual Wikipedia, assess whether a value is upheld or contested across Reddit communities, and detect framing in text and images. On the model side, it measures the same constructs across varying prompts, revealing persona-based sensitivities, and introduces a framework for instilling values and measuring the side effects. Finally, it discusses the role of platforms on which speech takes place and the dual use of NLP artefacts.   For alignment and safety research, these results make the target measurable at the community level, show that conformance to a specification should be measured over varying elicitation conditions, and motivate a shift from models that imitate a community to models that competently serve one without claiming membership in it. For computational social science, they supply transparent, multilingual, and multimodal methods for understanding societal phenomena at scale. |
| 2026-12-05 | [Automated assessment of outcome reporting bias and safety signals across clinical trials using a domain-adapted language model](http://arxiv.org/abs/2612.08747v1) | Xumou Zhang, Qixuan Hu et al. | Outcome reporting bias and incomplete safety reporting in clinical trials can distort systematic reviews and delay identification of potential harms, but current assessment is manual, expert-dependent, small-scale, and retrospective. We developed CTLlama, a domain-adapted reasoning language model, through continual pre-training, supervised fine-tuning, and reinforcement learning on 358,870 ClinicalTrials.gov registrations and linked publications, and evaluated it against GPT-4o, Llama-3.1-8B-Instruct, and an XGBoost baseline on three meta-research tasks. For detecting outcome changes between registration versions (100 expert-annotated pairs), CTLlama (micro-F1 0.78, 95% CI 0.72-0.83) outperformed Llama-3.1-8B-Instruct (0.70, 0.64-0.74; p < 0.001) and was comparable to GPT-4o (0.73, 0.68-0.78; p = 0.27). For detecting outcome changes between registrations and published abstracts (104 labelled pairs), CTLlama (0.75, 0.69-0.80) outperformed GPT-4o (0.69, 0.63-0.74; p < 0.001) and Llama-3.1-8B-Instruct (0.43, 0.38-0.48; p < 0.001). For predicting differences in serious adverse events from prospective registrations (177 trials), CTLlama (0.66, 0.59-0.73) outperformed Llama-3.1-8B-Instruct (0.47, 0.40-0.54; p < 0.001) and XGBoost (0.41, 0.34-0.49; p < 0.001) and was comparable to GPT-4o (0.56, 0.49-0.64; p = 0.08). A domain-adapted open-weight model achieved frontier performance across three meta-research tasks while producing auditable reasoning chains, providing reproducible basis for scalable, prospective monitoring of reporting bias and safety signals in evidence synthesis. |
| 2026-12-05 | [Narrowing LLM Capabilities: Principles, Trade-Offs and Safety](http://arxiv.org/abs/2612.08716v1) | Daniel Jarne Ornia, Francisco Madaleno et al. | We study the narrowing of broadly trained, generalist Large Language Models (LLMs), and how to turn them into specialists while remaining coherent, useful, and safe. Our main proposal is to interpret narrowing through a damage and repair pattern: perturb or restrict a model, then repair it (through fine-tuning or distillation) on the tasks one wants to retain. We develop this view around three parallel approaches: pruning and distillation, subspace compression and finetuning, and a novel method using diffusion processes in weight space. Furthermore, we study an emerging problem when narrowing models, where alignment and safety guardrails degrade alongside any other capability outside the narrowing target, and models become more compliant to harmful requests. We theoretically analyse the proposed narrowing approaches, and evaluate extensively how the methods result in successful (or unsuccessful) narrowing on selected tasks, how easy it is to recover degraded capabilities, and how narrowing affects model safety and alignment. Our results provide a fundamental set of guidelines, design approaches, and empirical examples for how to effectively narrow LLM agents, what trade-offs emerge from narrowing, and how to make sure narrow, specialist agents remain safe to use. |
| 2026-12-05 | [Robust Advisory Autonomy for Traffic Optimization via Hierarchical Adversarial Reinforcement Learning](http://arxiv.org/abs/2612.08707v1) | Haohan Yang, Bizhao Pang et al. | Centralized coordination of autonomous agents' movements improves operational performance of multi-agent traffic systems, but the large-scale deployment of full autonomy remains constrained by safety-assurance requirements. Advisory autonomy, in which a centralized policy generates real-time driving advisories to human operators, practically integrates system-level coordination with human oversight to ensure operational safety. However, human involvement introduces two inherent sources of variability, i.e., compliance errors and partial participation. To address these issues, we develop hierarchical action-adversarial reinforcement learning, wherein an adversary models human non-compliance through structured action deviations, while the advisory policy is optimized for robustness against their worst-case effects. In addition, an inter-agent autoregressive mechanism is designed to sequentially generate joint guidance for participating human operators, thereby enabling adaptive coordination across varying participation configurations. We conduct extensive experiments in both airport surface and roadway traffic systems under diverse forms of human non-compliance. Compared to competing baselines, our approach demonstrates superior robustness in maintaining safety while minimally compromising traffic efficiency. |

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



