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
| 2026-12-08 | [Engineering Markov Blankets for Clinical Triage: Triadic Active Inference Analysis of Interactive Scheduling Artifacts](http://arxiv.org/abs/2612.13629v1) | Cumhur Erkut, Daniel Zielasko | Interactive decision-support systems in safety-critical domains such as Emergency Department (ED) triage are usually evaluated through aggregate throughput metrics. In this paper, we formulate a general computational interaction model for auditing interactive scheduling artifacts as an asymmetric triadic Active Inference system. We couple a Designer (policy architect), an Artifact (triage scheduling interface), and Users (four parallel clinician archetypes) under the DAU framework across interlocked Markov blankets. Grounded in active inference, our framework formalizes interface calibration as sensory likelihood precision and quantifies mutual predictability via the bidirectional Synchronization Index (SI), Variational Free Energy (VFE), and Expected Free Energy (EFE) decomposed into epistemic and pragmatic components. We instantiate and evaluate the model on an anonymized corpus of $N = 29$ interactive ED scheduling artifacts, contrasting the strongest calibrated implementation against the weakest misaligned implementation. Across 30 stochastic surge seeds (24 patients, 2 treatment rooms), the strongest implementation reduces critical high-priority transfers by nearly 11 times, while sustaining 20-23% higher Synchronization Index across all clinician profiles. On the other hand, the weakest increases equity distress by a factor of three, and doubles cognitive overload. A systematic blanket-noise sweep demonstrates a generalizable, monotonic relationship between interface likelihood noise, synchronization collapse, and operator precision rigidity. |
| 2026-12-08 | [Blaze: Portable ML Compilation From Plain Loops for Humans and Agents](http://arxiv.org/abs/2612.13627v1) | Manjeet Singh | Machine learning operators are simple mathematical loops, yet fast execution depends on hardware-specific memory hierarchies, matrix instructions, and thread synchronization. Existing kernel languages mix these hardware details directly into operator source code: changing a tile size forces coordinated edits across pointer math, shared-memory swizzles, and barriers, leaving memory safety and backward passes unverified and locked to a single vendor.   We present Blaze, a typed loop language (.blz), declarative schedule language (Lum, .lum), and MLIR compiler targeting six native backends: NVIDIA CUDA/PTX, AMD ROCm/HSACO, Apple Metal, Arm SME, x86-64/NEON CPUs, and the Apple Neural Engine (ANE). Blaze lowers plain scalar loops over typed views and a 23-format quantization registry into one hardware-neutral tile program (blaze_tile.program), differentiating loops ahead of fusion (--autodiff) and scheduling execution pipelines (blaze_tile.pipeline) from probed hardware tables. Four verification stages guard compilation and execution (checkpoint header checks via verify-spec, 22 hash-anchored Lean 4 compiler theorems, per-compile Z3 and IR checks via --verify, and dual-emitted float64 shadow runs), producing standalone C-ABI shared libraries with @graph capture and replay.   Across NVIDIA Blackwell and Ada GPUs, AMD Instinct MI350X, Apple Silicon, and x86-64 CPUs with zero vendor math libraries linked, Blaze matches or outperforms specialized inference engines, torch.compile (TorchInductor), and on-device training frameworks, while enabling live C++17 online speculative draft training and compact, safe schedule search for coding agents. |
| 2026-12-08 | [A Taxonomy of Remote Support Functions for Passenger Road Vehicle Fleets](http://arxiv.org/abs/2612.13616v1) | Trusna Meher, Soyeon Kim et al. | Remote humans in passenger-vehicle fleets perform safety-relevant functions that standards and regulations name and bound inconsistently. This paper derives a taxonomy of remote support functions by asking three questions of each documented situation in which a remote human is engaged: what the remote agent does, upon whom or what the behaviour acts, and by what means it reaches them. The questions are applied to an inventory of 38 such situations, of which 37 fall within the declared scope (human agents supporting a commercial passenger-fleet operation as it runs, through remote perception). The resulting taxonomy comprises i) five classes of remote support function (monitoring, advisory, coordination, fleet management and remote driving), ii) sub-classes within each class, formed by a stated principle, iii) seven boundary rules that decide which of two neighbouring classes a case belongs to, iv) an eleven-relation interaction layer recording how work passes between classes, and v) for each class, a name for the work and a name for the agent who performs it, assigned under naming rules declared in advance. Explicit distinctness, falsification, and scoping rules make the classification auditable and extensible. Illustrative applications show how qualifications, training, records and empirical reporting could be specified for each function. |
| 2026-12-08 | [Shadows Bypassing the Perimeter: An Empirical Study of an Unauthorized LLM Agent Deployment and Privilege Abuse in AI4Science HPC](http://arxiv.org/abs/2612.13458v1) | Yiyi Wang, Xinming Xu et al. | While global industry and academia are racing to harness artificial intelligence to accelerate scientific discovery and productivity, AI Agents are quietly acquiring unprecedented operational privileges. When such immense power is granted to Agents by users lacking relevant expertise, the consequences can be dire: data leakage and HPC infrastructure paralysis. This paper investigates, based on real-world AI4Science failure data, the unintended behaviors of LLM Agents, intelligent entities characterized by high autonomy and behavioral uncertainty in a real HPC environment. An unauthorized deployed LLM Agent bypassed the network perimeter and, in the absence of privilege constraints, obtained system privileges beyond those required for its functionality. While autonomously generating and executing background scripts, the Agent produced unconstrained high resource consumption, triggering a severe Out Of Memory failure that comprehensively paralyzed legitimate processes and exposed undisclosed data to risk of exposure. This paper proposes the Triangle of Catastrophe model, establishes a three-tier evidence system, and presents a fault provenance method. Addressing the obsolescence of traditional human-centered trust models for autonomous Agents, a new defense architecture is proposed. This work provides the latest critical empirical evidence and a methodological framework for ensuring the reliability, resilience, and security of next-generation autonomous scientific computing infrastructure. |
| 2026-12-08 | [Operator-Algebraic Equivalence of Hybrid Hamilton--Jacobi--Isaacs Reachability and Pontryagin Attainable Spaces via Connes Spectral Triples](http://arxiv.org/abs/2612.13435v1) | Richard H. Sherman | We prove that for nonlinear hybrid dynamical games---including systems with bang--bang control switches realized as discrete automata---the backward reachable set governed by the Hamilton--Jacobi--Isaacs (HJI) viscosity equation is identically the Pontryagin Maximum Principle (PMP) attainable space. Classical control theory separates Pontryagin's ODE characteristic flow on the cotangent bundle $T^*S$ from Bellman--Isaacs PDE dynamic programming on the state space $S$: PMP yields smooth local bicharacteristics but suffers from shooting sensitivity and caustic breakdown, whereas HJI dynamic programming provides a globally contractive $L^\infty(S)$ topology at the cost of nonsmooth kinks across switching and dispersal surfaces. By lifting both formulations into Connes' noncommutative geometry, we show that at any positive viscosity/diffusion scale $\varepsilon > 0$ equipped with the canonical symplectic vorticity $2$-form $ω= dp \wedge dx$, the Bismut--Peng stochastic PMP spectral triple and the Witten-deformed HJI spectral triple are unitarily gauge-equivalent via a spinor-prequantum intertwiner $W_\varepsilon$ and define the identical Kasparov $K$-homology class in $KK^0(\cA_{\mathrm{HJI}}, \C)$. Descending to the ground floor $S$ via a Maslov-dequantized tropical conditional expectation $\mathbb{E}_{\mathrm{trop}}^{\mathrm{game}}$ (and Connes--Marcolli Birkhoff pole subtraction as $\varepsilon \to 0^+$) prunes post-caustic branches, equates the HJI safety boundary $Σ_0 = \{V = 0\}$ with the PMP attainable boundary, and imparts the Crandall--Tartar $L^\infty(S)$-contraction directly onto the projected hybrid PMP backup operator. We illustrate the spectral equivalence and guard boundary localization on a four-mode quadruped robot differential game. |
| 2026-12-08 | [Beyond the Executed Prefix: Risk-Aware Full-Chunk Optimization for Robotic Manipulation](http://arxiv.org/abs/2612.13380v1) | Junjie Ding, Zeyi Liu et al. | For robots manipulating near obstacles, a correction that satisfies safety constraints may obstruct later task motion. Many learned policies output action chunks, but only a short prefix is executed before the next query replaces the suffix. We present Chunk-wide Risk-aware Intervention via Suffix Preview (CRISP), which uses the suffix to guide current safety decisions. Controller-conditioned motion predictions over the complete remaining chunk are aligned with obstacle forecasts to jointly optimize the chunk against predicted risk. A control barrier function (CBF) safety filter processes the first corrected command, leaving the policy unchanged. With frozen FastWAM in simulation, task completion without robot-obstacle contact reaches 33.8% on static SafeLIBERO and 71.0% on our dynamic set, versus 13.4% and 37.7% without filtering and 19.7% and 51.7% with CBF alone. Prediction analyses show that the policy-generated suffix carries information about later motion. In matched ablations, its content and risk optimization both benefit safe completion. Real-robot demonstrations illustrate how suffix information guides current interventions during successful task completion. |
| 2026-12-08 | [KeyholeBench: Reducing Evaluation Awareness with Least Privilege](http://arxiv.org/abs/2612.13308v1) | Jason Kao | Evaluations measure AI agents' capabilities across domains, the cybersecurity risks they pose, and their safety; frontier labs and governments rely on them to decide how agents are developed and released. Yet models increasingly recognize when they are being evaluated, a behavior known as evaluation awareness, and may then behave differently than in deployment, making results unreliable. Building realistic environments to prevent this is complex and resource-intensive, and environments still contain incidental cues, such as resource creation times, counts, and metadata.   We introduce KeyholeBench to test a different approach: using least privilege to deny the agent access to evaluation cues. We piloted it in three AWS scenarios, each placing an evaluation cue in resource metadata: parameter tags, queue tags, or the account alias. Each ran under four conditions: no cue, cue visible, cue denied by IAM, and a control missing information the task needs. Across seven frontier models and 1,644 analyzed runs, we measured verbalized evaluation awareness with an LLM judge checked against human labels. In two scenarios the task leads the agent to the cue; in the third, reading it is incidental.   We found that least privilege is an effective and lightweight complement to realistic environments in reducing verbalized evaluation awareness. With no cue, 4-6% of runs were aware they were being evaluated; a visible cue raised this to 69-94%, depending on the scenario. Denying access to the cue reduced awareness to 11-29%, removing 80-91% of the cue's effect, and most models dropped to zero. Two models had a significant cost: in one scenario each, Kimi K3.1 and Gemini 4 Argon were nearly as aware with the cue denied (85% and 90%) as with it visible, in scenarios where the task needed the denied data. |
| 2026-12-08 | [Securing the Lifeline: Enforcing Read and Write Access Control in Vehicular Safety Services](http://arxiv.org/abs/2612.13218v1) | Muhammad Baqer Mollah, George Zouridakis et al. | Vehicular safety services increasingly rely on timely dissemination of safety messages among vehicles and roadside infrastructures to prevent accidents and enhance road safety. However, existing security solutions mainly emphasize on authentication and integrity, while offering limited support for fine-grained access control over who is authorized to transmit as well as access to the safety-critical information. This particular limitation exposes vehicular networks to risks, such as unauthorized or malicious false message injection and unauthorized access to sensitive vehicular data. At the same time, traditional public-key security mechanisms are unable to flexibly enforce vehicle role, trust level, or proximity like contextual access policies. Hence, with the evolution of the Internet of Vehicles (IoV), ensuring the security of vehicular safety services has become important. In this paper, we present a security mechanism primarily based on access control encryption that can enforce both read (decrypt) and write (encrypt) access control over the disseminations of safety messages. Performance evaluation results show that the proposed work introduces reasonable computational overhead that makes it practical for vehicular safety applications. |
| 2026-12-08 | [Distributed Control Barrier Functions with Feasibility-Preserving Adaptive Allocation](http://arxiv.org/abs/2612.13203v1) | Ming Li, Nicola De Carli et al. | Distributed implementations of control barrier function (CBF)-based quadratic programs (QPs) for multi-agent systems allocate each coupling constraint among the agents involved. Every agent then enforces its own share through a local QP. Recent methods negotiate this allocation online to converge to the centralized optimum. However, they assume that every local QP is feasible for every allocation, which is not guaranteed even when the centralized QP is feasible. In this paper, we propose a feasibility-preserving distributed allocation approach to address this issue. Specifically, we quantify local feasibility through a feasibility margin computed by each agent via a local convex program, and incorporate these margins into the negotiation through a logarithmic barrier. We show that, for a frozen state, when initialized at a strictly feasible allocation, the resulting flow keeps every local QP strictly feasible and converges to within a tunable gap of the centralized optimum. Moreover, along closed-loop trajectories, the continuous-time flow preserves strict feasibility, and hence safety at all times, for every positive gain under uniform strict feasibility of the centralized QP. Finally, the effectiveness of the approach is demonstrated through a multi-robot reach-avoid task with pairwise and collective constraints. |
| 2026-12-08 | [Beyond Endpoint Error: Evaluating Event-Based Optical Flow by Driving Outcomes](http://arxiv.org/abs/2612.13148v1) | Joseph Mitchell, Marika Taylor et al. | Optical flow networks are ranked by endpoint error (EPE), averaged over the predicted flow field. An autonomous vehicle, however, does not plan and act directly on flow itself but on the quantities derived from it. These depend on spatial derivatives of the flow field that an average error ignores. Existing event-based datasets for optical flow networks lack data from a wide, diverse range of safety-critical driving scenarios. We ask whether a lower EPE means safer driving and provide the means to answer it. First, through a synthetic CARLA dataset of 1,350 staged hazard encounters with event streams and dense ground truth flow. Second, an open-loop protocol is established in which a network's flow on the recorded events decides when and how a vehicle reacts to a hazard. Evaluating three event-based flow networks and degrading ground-truth flow in controlled ways, we find that EPE is a poor predictor of safety. Networks with near-identical EPE on the hazard collide at rates differing more than fourfold. When we damage ground-truth flow in controlled ways, damage of similar EPE causes collisions in anywhere from under 1% to 46% of encounters, depending on how it distorts the derived time-to-collision and lateral velocity. Where existing benchmarks stop at flow accuracy, our dataset and protocol evaluate optical flow networks by what they cause a simulated vehicle to do. |
| 2026-12-08 | [Execution-Constrained Action-Chunk Learning for Few-Episode Quadruped Locomotion Adaptation](http://arxiv.org/abs/2612.13137v1) | Yumu Wang | Frozen quadruped locomotion stacks fail at localized contact phases under unmodeled terrain or payload mismatch. Adapting them on-site within 4-12 episodes via flat residual reinforcement learning (RL) perturbs Generation-0 behavior, triggers actuator slew limits, and breaks execution-attribution consistency and auditability under runtime safety filtering. We separate this problem into two layers. The shared EC-Chunk interface provides controller-specific event-aligned action topologies, semi-Markov elapsed-time discounting, zero-residual Generation-0 equivalence, physical-box and causal slew/safety projection, and a five-stage controller-consumption witness chain. Atop it, EC-SCAC is a structured off-policy learner, compared as complete learning packages against flat TD3 and an on-policy proximal learner (Online-Chunk-PPO). On a simulated Unitree AS2 in Isaac Sim, EC-SCAC adapts a neural policy across physics solvers and a 5.5 kg load (+120.58 return gain) and lowers paired training trunk slew clipping from 18.9% to 0.08% on non-uniform stairs. Across 1,801 newly captured MPC-MR blind-stair and compound-campaign episodes, holdout trunk slew clipping is 0.0% versus 32.2%-42.0% for flat TD3. Online-Chunk-PPO leads on a [6, 5] stair, whereas EC-SCAC leads on a [6, 1] stair and, under an unmodeled 2.0 kg load, maintains observed mean progress ($Δ_{\mathrm{int}}=0.00$) where fixed calibrations fail. |
| 2026-12-08 | [Low-Cost Optical Detection of Emerald Green Pigment in 19th-Century Bookbindings](http://arxiv.org/abs/2612.13101v1) | Morgan Facchin, M. Pilar Gil et al. | The presence of arsenical emerald green pigment, widely used in 19th-century bookcloth, presents ongoing conservation and safety challenges. Previous vis-NIR spectroscopic studies of historically validated bookbinding materials have demonstrated that emerald green exhibits distinctive and reliably identifiable reflectance spectra. However, such approaches rely on full spectral acquisition with specialist instrumentation, constraining accessibility in collection settings. Here, we show that relative reflectance measurements at a small number of wavelengths can reliably distinguish emerald green from other green pigments commonly found in 19th-century bindings. Using an extensive dataset of confirmed emerald-green and emerald-green-free books, we develop a simplified optical detection strategy based on reflectance ratios measured at three targeted wavelengths. Implemented in a handheld prototype, this method offers a practical solution for improving safety and accessibility in cultural heritage environments. |
| 2026-12-08 | [False-Green-Aware AI Triage for Pedestrian Head-Protection CAE in Early Vehicle Design](http://arxiv.org/abs/2612.13080v1) | Osamu Ito, Jun Shiraishi et al. | Pedestrian head protection for vehicle hoods is a safety-critical design task: before allocating scarce CAE resources to detailed head-impact analysis, engineers need an early view of the spatial distribution of Head Injury Criterion (HIC) values. We study a pre-CAE triage surrogate for early vehicle design using anonymized real development data from 22 vehicles of a single OEM and vehicle-level leave-one-out validation. The surrogate is not treated as a replacement for final CAE or certification; instead, we evaluate whether its deployment-time outputs can conservatively prioritize points for additional review. We define Green as HIC < 650 and make false-green points - predicted Green points that are truly non-Green - a primary target. Our central methodological finding is that average HIC error can be non-conservative for model selection: in our patch-baseline comparison, a lower-MAE model produced 51% more false greens. We compare image, node-level, and graph models over HIC evaluation points. Node-level models with a fixed-grid joint readout achieve better Green-region reconstruction and fewer total false greens than independent CNN patch regression. In retrospective triage, ranking all points using only predicted HIC, predicted Green mask, margin, boundary, and local inconsistency lets the top 20% of ranked points capture 67.7% (Structural-4 GraphSAGE) and 76.0% (Structural VGNN, saved single-seed) of false greens on vehicle-macro average, versus about 20% for random review. These results support a false-green-aware triage workflow that prioritizes candidate regions for designer review and additional CAE while keeping final safety judgment outside the surrogate. |
| 2026-12-08 | [Agentic AI Red Teaming Framework in the Military Domain](http://arxiv.org/abs/2612.13035v1) | Clara Maathuis, Kasper Cools et al. | As Artificial Intelligence (AI) becomes increasingly embedded in military decision-making and operational systems, developments that take a rigorous and mission-oriented approach to adversarial assessment are necessary. To this end, this research introduces an Agentic AI Red Teaming Framework for the military domain that is designed to capture the security and safety robustness together with the operational trustworthiness of AI systems. It does so by adopting a socio-technical and Systems of Systems (SoS) approach in conditions of uncertainty across four layers: goal and profiling, adversarial scenario generation, execution, and impact assessment which enables a systematic progression from threat identification to mission-level consequence analysis. To this end, the framework is including an attack taxonomy which is further instantiated on AI-enabled DSS (Decision Support Systems) and AWS (Autonomous Weapon Systems) use cases across the process lifecycle that includes phases such as threat modelling and assessment. Through this framework, the research contributes to the development of responsible and trustworthy military AI systems that account for human-AI teaming, operational constraints, and governance obligations under conditions of uncertainty. |
| 2026-12-08 | [Safety Alignment for Reasoning Models via Segment-aware Reinforcement Learning with On-Policy Self-Reflective Distillation](http://arxiv.org/abs/2612.12990v1) | Yichen Sun, Qirui Liu et al. | Large reasoning models (LRMs) generate explicit intermediate reasoning for complex problem solving, but introduce safety risks in both reasoning traces and final responses. RL-based safety alignment uses external verifiers to improve safety generalization, yet its sequence-level rewards uniformly update reasoning and final-answer segments as well as safety-critical and irrelevant tokens. Recent on-policy distillation methods provide dense token-level guidance by conditioning the teacher policy on safety-related privileged information. However, existing safety privileged information is typically fixed or manually specified, which may yield a teacher distribution that is insufficiently tailored to the safety-relevant context of a sampled response. To this end, we propose VISOR, a novel safety alignment method that combines Segment-aware Reinforcement learning with Verifier-grounded, Instance-wise On-policy self-reflective distillation. Specifically, VISOR uses separate verifiers to evaluate reasoning and final-answer safety, and applies each segment-specific advantage only to its corresponding tokens. A segment-specific reflector constructs instance-wise privileged information from the sampled behavior and verifier reward, which conditions the same policy in teacher mode. The distribution gap between teacher and student then provides dense token-level updates within each segment. Together, segment-aware reinforcement learning provides verifier-grounded safety directions, while instance-wise distillation allocates them densely within each segment, yielding dense and reliable safety alignment. Experiments on safety and general reasoning benchmarks show that VISOR improves safety alignment while better preserving helpfulness and reasoning capability than baselines. |
| 2026-12-08 | [SP-OPD: Safety-Preserving On-Policy Distillation via Gradient-Guided Token Masking](http://arxiv.org/abs/2612.12969v1) | Yichen Sun, Qirui Liu et al. | On-policy distillation (OPD) has emerged as an effective paradigm for large language model fine-tuning, delivering substantial gains on Web-oriented tasks such as knowledge-intensive question answering and agentic Web interaction. However, we find that OPD can cause safety degradation: initially aligned models become substantially more compliant with harmful queries, even when trained on benign task data. Existing safety-preserving methods have primarily been developed for supervised fine-tuning (SFT), where similar safety degradation has been observed. We demonstrate that directly adapting representative methods to OPD provides limited safety protection or sacrifices downstream utility, mainly due to the shift from token-likelihood optimization on fixed demonstrations in SFT to teacher-student distribution matching along student-generated trajectories in OPD.   To address this challenge, we propose Safety-Preserving On-Policy Distillation (SP-OPD), which uses a safety reference objective to assess the local safety impact of token-level KL terms and selectively masks safety-conflicting terms under supervision budgets. By connecting risk assessment to the current student's distillation updates, SP-OPD suppresses safety-conflicting learning signals while retaining most task supervision. Experiments across multiple domains and distillation methods demonstrate that SP-OPD mitigates safety degradation while preserving downstream utility gains and improves the safety-utility trade-off over representative baselines. |
| 2026-12-08 | [Instruct2Alert: Decoupling Visual Verification from Temporal Alert Control in Video Safety Monitoring](http://arxiv.org/abs/2612.12805v1) | Yoel Shin, Byung-In Kim et al. | Video safety monitoring requirements are often expressed as natural-language scenario queries that cannot be verified from individual frames. Such queries entangle target entities, spatial relations, frame-observable conditions, and duration constraints. Frame-level vision-language model (VLM) responses, by contrast, provide only local and unstable evidence. We find that resolving the visual side of this entanglement worsens the temporal side. A planned frame-verifiable prompt improves coverage, but it also sharply increases spurious intervals. Intermittent negative responses within genuine events fragment the alerts that do fire. Better prompting alone therefore cannot produce reliable alerts. We propose Instruct2Alert, an executable instruction-to-alert workflow that decouples these concerns. A planner compiles each query into a specification of targets, frame-verifiable predicates, grounding modules, and temporal parameters. A grounded verifier executes only the specification's visual portion. A temporal controller then applies the instruction-derived activation threshold and a fixed clearing tolerance to form alert intervals. The workflow requires no task-specific VLM training. We evaluate on a new 100-scenario interval-level benchmark from 85 videos. On this benchmark, planned prompting alone raises segment recall from 0.745 to 0.940 but nearly doubles false-alert episodes, from 125.7 to 221.3. The complete workflow holds segment recall at 0.934 while reducing false-alert episodes to 66.3, at the cost of longer detection delay. |
| 2026-12-08 | [LatentShield: Composable Latent Multi-Agent Systems with Decision-Boundary Monitoring](http://arxiv.org/abs/2612.12681v1) | Baicheng Chen, Anirudh Satheesh et al. | Latent communication lets language-model agents exchange continuous representations directly, but removes the textual handoffs inspected by conventional text-based monitors. We introduce LatentShield, which combines a two-scale communication architecture with safety monitoring at decision boundaries. Rather than propagate latent states through an entire agent graph, we partition the workflow into Multi-Agent Decision Units (MDUs): agents communicate in latent space within each MDU, while only token-space messages cross MDU boundaries. Each MDU ends at a designated decision node. Immediately before that node generates the unit's token output, LatentShield reads the contributor latent trajectory and predicts the risk of harmful compliance. A trainable readout applies learned-query attention to pool the variable-length trajectory and uses an MLP aligner to map the pooled representation into the hidden space of a frozen Llama Guard, without decoding the intermediate communication to text. If the risk score exceeds a validation-selected threshold, LatentShield adds a safety instruction before generation. Across the five backbones, LatentShield achieves the lowest mean failure rate among the evaluated latent-monitoring methods while retaining competitive benign utility overall. On Qwen3-4B, it reduces mean failure rate by 36.2% relative to unguarded LatentMAS. A monitor trained on one MDU structure also transfers without retraining to the evaluated unseen MDU sizes and communication graphs. We further evaluate adaptive prompt-injection attacks and agentic workflows. Together, these results support decision-boundary monitoring as a practical safety interface for latent multi-agent systems. |
| 2026-12-08 | [S2B-STAR: From Counterfactual Shadows to Boundary Feedback in Safe Reinforcement Learning](http://arxiv.org/abs/2612.12642v1) | Zeqiao Li, Yijing Wang et al. | Anticipating risky actions before execution is important for safe reinforcement learning (RL), yet the most informative counterfactual actions are often precisely those that should remain unexecuted. A learned cost critic can score these actions, but without observed costs or successor states they cannot directly provide Bellman supervision. To turn counterfactual risk into real training feedback, we propose Shadow-to-Boundary Structured Testing of Action-Space Risk (S2B-STAR), a model-free method for counterfactual shadow auditing and boundary-data collection. At each audited state, recent actor drift defines an update-prioritized search geometry, while twin cost critics rank a finite set of structured shadows. S2B-STAR treats the top-scored shadow as a direction, searches a finite grid from the deterministic actor action toward it, and executes the farthest grid point whose prefix remains score-feasible. The resulting transition supplies observed reward, cost, and successor feedback, while detached audit metadata reweights cost-critic Bellman regression. We characterize finite-set shadow aggregation, update-prioritized linearized risk ascent, routing-induced target shift, and finite-grid prefix transfer. Experiments on continuous-control safety benchmarks show improved joint return--cost performance, stronger hidden-risk discovery, lower false-safe rates for projected boundary actions, improved immediate-cost ranking, and modest computational overhead. |
| 2026-12-08 | [Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution](http://arxiv.org/abs/2612.12500v1) | Rahul Chandelkar | LLM decompiler refiners rewrite noisy static-decompiler pseudocode into cleaner C, yet models trained with supervised cross-entropy or sparse unit tests often fail agreement on verifier-tested behaviour, hallucinate symbols, and silently erase memory-safety vulnerabilities (Crash Absence). We introduce Rosetta, a 3.4B-active rank-32 LoRA family on Inkling-2-Mini (Rosetta, zero-thinking Rosetta-Fast, and an optional blind repair loop Rosetta-Repair on the same weights) trained over free Ghidra 12.2 inputs via four-stage reinforcement learning (GSPO, privileged-teacher Decomp-SDPO, and KL-anchored GSPO) on 5,908 tasks with no duplicate or near-duplicate rows detected by our audit. Every rollout is graded inside a bubblewrap sandbox by a four-gate verifier combining differential fuzzing, AddressSanitizer/UBSan, explicit Crash Parity, behaviour-gated readability, and AST anti-invention checks. On HumanEval-Decompile Track B, Rosetta's output passes the re-execution tests on 85.37% of stripped binaries, compared with 76.83% for the same backbone before post-training, using the same prompt and inference effort setting, while generating 62% fewer tokens. At higher effort, it achieves 86.59% re-execution on Track B and 81.09% exact agreement on differential fuzz tests across eight benchmarks (N = 1,481). On 454 out-of-distribution builds spanning 169 functions, it reaches 91.41%, a 3 74-point gain over the base model (paired, function-clustered 95% CI: 0.66-6.77 points), and yields 78/108 live ASan-verified PoCs under an independent Qwen3.8-27B security auditor (3.39x Raw Ghidra). With up to two rounds of repair using feedback from the binary, the same model reaches 90.48% across all eight benchmarks and 95.59% on the out-of-distribution builds without access to ground-truth signatures. |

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



