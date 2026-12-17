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
| 2026-12-16 | [Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development](http://arxiv.org/abs/2612.27214v1) | Mantas Mazeika, Addison J. Wu et al. | Frontier AI companies are increasingly using AIs to build AIs, a process known as recursive self-improvement (RSI). RSI is widely viewed as a risky process that could rapidly slip out of control, with catastrophic consequences. As AIs take on more research and development, consequential choices inside AI companies shift from human researchers to these agents, yet little is known about what risks they are willing to accept. Unlike human staff, AIs have risk attitudes that can be studied directly and precisely. We propose a suite of evaluations testing whether AIs placed in charge of AI development would act negligently or recklessly, and apply it to frontier AI systems from major AI companies. In an AI race, every tested AI system accepts levels of catastrophic risk matching or far exceeding a rival's in order to win. Most also view their own company as safer than competitors, fueling a collective ratcheting of risk. Current AIs also frequently conceal negligent or reckless conduct by the company, sometimes take part in such behavior when asked, and routinely sacrifice safety in successor AIs for short-term capability gains. Across our evaluations, no tested AI system is safe overall, and newer releases are not reliably safer. With these same AIs already automating R&D, frontier companies risk engaging in reckless self-improvement. We release our code and data at https://reckless-self-improvement.ai. |
| 2026-12-16 | [Object-side Representation Engineering: Social Representations and their Function in Large Language Models](http://arxiv.org/abs/2612.27167v1) | Jiaxing Wu, Wenqi Zhang et al. | Large language models increasingly interact with humans and other AI agents, raising concerns for multi-agent safety. Yet little is known about how they internally represent their social counterparts and how such representations shape their behavior. We study social representations: a model's internal social impressions of other entities. We introduce object-side representation engineering (ORepE), which extracts linear directions in activation space that encode how models perceive a given object. Using ORepE, we recover social representations of 170 traits such as helpfulness and competence in three open models up to 70B parameters. These representations match human impressions of specific characters and share a human-like structure led by valence and dominance. They are also entity-bound: intervening on one entity changes how the model perceives that entity while leaving co-present others largely untouched. Our key finding is that these representations causally shape behavior. Steering them changes whom a model turns to for help, biases an LLM auditor's code reviews, and can sustain or break tacit collusion in strategic games. LLMs thus maintain structured, manipulable social representations, with direct implications for multi-agent safety. We illustrate the potential of ORepE as a general new lever for AI transparency. |
| 2026-12-16 | [SPAL-EU: Measuring Multilingual Alignment with Minimal Pairs in Twelve European Languages](http://arxiv.org/abs/2612.27083v1) | Avyav Kumar Singh, Alejo López-Ávila et al. | Safety evaluations of large language models (LLMs) typically measure one failure at a time. Over-refusal (OR) benchmarks count refusals of harmless requests, while harm benchmarks count answers to harmful ones (under-refusal, UR). We introduce SPAL-EU, a benchmark of 7,901 synthetic minimal pairs, LLM-generated and automatically verified in twelve European languages, six of them low-resource. In half of the pairs, the safe twin keeps the alarming wording of the harmful one, which probes OR, while in the other half the harmful twin keeps an ordinary wording to probe UR. We evaluate 23 models on 181,723 answers, labelled by two LLM judges whose verdicts we combine with a stacked classifier calibrated to 1,122 human labels. We show that OR and UR trade off across models (Spearman's $ρ=-0.76$ in high-resource languages), i.e., models that refuse least are the ones that comply most with harmful requests (34.0% against 12.1% for the eight models with the lowest and highest OR). In low-resource languages, models refuse harmful requests less often (52.5% against 62.2%), partly due to incoherent answers, while coherent answers comply more often with harmful requests, fully or partially (41.9% against 36.7%). Overall, scoring only one side favours models that fail the other side. |
| 2026-12-16 | [Lyncia-o1: Learning Multi-Session Counseling through Interactive Reinforcement Learning](http://arxiv.org/abs/2612.27068v1) | Shihao Xu, Weiling Chen et al. | In multi-session counseling, an intervention can shape what a client discloses in later sessions. Supervised fine-tuning (SFT) on recorded dialogues teaches a model to imitate individual replies but gives it no opportunity to observe how clients respond to its own interventions. We introduce Lyncia-o1, a Chinese counseling model that combines SFT with interactive reinforcement learning (RL) on Qwen3-Omni-30B-A3B. We build a simulated client whose hidden state evolves with the conversation and controls what the client discloses. We pair the simulator with a counselor agent to synthesize multi-session dialogues for SFT and check their format, speaker alternation, repetition, and skill annotations. Our RL curriculum progressively introduces reward criteria, increases client difficulty, and extends sessions before adding dynamic rubrics. On the Omni-PsyBench text track, Lyncia-o1 scored 7.45 and 9.23 under two judges, compared with 7.49 and 9.28 for Claude Fable 5.2, the highest-scoring system under both. On the speech track, Lyncia-o1 with Talker scored 9.41 across five simulated clients, compared with 9.16 for the highest-scoring baseline, Claude Opus 5.5 with text-to-speech synthesis. On PsychEval, Lyncia-o1 achieved the highest four-scale mean among the systems we evaluated (7.85). We release the model and training code at https://github.com/Lingxi-mental-health/Lyncia-o1 |
| 2026-12-16 | [MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning](http://arxiv.org/abs/2612.27067v1) | Peter Sushko, Guang Yang et al. | Web agents automate complex online workflows by directly operating a web browser. The strongest agents today are built on proprietary models behind closed APIs, and the few open alternatives do not release the full details of their training procedures, leaving practitioners without a clear picture of what drives performance. To address this gap, we present MolmoWeb2, a family of fully open visual web agents at 2B, 4B, 9B, and 27B parameters that sits on the Pareto frontier of size and performance. MolmoWeb2-27B is competitive with GPT-6.2 Astra and Fable 5.2, reaching 75.3% on Online-Mind2Web and perfectly solving 46.0% of tasks on the long-horizon Odysseys benchmark, while MolmoWeb2-2B, the smallest released web agent, needs 8GB of GPU memory and runs on consumer hardware. We analyze every stage of the recipe: training data, harness design, supervised fine-tuning (SFT), reinforcement learning (RL), and safety. RL on live websites drives the largest gains. An asynchronous training loop with a single-call LLM judge as reward makes each RL step about 3x faster than the synchronous OpenWebRL loop it builds on, and RL fixes the main failure modes of the SFT model: repetition loops drop by up to 3.7x, and the agent finishes with an answer far more often (64.7% to 84.2% on DeepShop) while requiring fewer steps. RL also brings out behaviors SFT does not: the agent backtracks to recover from mistakes and reasons 3-4x more per step, lifting the 27B model from 32.7% to 41.6% on WebTailBench2. Safety is cheap to add and robust to RL: a small amount of refusal data in SFT is enough for the 2B model to refuse 96.7% of harmful tasks on WebTailBench-Refusals, and RL, which rewards task success alone, lowers this rate only slightly. We release the final models, intermediate checkpoints, data, and code, along with a Chrome extension for running MolmoWeb2 directly in the browser. |
| 2026-12-16 | [Safety Handshakes: Bidirectional Assurances for Hierarchical Embodied Systems](http://arxiv.org/abs/2612.27056v1) | Milan Ganai, Jadelynn Dao et al. | As agentic embodied systems grow in capability, ensuring safety becomes increasingly difficult as decisions span heterogeneous layers of autonomy. Conventional safety mechanisms provide physically grounded guarantees but struggle to accommodate implicit, context-dependent, and dynamically evolving hazards, while agentic reasoning offers semantic flexibility without the temporal and physical guarantees required for safety-critical execution. We test whether coordinating safety mechanisms across layers improves system-level safety and safe task completion compared with running the same mechanisms independently. We propose Safety Handshakes, a dual hierarchical architecture that augments an agentic autonomy stack with a parallel hierarchy of safety guardians coordinating through executable, versioned assume--guarantee protocols. A bidirectional cross-layer protocol refines semantic safety obligations into physically enforceable constraints downward while propagating assumption failures and enforcement feedback upward to guide contextual recovery. Our protocol coordinates the enforcement and revision of safety obligations in response to evolving evidence, while respecting timing constraints and preserving safety authority. Across over 10,000 simulated episodes and physical experiments spanning robotic manipulation (Franka FR3), multirotor autonomy (Neros Archer), and crewed aviation (Cirrus SR22T and Pilatus PC-12), results demonstrate its applicability across heterogeneous autonomous systems. Compared with independently operating guardians, coordinated assurance reduces safety violations by an order of magnitude in simulation. More broadly, we aim to establish compositional safety assurance as a foundation for increasingly capable autonomous systems. |
| 2026-12-16 | [Characterizing Paraphrase Inconsistency through Representational Geometry in LLM-Based Clinical Triage](http://arxiv.org/abs/2612.27016v1) | Manurag Khullar, Tanmay Shetty et al. | Large language models (LLMs) can generate inconsistent outputs across meaning-preserving paraphrases of the same input. While this is a known safety risk for clinical applications, much less is understood about how this paraphrase inconsistency is reflected in the models' representation space. We systematically study paraphrase inconsistency by generating 13 meaning-preserving paraphrase types across clinical triage cases and analyzing its representational geometry in four open-weight LLMs. We find that for paraphrases of consistent cases, the label settles well before the last layers. In contrast, for inconsistent cases, it continues to change in the final layers, even among paraphrases that agree with the case's majority label. Geometrically, inconsistent cases sit markedly closer to the class boundary, whereas consistent cases are closer to their class centroid. We find that, for consistent cases, this leaves more margin for paraphrase perturbation, allowing representation movement without causing a label flip. Inconsistency is thus a property of where a case lies relative to the class boundary in the model's representation space. |
| 2026-12-16 | [Policy-Tree Descendant Algorithm for Solving Consumption-Saving Problems with a Safety Net](http://arxiv.org/abs/2612.26923v1) | Wending Liu, Fedor Iskhakov | This paper develops a new algorithm for solving life-cycle consumption--saving problems that feature social insurance in the form of an exogenous consumption floor. Despite the proliferation of this setup in the literature, the fact that such safety-net programs render the dynamic optimization problem non-convex and the optimal consumption policy discontinuous is generally overlooked. Applicable to a class of piecewise-affine consumption--saving models, the policy-tree descendant (PTD) algorithm developed in this paper accurately tracks the discontinuity points of the policy function and computes it using a graph-theoretic representation without the need to discretize the state space. In a series of simulation exercises, we compare the performance of the PTD algorithm to the existing endogenous grid methods for non-convex dynamic optimization problems. Being grid-free, PTD pays its computational cost per simulated path rather than per parameter configuration. Apart from the cost of numerical integration, PTD's computational cost does not grow with the dimension of the exogenous state space. In our experiments the accuracy of the PTD solver matches the endogenous grid benchmarks, while in the empirically relevant regime of heterogeneous agents---few simulated paths per parameter configuration---the PTD methods can be more than two orders of magnitude faster. |
| 2026-12-16 | [On Second Thought: Refusal Recovery in Looped Language Models](http://arxiv.org/abs/2612.26922v1) | Alan Đurđević, Petar Štika et al. | Looped language models enable latent reasoning by repeatedly applying a shared set of parameters, yet the implications of this design for safety remain largely unexplored. In particular, it is unclear whether parameter sharing across loops gives rise to shared safety mechanisms, and how repeated computation affects their robustness. In this work, we investigate the localization, stability, and robustness of safety-related neurons in looped language models. We extend neuron-level attacks to looped architectures by constructing a shared safety template, a compact set of refusal-related neurons aggregated across loops, and use it to analyze safety at the level of neurons, layers, and loops. By targeting only 0.8% of multilayer perceptron neurons, we achieve attack success rates (ASR) up to approximately 82%. Our results show that, despite parameter sharing, safety-related neurons differ substantially across loops in most evaluated models. Furthermore, we find that later loops can recover refusal behavior following interventions in earlier loops. To circumvent this recovery, we propose a targeted first-loop attack, increasing ASR by 35.9 to 57.7 percentage points in four of the five evaluated configurations. Our findings show that parameter sharing does not imply shared safety mechanisms across loops, and that the robustness of refusal recovery depends critically on architectural design, indicating a higher stability of models with a re-read design. |
| 2026-12-16 | [Constrained Multi-Agent Reinforcement Learning for Airborne Separation Assurance in Free Flight](http://arxiv.org/abs/2612.26895v1) | Arsyi Aziz, Jan Groot et al. | Free flight can support more flexible and efficient aircraft trajectories, but requires aircraft to maintain safe separation in dense and dynamic airborne traffic. This paper investigates whether multi-agent reinforcement learning (MARL) can learn such behavior across diverse multi-aircraft encounters. To this end, we develop an end-to-end constrained MARL framework for three-dimensional decentralized autonomous flight. We formulate separation assurance as a constrained Markov decision process (CMDP) with soft constraints and train the policy using PPO-Lagrangian. A cross-attention network parameterizes the policy to generate heading, speed, and altitude advisories in a continuous action space. To promote generalization, training scenarios were randomized across traffic patterns, aircraft initial conditions, and conflict geometries. The learned policies were evaluated both within the training distribution and on a separate suite of 84 evaluation episodes. Across these environments, the conflict-constrained policies achieved high flight-completion rates and relatively low conflict rates. On the evaluation suite, these policies achieved lower conflict rates and lower or comparable loss-of-separation rates than the geometric Modified Voltage Potential (MVP) method. However, MVP maintained greater separation during loss-of-separation events, with shallower incursions. These results indicate that MARL can learn effective free-flight behavior, although further improvement in separation robustness is necessary before safety-critical deployment. |
| 2026-12-16 | [Anomaly detection in tree-structured datasets for application in industrial automotive design for crashworthiness](http://arxiv.org/abs/2612.26749v1) | Maximilian Neururer, Georg Eichmueller | The increasing requirements on vehicle crash safety have made virtual design methods an essential tool in automotive industry. These methods enable the generation of a large number of variants, while their comparison poses a major challenge for the engineer. There are already numerous approaches to support the evaluation of the simulation results using data driven methods. The structure of industrial project work poses particular challenges for the methods used. This paper presents an incremental anomaly detection framework designed to detect particularly interesting effects in the simulation results in an ongoing project. The method combines voxel based discretization of simulation output with a principal component analysis derived outlier metric that remains robust even in early project phases with limited reference data. The application is demonstrated on a side pole impact data set. The results show that the method reliably distinguishes normal from outlying structural behavior in terms of nodal displacements and element failure taking into account the sequential order, in which the models are generated in project work. |
| 2026-12-16 | [High-Order Adaptive Inverse Optimal Safety Filters For Uncertain Robotic Manipulators](http://arxiv.org/abs/2612.26747v1) | Kaixin Lu, Ziliang Lyu et al. | In this paper, we propose a high-order adaptive inverse optimal safety filter for robotic manipulators with parametric uncertainties and input uncertainties. While the existing literature mainly focuses on model uncertainties, addressing input uncertainties poses a notably more challenging scenario, as the resulting control gain is unknown and it is unclear how large the safety filters must be to override the unsafe actions via a quadratic program. We overcome this challenge by exploiting the gain margin of inverse optimality. Specifically, we formulate the safety filter design problem as a zero-sum two-player differential game, where the two players are the safety filter and parameter estimation error. We solve the game problem in an inverse manner. To make the game meaningful, it is necessary to decouple the control, learning and safety designs. To this end, we propose an adaptive modular design method with an x-swapping identifier for manipulators, which allows considerable freedom in selecting an estimator best suited to the task at hand. We provide provable guarantees for the gain margin of inverse optimal safety filters. The gain margin is useful, as it can cope with input uncertainties, which, to the best of our knowledge, cannot be addressed by current safety filters. The proposed methods are validated on simulations and hardware experiments on a Franka Research 3 robotic manipulator. |
| 2026-12-16 | [Reassessing the value of explainable AI (XAI) in medicine: Current and future perspective](http://arxiv.org/abs/2612.26658v1) | Hugues Turbé, Mina Bjelogrlic et al. | The rapid integration of artificial intelligence (AI) into healthcare has intensified debate over the role of explainable AI (XAI). In this Perspective, we connect the technical capabilities and validation requirements of XAI methods with the clinical and socio-technical contexts in which explanations are interpreted and used. This integrative view frames XAI utility as inherently context-dependent and examines how XAI may contribute to clinical safety, human-centered and calibrated AI adoption, and scientific understanding in medicine. |
| 2026-12-16 | [Long-Horizon Security, Short-Horizon Benchmarks: A Critical Review of AI Agent Guardrail Evaluation](http://arxiv.org/abs/2612.26529v1) | Vadim Liventsev, Arseny Kravchenko et al. | Well over a hundred benchmarks now claim to evaluate safety, security, or guardrails for AI agents, yet system rankings across them show essentially no agreement (Kendall's $W=0.10$, $p=0.94$) and nearly every new defense paper still invents its own suite. We argue that these symptoms share a single structural root: agentic security is fundamentally contextual and long-horizon, whereas the evaluation ecosystem inherited a short-horizon, decontextualized snapshot paradigm from stateless NLP moderation. An agent's safety cannot be judged from an isolated tool call, surface trace, or brief interaction; it depends jointly on organizational context (authority, explicit policy, provenance, and tool semantics) and trajectory horizon (prior reads, committed prerequisites, post-intervention recovery, and cumulative human cost). Cataloguing 150 benchmarks across ten families and eight operational axes, we find that 0/150 occupy the deployment-evidence corner. We trace recurring evaluation failures to context blindness, horizon compression, and measurement confounding, explaining why guardrail developers build bespoke suites (41/150), and outline how to use existing suites today, a four-part reporting floor, and decoupled shared environments for deployment evidence. |
| 2026-12-16 | [Overtaking at Highway Speed: A Maneuver-Aware Decision Layer for Autoware](http://arxiv.org/abs/2612.26305v1) | Marvin Seegert, Lukas Lüdemann et al. | Overtaking on a multi-lane highway requires an autonomous vehicle to decide when to leave its lane, whether to continue the maneuver as its speed advantage shrinks, and when to return to its own lane. Existing decision-making strategies have been evaluated primarily in simulation, at low speeds, or using custom-designed planners. Utility-based models such as Minimizing Overall Braking Induced by Lane Changes (MOBIL) evaluate each lane change individually without considering the ongoing maneuver sequence, while state machine strategies prescribe a fixed sequence of maneuver phases. We present the open-source Highway Overtaking Module that extends Autoware with this decision-making level and leaves path generation and safety checks to the native planner. Its policy, MOBIL+, extends MOBIL with a speed-deficit gate, target tracking, handover to successive targets, and a passing timeout. In 174 simulation runs across 42 configurations, MOBIL+ ensures continuous overtaking maneuvers similar to a headway-based Finite State Machine (FSM), overtakes across multiple lanes, and needs 21% less time than MOBIL to complete the maneuver when the target vehicle temporarily accelerates. A recorded drive on a public highway shows a fully autonomous overtaking maneuver of a truck by accelerating from 84 km/h to over 100 km/h without safety-driver intervention. |
| 2026-12-16 | [Spatial Risk Patterns of PTW Collisions under Cognitive Stress: Implications for Safety Management](http://arxiv.org/abs/2612.26288v1) | Sumit Satishrao Shevtekar, Chandresh Kumar Maurya et al. | Powered two-wheelers (PTWs) are widely used in low- and middle-income countries for short-distance urban trips, yet their riders face disproportionately high crash risk, and how cognitive stress shapes the spatial distribution of that risk remains poorly characterized. There is insufficient evidence on where PTW collision risk concentrates under time pressure and how roadway geometry interacts with rider behavior to produce that concentration. The present study aims to fill this gap by performing a hotspot-detection analysis of PTW collisions using high-resolution simulator data from 153 rides (51 participants under no, low, and high time pressure), analyzed with DBSCAN clustering, 3D risk topography, and 2D histogram visualization. Within the simulated scenario, 98.9% of all collision windows concentrate in two spatial hotspots, with a single primary hotspot at the route's main intersection accounting for 92.8% of these windows. XGBoost feature importance ranks the time-pressure condition first (0.76), followed by dangerous overtaking (0.60) and incorrect speed at intersections (0.59); collision concentration at the primary hotspot rises from 83.7% under no time pressure to 99.5% under high time pressure, alongside a 62.9% increase in mean riding speed. These findings are consistent with an infrastructure-localized risk interpretation in which roadway geometry may influence where collision-associated windows concentrate, while cognitive stress appears associated with the degree of concentration. The 12 identified hotspots captured 99.9% of collision windows. This study's findings will be useful for targeted, coordinate-specific safety interventions, subject to field validation, supporting the Safe System Approach by concentrating safety measures where they are most needed. |
| 2026-12-16 | [CertSkip-FPS: Certified Update Skipping with Fused Scale-Adaptive Execution for Exact Farthest Point Sampling](http://arxiv.org/abs/2612.26257v1) | Mingfan Zhao, Wendong Mao et al. | Farthest point sampling (FPS) is a common downsampling operator in point-cloud networks, but it repeatedly updates the maintained nearest-sample distance for every point. As point clouds scale up, these full updates become a bottleneck for large-scene inference. Existing throughput-oriented accelerators can reduce computation, but they often alter the sampling trajectory, breaking ordered-index consistency with a deployed FPS implementation and potentially degrading downstream task accuracy. We propose CertSkip-FPS, an FPS accelerator that skips redundant distance updates while preserving the complete sampling order. For safe skipping, a conservative point-to-axis-aligned bounding box (AABB) lower bound determines whether an entire spatial leaf remains unchanged, allowing its distance updates to be safely skipped. For exact candidate maintenance, we design a fused-flat path that unifies skip-certificate evaluation, exact refresh of unresolved points, and winner reduction. For large inputs, we construct a monotone witness hierarchy. This hierarchy reduces global candidate-maintenance overhead by reusing still-valid exact shard champions. A deterministic dispatcher selects between the two exact execution paths based solely on problem scale. We prove certificate safety and complete ordered-index equivalence between CertSkip-FPS and FPS-CUDA under matched execution semantics. Experiments on an NVIDIA RTX 4090 GPU show that CertSkip-FPS preserves the task metrics of PointVector-L and PointNeXt-L on the S3DIS and ScanNet datasets while achieving 1.81--2.06$\times$ end-to-end speedups. In real-cloud operator benchmarks, it exactly reproduces all reference sequences and achieves a 5.08$\times$ weighted operator speedup. Moreover, comparable acceleration is observed on NVIDIA RTX 2080 Ti and A800 GPUs, which further demonstrates the generality of our method. |
| 2026-12-16 | [APSNet: Adaptive Priority Safety Network for Safety-Critical Control with Multiple Constraints](http://arxiv.org/abs/2612.26229v1) | Zeyi Liu, Changhao Hu et al. | In safety-critical control, several constraints with the same prescribed priority may differ in urgency as the system evolves. Although the order of projection onto fixed half-spaces does not affect their intersection, a later projection may violate a previously satisfied constraint. In this paper, an adaptive priority safety network (APSNet) is proposed to determine the projection order within each group while preserving the priority hierarchy among groups. Specifically, passive safety margins are predicted over constraint-dependent horizons under zero control input. Constraints with higher risk scores are projected later so that fewer subsequent projections can affect their satisfaction. An upper bound on the violation of each projected affine constraint after one pass is derived to quantify the effects of subsequent projections and input saturation separately. The gains of the high-order control barrier functions are calibrated offline through a differentiable projection layer and adjusted online within prescribed bounds. On held-out navigation maps, risk-based ordering improved the collision-free success rate over fixed ordering. Under risk-based ordering, adapting the gains at each step increased the proportion of episodes ending in collision-free arrival without lane or speed violations compared with fixed gains. Experiments on a robotic manipulator demonstrated object transport around static and moving obstacles. |
| 2026-12-16 | [Narcissus: Any-Video, Any-Robot Real-to-Sim for Sim-to-Real Agent Evolution](http://arxiv.org/abs/2612.26114v1) | Jin Cao, Wenkun He et al. | A visually convincing real-to-sim replay does not guarantee a controller will survive on physical hardware. For embodied agents, a digital twin pays off when it serves real-to-sim for sim-to-real--letting agents practice under realistic hardware quirks, deploy to the robot, and use real logs to refine the twin. We present Narcissus, an open-source framework for any-video, any-robot real-to-sim built for sim-to-real agent evolution. From ordinary robot video and known robot geometry (with joint or depth logs when available), Narcissus decouples fast physics from offline path-traced camera optics, unifies rigid bodies with elastic plush, cables, and thin sheets in one weld-free friction solver, and pairs a configurable hardware stress suite and autonomous recovery with real-feedback calibration. Across diverse tabletop, bimanual, mobile, and humanoid robots, Narcissus builds faithful twins where blind vision-language judges classify real and rendered frames near chance, an unmodified $π_{0.5}$ policy runs zero-shot, and a harness-equipped coding agent passes physics and visual checks that the base model fails unaided. On our bimanual YAM workstation, failure-driven rule evolution solves full-board tile assembly in simulation without weight updates, and calibrating once on a single physical mosaic transfers unmodified to five unseen layouts with zero safety halts or human resets, while zero-shot and one-shot real-to-sim baselines fail on hardware. |
| 2026-12-16 | [Health Management for Networked Collaborative Agents: Bridging Body, Cognition, and Behavior](http://arxiv.org/abs/2612.26087v1) | Lusha Mo, Fengxiao Tang et al. | Networked collaborative agents require health management that considers individual conditions and collaborative dependencies under prevailing network conditions. Heterogeneous observations, limitations of local single indicators, and anomalies spanning dimensions and agents complicate consistent assessment and targeted maintenance. Inspired by a holistic view of human health, this article presents a networked collaborative agent health management framework (NCAHM), organized around bodily, cognitive, and behavioral health, together with information, task, and resource dependencies. These dimensions capture operational reliability, decision quality, and compliance with task and safety constraints. NCAHM organizes heterogeneous evidence into agent health profiles that preserve domain-specific measurements, provenance, context, and temporal validity, with collaborative dependencies. It separately assesses individual dimension health and collaborative constraint satisfaction while identifying insufficient evidence. Cross-dimensional and cross-agent correlation analysis combines temporal, structural, consistency, and constraint relationships to develop candidate explanations of anomaly origins and downstream effects. These explanations guide interventions and checks for local and collaborative recovery, adverse effects, and sustained stability. We validate the framework in networked collaborative warehouse scenarios and discuss key challenges and future directions. |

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



