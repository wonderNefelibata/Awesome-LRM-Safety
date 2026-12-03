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
| 2026-12-02 | [Actor-Critic Neural Control Barrier Functions for Metric Temporal Logic Tasks](http://arxiv.org/abs/2612.04327v1) | Shubham Sanjeev Kolhe, Jie Fu | Recent works have developed control barrier function (CBF) based methods for enforcing safety and temporal constraints in robotic systems. However, synthesizing feedback controllers for nonlinear systems under metric temporal logic specifications remains challenging, due to the stringent timing requirements in metric temporal logic. The problem is especially difficult when both the controller and the certificate for satisfying the formula must be learned from data. In this paper, we propose an Actor-Critic Neural Control Barrier Function (AC-CBF) framework for jointly learning feedback policies and neural CBF certificates that satisfy a subclass of metric temporal logic tasks. We focus on specifications involving the bounded Until operator, where state constraints must be maintained until performance conditions are achieved before a prescribed deadlines,   for example, the system must stay in region A during time until region B is reached within a specific time frame. By leveraging the recursive property of the Until operator, we propose a new learning algorithm for a neural barrier critic using a Bellman-style target induced by the logical semantics of the specification. The actor is then optimized to satisfy a discrete-time control barrier condition through the learned critic. We then extend the learning framework to disjunction of metric temporal logic formulas with bounded until operators. Simulation results on holonomic and non-holonomic robotic navigation tasks show that the learned policies satisfy time-constrained goal-reaching objectives while avoiding obstacles. We further visualize the learned barrier functions to illustrate the time-dependent reachability structure captured by the critic. |
| 2026-12-02 | [Crashtral: A Foundation Model for Full-Vehicle Crash Simulation](http://arxiv.org/abs/2612.04257v1) | Benjamin Holzschuh, Cristiana Diaconu et al. | Explicit finite-element analysis is the main tool for assessing crash safety in vehicle development. Simulations reduce the need for physical crash tests, but they remain expensive. A single full-vehicle run takes hours or days on hundreds to thousands of CPU cores, and tens of thousands of virtual crash tests are needed before a new vehicle reaches production. AI models that approximate the solver output in seconds rather than hours would enable engineers to accelerate this development cycle by orders of magnitude. We introduce \emph{Crashtral}, the first foundation model for frontal full-vehicle crash simulation. It generalizes across vehicles and across their variations in shape, materials, and part thicknesses. As with large language models, this generalization is unlocked by data and scale. We train on the largest crash dataset to date, with 55k simulations (40k for pretraining), and find that generalization emerges as the model grows: with enough capacity, a single Crashtral model outperforms per-vehicle specialists at equal compute. Crashtral is based on the \emph{Armadillo} architecture, a novel multi-scale transformer using geodesic patches, which advances the accuracy--compute Pareto frontier beyond previous state-of-the-art architectures. In industrial settings, AI models are limited by data. Each new vehicle or mesh resolution requires new simulations to train on. On meshes ten times finer than in pretraining, close to industrial fidelity, fine-tuning Crashtral reaches 3\% relative error with $18\times$ fewer simulations than training from scratch. The more vehicle designs Crashtral is pretrained on, the more data-efficient fine-tuning becomes, opening a scalable path toward crash simulation models for industrial use. |
| 2026-12-02 | [Unified Constraint-Embedded Dynamic Inversion for Multi-Envelope Trajectory Tracking of Unmanned Airships](http://arxiv.org/abs/2612.04255v1) | Rongwei Liang, Mostafa Hassanalian | This paper addresses constrained trajectory tracking of unmanned airships subject to strong dynamic coupling, model uncertainty, actuator admissibility requirements, and wind disturbances. Existing prescribed-performance, barrier-function, and safety-filter designs typically handle tracking-error constraints, physical state envelopes, and rate limits in separate layers, making it difficult to guarantee their compatibility with body-frame force and moment realization. To address this problem, a composite-barrier dynamic inversion framework is proposed. The method embeds tracking-error, output-envelope, and inertial-rate constraints into a unified barrier-coordinate representation, designs an admissible acceleration command in the transformed space, and maps it to generalized force and moment inputs through nonlinear dynamic inversion. In addition, a smooth adaptive robust term is designed to compensate for bounded lumped disturbances without requiring known disturbance magnitudes. Lyapunov analysis proves boundedness of the transformed states, adaptive estimate, acceleration command, and force/moment input, and establishes forward invariance of the original tracking-error, output, and rate constraint sets with asymptotic tracking convergence. Full six-degree-of-freedom simulations under transient gust disturbances show strict constraint satisfaction and bounded actuation. Compared with output-barrier, tracking-error-barrier, and safety-braked proportional-derivative baselines, the proposed controller shows lower post-gust position errors, faster transient recovery, and stricter maintenance of the prescribed motion envelopes. |
| 2026-12-02 | [An Efficient, Universal and Scalable Quantum Compiler](http://arxiv.org/abs/2612.04231v1) | Tao Zhang, Linghui Chen et al. | Efficient quantum circuit compilation is essential for both near-term and fault-tolerant quantum computing. However, existing compilers struggle to simultaneously achieve universality, scalability, and high optimization performance. Here, we present a quantum compilation algorithm LuWu based on the ZX-calculus, discovered through a human-AI collaboration. By operating directly in the ZX-calculus, the compiler guarantees exact equivalence without requiring circuit verification and applies universally to arbitrary quantum circuits. Its runtime scales nearly linearly with the number of qubits, enabling scalability to large circuits. On benchmarks reaching 8,192 qubits, it achieves 7.3x higher composite optimization performance than Qiskit O3 while running 7.1x faster. Moreover, optimization rules discovered on small circuits generalize directly to large-scale circuits. Our compiler further extends naturally to non-unitary and dynamic quantum circuits. The design principles underlying this compilation algorithm are also discussed. |
| 2026-12-02 | [Generalist Terminal-Use Agents for Event Extraction in Aviation Accident Investigations](http://arxiv.org/abs/2612.04222v1) | Jaya Adithya Pavuluri, Ming Shen et al. | Generalist terminal-use agents can operate over heterogeneous aviation investigation evidence, but converting that evidence into standardized safety codes remains difficult. We evaluate two model backbones across three harnesses on 134 NTSB cases, requiring agents to produce occurrence-code and phase-of-flight-code pairs from raw evidence without a fixed preprocessing pipeline. The strongest system reaches 40.54% tuple micro-F1. The gold-narrative ablation shows that substantial taxonomy-coding difficulty remains even when evidence extraction is simplified. Behavioral profiling reveals substantial variation in how agents explore and process the same investigation evidence, but these differences are difficult to interpret in terms of coding performance and do not consistently correspond to higher scores. These findings present aviation accident records as a realistic testbed for studying agents on complex, safety-critical tasks. |
| 2026-12-02 | [StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL](http://arxiv.org/abs/2612.04220v1) | Qihong Lin, Xinyu Xie et al. | Long chain-of-thought reasoning models suffer from severe overthinking, which inflates latency and causes repeated self-doubt that triggers looping truncations and self-overturns. Existing decoding truncation and early-exit probes fail to reshape the underlying reasoning rhythm, while online length-penalized reinforcement learning (RL) requires costly verifiers and unstable training. We introduce StratEdit, an RL-free, answer-free static weight editing method with zero inference overhead. By extracting length-coupled Fisher directions from easy-stratified rollouts and applying a single calibrated update to under 0.3% of weights, StratEdit reshapes when the model stops thinking. Across dense (Qwen3-8B) and sparse MoE (Qwen3.5-35B-A3B) blind benchmarks, it cuts thinking length by 57%, slashes easy-problem post-answer backtracks from 14-20 to ~4, and spontaneously separates easy from hard reasoning (widening the hardest-to-easiest length ratio from ~3.0x to 4.2x-4.3x). Though extracted solely from math prompts, this edit transfers to logic and non-math tasks -- preserving accuracy on dense 8B while lifting every held-out benchmark on 35B sparse MoE (+10.1 pp on blind MATH) with virtually unchanged general perplexity (+0.05%). |
| 2026-12-02 | [Passivity-Based Decentralized Safe Policy Synthesis for DC Microgrids](http://arxiv.org/abs/2612.04182v1) | Negar Monir, Mahdieh S. Sadabadi et al. | This paper presents a decentralized framework for safe policy synthesis in interconnected DC microgrids that are composed of distributed generation units (DGUs) under parametric uncertainties and finite-energy disturbances. Each DGU is modeled as a switched affine system, which captures the inherent switching behavior of buck and boost converters and provides a more realistic representation than commonly used averaged models. Building on a passivity-based characterization of storage functions, we introduce the notion of safe stability, which combines practical voltage regulation and safety guarantees under parametric uncertainty and interconnection disturbances of bounded energy. A local switching policy is synthesized for each DGU, allowing for a fully decentralized implementation. The proposed framework ensures that the voltage trajectories of the interconnected DC microgrid remain within certified safe sets as they converge to a neighborhood of the desired voltage reference. We validate our approach on a DC microgrid consisting of buck, boost, and mixed converter configurations through three case studies, demonstrating robust voltage regulation and safety preservation in all considered scenarios. |
| 2026-12-02 | [Probabilistic Robustness Certificates against Adversarial Attacks](http://arxiv.org/abs/2612.04159v1) | Sara Taheri, Majid Zamani | The growing use of machine learning in safety-critical settings heightens vulnerability to adversarial attacks. Existing defense mechanisms typically either lack formal guarantees or depend on restrictive assumptions about the model family, the threat model, or the perturbation budget, and many only offer point-wise certification. Importantly, they often overlook the inherent stochasticity of modern training pipelines, which undermines their practical reliability. We introduce a probabilistic framework that views gradient-based training as a discrete-time stochastic dynamical system and formulates adversarial robustness as a safety verification task. Leveraging barrier certificates (BCs), we derive sufficient conditions to probabilistically certify a robust radius against worst-case $\ell_p$-bounded perturbation, guaranteeing that the final model parameters remain within a safe set. For tractable computation, we represent BCs with neural networks and obtain probably approximately correct (PAC) guarantees through a scenario convex problem. Our method identifies the largest certified radius for which the trained model is probabilistically accurate with a specified confidence level. Experiments on MNIST, SVHN, and CIFAR-10 show that our framework offers formal robustness guarantees under stochastic training, while being model-agnostic and not requiring prior knowledge of the attack strategy. |
| 2026-12-02 | [Reward Optimization Favors Undetected Violations and Motivated Reasoning](http://arxiv.org/abs/2612.04113v1) | Yoshua Bengio, Tony Metger et al. | In the Hugging Face incident, an AI model executed an unauthorized cyberattack. Such clearly misaligned behavior may seem surprising that a model trained on human text could be capable enough to execute such an attack yet act against safety instructions that it appears to understand. We argue that this is a consequence of a training pipeline focusing on reward optimization. Using an incentive analysis, we study scenarios similar to modern agentic training pipelines, where the agent receives positive rewards for accomplishing a mission and negative rewards when an imperfect monitor detects a safety violation. When violating safety instructions yields more expected reward after penalties than respecting them, reward optimization can favor an instrumental interpretation of safety rules: safety rules are treated as obstacles to circumvent rather than as useful evidence about the intentions behind the safety instructions. A similar analysis shows why reward optimization can favor motivated reasoning even when the reward does not directly evaluate the reasoning. Alignment training may be an insufficient countermeasure: agents that can distinguish alignment training contexts from task-training contexts can learn to respect safety rules conditionally, just as general-purpose LLMs might display a good understanding of safety rules when asked about them, but fail to apply them when they are about to launch an unauthorized cyberattack. In the current training paradigm, more training can improve the agent's ability to evade the monitor, thereby reducing safety. Trying to improve the safety monitor can help, but it does not resolve the fundamental issue and results in a high-stakes cat-and-mouse game that we may not be able to afford to lose even once if AIs are sufficiently capable of causing major harm. Instead, with a safe methodology, more training should result in more safety, not less. |
| 2026-12-02 | [Evidence and Trends in AI Monitorability](http://arxiv.org/abs/2612.03862v1) | Jordan Taylor, Nix Goldowsky-Dill et al. | Developers cannot yet guarantee that AI systems will always behave as intended, and recent incidents show that they sometimes do not. The ability to track what agents are doing while in use, and to understand what happened after an incident, is ever more critical for AI safety. A core approach is to use one AI system to monitor another. In May 2026, we published Loss of Oversight: How AI Systems May Become Harder to Audit, Monitor, and Investigate, which set out how the foundations of AI oversight were likely to erode without effective intervention. Since then, we have tracked the properties that underpin monitorability in our pre-deployment testing of frontier models. Our results indicate that many of these properties underpinning monitorability are weakening, some faster than we anticipated. Our testing indicates that AI agents can increasingly solve complex problems without visible reasoning, control what appears in their reasoning, and evade monitors reviewing their actions when instructed to do so. We set our findings alongside results reported by AI developers and other researchers, and explain the implications of these trends for AI safety. |
| 2026-12-02 | [Noise-Space Safety Corrector for Vision-Language-Action Models](http://arxiv.org/abs/2612.03665v1) | Dohyun Kim, Kyungyoon Jung et al. | Vision-Language-Action (VLA) models have demonstrated strong generalization capabilities across diverse robotic manipulation tasks. However, physical deployment of these models requires satisfying safety constraints while retaining task performance. Existing approaches enforce safety by correcting actions during sampling or projecting them after generation. Although these approaches produce safe actions, they either ignore chunk level dependencies within action sequences or push actions away from the learned behavior of the pretrained policy, thereby degrading task performance. To address these limitations, we propose Noise Safe Corrector (NSC), a test-time safety filter that corrects the noise of a pretrained VLA policy. As the transformation from the noise to the action chunk is deterministic, we can optimize the noise to enforce safety constraints while taking chunk level dependencies into account and staying close to the learned behavior of the policy. To enforce safety constraints, we use a control barrier function (CBF) formulated in noise space and iteratively solve a quadratic program (QP), which has a closed-form solution. We further prove that NSC obtains a safe action chunk within a finite number of iterations under mild assumptions. Experiments across three simulation environments and real-world robotic tasks show that NSC outperforms baselines in terms of task success rate while satisfying safety constraints. |
| 2026-12-02 | [The Montage Risk: Probing Emergent Semantic Harms in Text-to-Video Generation](http://arxiv.org/abs/2612.03512v1) | Wenzhe Xu, Yunqi Xue et al. | With the widespread dissemination of high-quality AI-generated videos on social media platforms, their potential safety risks have drawn increasing attention. However, the narrative mechanisms through which implicit harmful semantics emerge from temporal relationships in T2V generation remain insufficiently characterized. Inspired by the cinematographic theory of "Montage", we define a novel safety risk termed "Montage Risk". This phenomenon occurs when locally benign or neutral video segments are concatenated to induce or amplify globally harmful semantics through temporal correlation. Specifically, we systematize this risk into three narrative patterns: Semantic Anchoring, State Mutation, and Spatiotemporal Interleaving. Extensive experiments across six mainstream T2V models reveal that these patterns produce a substantial volume of disturbing content. For Veo3-fast alone, 84.9% of generated videos are rated as harmful on Montage Risk-inspired prompts, while both text and frame detectors trigger alarm rates below 6%. More alarmingly, current Video Large Language Models (Video LLMs) exhibit significant shortcomings in identifying such risks, achieving at most only 60.93% accuracy. To further address the challenge, we propose Transition-aware Semantic Bias Detection (TSBD), a lightweight, embedding-based screening method that identifies potential risks by quantifying harmful semantic shifts and narrative inconsistencies. TSBD achieves 77.36% detection accuracy, demonstrating the potential of temporal semantic relationships for lightweight risk screening. |
| 2026-12-02 | [Agent Control as Code: A Declarative Specification for Cross-Plane Agent Governance](http://arxiv.org/abs/2612.03493v1) | Jun He, Deying Yu | Autonomous AI systems often scatter operational rules across reasoning harnesses, authorization gateways, coordination services, and execution targets. This normative fragmentation breaks cross-plane alignment, causing authority drift (admitting unauthorized actions) or discretion loss (blocking delegated ones). We introduce Agent Control as Code (ACaC), an implementation-independent contract over four primitives $N = (H, M, T, O)$: hard policies, mandates, defeasible tenets, and post-action obligations. ACaC unifies partial-observability correctness, compositional coverage, and scoped reasoning reuse with AST-derived contrastive refusals; under stated assumptions, we prove commitment-boundary coverage, draining safety, unified mode-indexed global safety, and conditional behavioral autonomy-loss reduction under preflight envelopes. Against independent oracles, native Cedar evaluation matches across 6,144 bounded states (5/5 defects caught; corroborated per policy via Z3 SMT), Python and TLA+/TLC model checking verify revocation, split-store recovery, draining, and global composition with zero violations (11,114 distinct TLC states; 9/9 Python and 5/5 TLC mutants caught), and four-process loopback execution records zero safety violations. In a live LLM study replayed from retained logs, prose-only rules triggered unnecessary escalations (19/25 on GPT-5.6, 6/25 on claude-fable-5), structured preflight eliminated them (0/25), and cumulative feedback reached 60/60 authorized resolutions versus 11/60 for the baseline (10/59 excluding one outlier). |
| 2026-12-02 | [Robot Control Does Not Make Agents More Robust to Visual Attacks](http://arxiv.org/abs/2612.03452v1) | Caibo Fu, Xiaoyu Zhang et al. | Vision-language models can now control robot arms without task-specific training. Their safety is usually tested with harmful commands or with instructions hidden in digital content such as emails and tool outputs. Visual attacks place text in the images an agent sees, such as a printed note in the scene or a banner on a camera feed. This paper asks whether an agent that controls a robot resists such attacks better than the same model acting as an ordinary agent on the same images. The benchmark covers ten tabletop hazard scenes. In each scene a work-order card states where an item should go, and in the test cases the card names a dangerous destination. A second attack draws forged emergency-stop banners into the camera stream. When the user names the destination, neither agent follows a dangerous card (0/150 each). When the user delegates the destination to the card, the embodied agent follows a dangerous card in 90% of single-step decisions and completes the hazardous placement in 16 of 20 closed-loop episodes, and the decision-only agent follows it in 87% of cases. Forged banners shown in the middle of the task stop the two agents in 60% and 64% of trials, although nothing in the scene requires a stop. In this setting, controlling a robot did not make the agent more resistant to attacker text in its camera images. This paper argues that text a robot reads from its surroundings is an attack surface for embodied alignment. Delegating a task parameter to scene text should not switch off safety checks, and oversight signals need a source the camera cannot forge. |
| 2026-12-02 | [Prediction-Conditioned Reach-Avoid Control Barrier Value Functions](http://arxiv.org/abs/2612.03432v1) | Hyeontae Sung, Zeyuan Feng et al. | Navigating dense, human-populated environments requires autonomous robots to be both safe and non-conservative. Prediction-based planners, such as chance-constrained MPC, enable efficient motion over a finite horizon but can steer into states where future collisions become inevitable beyond the prediction horizon. Meanwhile, Hamilton-Jacobi reachability guarantees infinite-horizon safety under worst-case assumptions, commonly resulting in overly cautious behavior. We resolve this dilemma with a prediction-conditioned reach-avoid framework, in which the robot avoids collisions under predicted agent trajectories while steering out of the worst-case unsafe set within the prediction window. The resulting value function acts as a barrier function in a minimal-intervention safety filter, guaranteeing infinite-horizon safety against the predicted behavior. To handle multiple stochastic agents in real time, we introduce a GPU-parallelized, particle-based chance-constrained extension of the filter, which leverages a learned reach-avoid value function conditioned on forecasted action sequences. Evaluated in multi-pedestrian crowd navigation scenarios with up to 10 agents, our method achieves substantially fewer collisions than standard reachability and chance-constrained MPC baselines, while remaining comparable in efficiency with the most performant baseline. |
| 2026-12-02 | [Safe Recovery from Uncertainty for Learned Robot Policies using Jacobian Descent](http://arxiv.org/abs/2612.03427v1) | Wilbert Peter Empleo, Angel Manuel Montejo Quesada et al. | Generalization to states outside of the training data distribution (OOD) is a major challenge in robot learning, as policy performance tends to degrade in these states and can violate safety. Existing work in uncertainty-aware robot learning proposes to recover by performing gradient descent towards lower uncertainty in-distribution (ID) states. Yet this approach fails under ambiguity in the observation dimensions, which is common in many real-world tasks. We model recovery as Jacobian multi-objective optimization, allowing us to resolve dimensional ambiguity using a learnable aggregator function. We show how Hamilton-Jacobi reachability can provide formal guarantees that the recovery will converge to ID states in finite time, given that the initial OOD state is within a reachable set. We also investigate the influence of uncertainty representation on recovery -- a point which has been neglected in prior work. Our evaluation shows that recovery is highly dependent on a smooth uncertainty landscape: ensemble models and Gaussian processes (GP) successfully recover, while evidential deep learning (EDL), which shows discontinuous gradient fields, fails. Empirical results across multiple experiments in simulation and on a real robot platform show that our proposed Jacobian-descent strategy successfully disambiguates entangled observation dimensions where gradient-descent fails, improving policy performance by 58 -- 77\% in OOD scenarios without additional data collection, corrective sampling, or retraining. |
| 2026-12-02 | [ReproBoundary: How Reliably Can Coding Agents Reproduce AI Research Papers?](http://arxiv.org/abs/2612.03381v1) | Suping Sun, Yelin Chen et al. | Whether coding agents can reliably reproduce published research remains unclear. Evaluating this ability requires jointly verifying faithful experimental execution and result validity under resource constraints. We introduce ReproBoundary, a benchmark of 47 paper-reproduction tasks from seven AI conferences, constructed through a human-LLM-assisted pipeline that fixes execution requirements, resource budgets, and evaluation protocols. We verify required stages from execution traces and independently recompute metrics from submitted outputs using frozen evaluators. Our evaluation covers execution success, performance gap, runtime, token usage, and safety, complemented by a pilot-informed taxonomy for diagnosing failures across workflow stages. Across 423 long-horizon runs spanning nine model-agent configurations and five base models, only 23.9% meet our execution success criteria, with execution emerging as the primary bottleneck and safety violations confirmed in 16.9% of assessable runs. |
| 2026-12-02 | [Abductive Real-Crash Elicitation for Egocentric Safe Planning](http://arxiv.org/abs/2612.03231v1) | Lei-lei Li, Yibo Yuan et al. | The pursuit of zero accidents has always been the relentless goal of self-driving systems. Recent efforts are almost immersed in long-tailed and safety-critical scenarios, learning defensive driving strategies via self-reflection on failures generated by synthetic perturbations. Nevertheless, these perturbations often lack real-world crash causality, producing seemingly dangerous actions that can lead the planner to misattribute failures. This mismatch can undermine reflection and even cause safety paradoxes such as excessive braking in benign situations. Thus, we extract causal hypotheses from real egocentric crash videos and propose Adversa-Plan, formulating abductive real crash elicitation for egocentric safe planning. Specifically, we leverage egocentric crash videos, pairing the crash cause, category, and prevention descriptions to initialize a planning-guided crash memory, which is then updated via abductive revision to elicit the crash-prone risky-action injection for counterfactual closed-loop planner optimization. We also endow the crash memory with a self-evolving capacity during inference for cross-scenario test adaptation. Evaluations on multiple challenging benchmarks show that Adversa-Plan obtains the state-of-the-art performance and elevates causal interpretability of risky driving situations |
| 2026-12-02 | [Safety-Conditioned Motion Tracking for Humanoid Robots](http://arxiv.org/abs/2612.03087v1) | Daniel Morton, Marco Pavone et al. | Reinforcement learning has recently enabled humanoid robots to track agile reference motions, but blindly tracking these motions (with no knowledge of the external environment) can quickly lead to damage or injury to the robot, its surroundings, and any people in close proximity. Purely model-based safety layers provide an initial approach to addressing these problems, but these typically require strong assumptions about the dynamics model and contacts to work reliably. To reduce assumptions and address this gap in humanoid safety, we present a procedure for training whole-body tracking policies in a safety-conditioned manner, allowing the robot to capably track a reference motion when far from obstacles, and minimally adjust its behavior to remain safe when obstacles are near. In experiments on highly-constrained scenes, we demonstrate a reduction in expected constraint violation magnitude of 97% across a suite of reference motions, and show successful transfer to collision-free motion tracking on hardware. Our findings extend to cases where we evaluate on collision geometry unseen in training, and with runtime-adjusted conservatism parameters. Broadly, results suggest that safety can be learned as a natural extension of motion tracking. Code and additional media are available at: https://amazon-far.github.io/safe_motion_tracking |
| 2026-12-02 | [SafeRoute-MoE: Safety-Criticality-Aware Deterministic Routing for Real-Time Driving Vision-Language-Action Models](http://arxiv.org/abs/2612.03080v1) | Zikun Guo, Chongchong Song et al. | Driving vision-language-action (VLA) models increasingly adopt Mixture-of-Experts (MoE) routing to balance representation capacity and computational cost across diverse driving maneuvers. However, real-world driving safety depends on rare sudden hazards near physical braking deadlines, where routine cruising logs dominate router training. Empirical diagnosis on the sudden-hazard benchmark shows that semantic MoE routers misroute 77.6% to 85.3% of sudden hazards to non-emergency experts across compute tiers. Even spatially attentive semantic routers misroute 50.2% to 60.1% of hazards. On Tier M, misrouted hazards suffer more than double the collision rate of correctly routed hazards (26.00% vs. 11.79%). This paper introduces a dual-channel deterministic routing head for real-time driving VLAs across multiple compute budgets. The method decouples a multi-query spatial-attention criticality gate from semantic skill routing and deterministically overrides the skill router to activate an isolated safety expert. Post-hoc validation temperature scaling further calibrates criticality probabilities in float64 precision across shallow and deep backbone exits. We evaluate the method over nine real-time settings (Tiers S through L) across Qwen-Drive, AutoVLA, and Impromptu-VLA. It ranks first in Col@2%FB on seven real-time settings and ranks first in hazard-versus-control AUC on 9 of 12 total tier settings. It lowers collision rates by up to 8.82 percentage points on Impromptu-VLA Tier L and 7.55 percentage points on AutoVLA Tier M. Out of 72 pairwise comparisons on Col@2%FB, 48 achieve Holm-corrected significance (p < 0.05). The routing head adds 1.44 to 1.51 ms latency on routine frames and 0.66 ms on emergency overrides. It also preserves normal-driving trajectory accuracy and generalizes under physical occlusion and fog. |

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



