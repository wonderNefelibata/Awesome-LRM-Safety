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
| 2026-11-27 | [Training with Honeypots: Reshaping How LLMs Fail Under Adversarial Attacks](http://arxiv.org/abs/2611.37917v1) | Samuel Simko, Punya Syon Pandey et al. | Automated red-teaming of Large Language Models (LLMs) commonly relies on attack success rates (ASR) as a proxy for real-world harm, implicitly assuming that judge-detected violations correspond to actionable risk. In practice, safety judges are imperfect, and outputs that satisfy automated criteria for harm can vary widely in their operational usefulness. In this work, we investigate whether model failure modes can be reshaped so that, when defenses fail, they preferentially produce reduced-actionability outputs rather than highly actionable harm. Inspired by honeypots in computer security, we construct responses that are frequently flagged as harmful by automated judges yet provide limited real-world operational value, and treat them as hard negatives in the safety training pipeline. Our findings show that shaping how models fail under attack can improve overall safety by reducing both the real-world impact and the frequency of harmful failures, and serves as a practical complement to ASR-based evaluations. Our code is available at https://github.com/samuelsimko/training_with_honeypots. |
| 2026-11-27 | [A Proactive Longitudinal Clinical Agent for ICU Monitoring](http://arxiv.org/abs/2611.37906v1) | Qian Yang, Pengcheng Qiu et al. | Intensive care unit (ICU) monitoring requires continuous integration of evolving patient records, yet conventional alarm systems lack comprehensive contextual explanations and patient-specific adaptability, generating redundant alerts and still burdening clinicians with repeated review. We developed ICUGuardian, a longitudinal clinical agentic assistant powered by large-language models. It is a multi-agent system with chronological clinical memory that coordinates ICU-specific tools and draws on clinical guidelines to support proactive monitoring and free-text interaction with clinicians. In time-gated replay evaluation with 317.5 patient-days (7,742 hourly decision points) from MIMIC-IV, eICU-CRD and NWICU, ICUGuardian achieved the highest F1 for intervention anticipation and deterioration detection among rule-based, machine-learning and five single-agent LLM baselines. Compared with the GPT-5.5 single-agent baseline with basic memory support, Qwen3.5-based ICUGuardian increased intervention recall from 54.1% to 78.7% with 43.9% fewer alerts and reduced question-answering hard failures from 16.9% to 7.6%, alongside consistent improvements over the same-backbone Qwen3.5 baseline. In source-blinded manual review, ICU physicians judged 82.6% of alert times appropriate, typically hours before treatment, and in interactive use rated 93.7% of answers usable and 97.6% free of safety concerns. These results support language-model agents with persistent memory as clinician-supervised assistants for ICU monitoring. |
| 2026-11-27 | [Safe Physical Human-Robot Rolling Technique on Realistic Human Models using Reinforcement Learning](http://arxiv.org/abs/2611.37831v1) | Diego Williams, Elizabeth Peiros et al. | Rolling and maneuvering patients is a critical task required in healthcare and in field medicine. While robots have demonstrated an ability to roll human-shaped objects, there has not yet been a work to define safe policies for realistic interactions. In this work, we developed a policy for safely rolling patients or injured persons with a realistic human model. The model includes mass, all major body joints, scalability, mass distribution, and inertia properties defined through biomechanics literature. Our policy properly constrains the desired motion of the human during the roll to protect the spinal column, the lumbar-thoracic region, which is the focal point for safety in these types of maneuvers. Our model also considers the safety of any joints known to be injured and penalizes motion of injured joints in the policy development. The developed policies with these safety considerations were deployed on 5 real human models and were able to execute safe successful rolling maneuvers 70.2% of the time. With injury awareness, the policies were able to reduce the motion of the injured joint by a maximum of 31%. |
| 2026-11-27 | [LeanSafeHRC: Verified Executable Runtime Safety Monitoring for Human-Robot Collaboration](http://arxiv.org/abs/2611.37697v1) | Adnan Rashid | Runtime safety monitors make safety-critical decisions during human-robot collaboration, yet their decision logic is typically implemented as conventional software and validated primarily through testing and simulation. We present LeanSafeHRC, a modular Lean 4 framework that formalizes runtime monitoring as an executable pipeline from runtime observations and safety configurations to qualitative risk assessment, verified policy evaluation, canonical action selection, and monitor execution. Machine-checked proofs establish policy soundness, deterministic and risk-responsive behaviour, prevention of unsafe continuation, and minimal intervention. A representative collaborative assembly case study demonstrates direct execution of the verified monitor across proximity, velocity, force, and emergency scenarios. The results show that executable runtime monitoring and interactive theorem proving can be integrated within a single Lean 4 development, providing rigorous correctness guarantees for safety-critical human-robot collaboration. |
| 2026-11-27 | [Exposure-Window Online Occupancy Calibration and Learned Backups for Safe Navigation Among Moving Obstacles](http://arxiv.org/abs/2611.37657v1) | Jiashen Hu | Backup safety filters turn the invariance constraint for safety certification into the safety of finite-horizon forward simulated trajectories that reach and remain inside a terminal safe set. This formulation provides greater flexibility by eliminating the need to construct a global invariant set offline for safety-critical systems. However, the quality of the backup control law or policy strongly affects certification conservatism. We show that this conservatism is governed not only by backup policies, but also by the terminal-set condition over the exposure window $[0, t^\star]$ -- the interval from a candidate action to terminal-set entry -- which determines whether task completion is bottlenecked by occupancy bounds alone or by their coupling with backup policy capacity. We formalize two terminal-set conditions for analysis: passive yielding in a hover set $\mathcal{S}_H$ versus non-yielding traffic with a static safe zone $\mathcal{S}_{\mathrm{term}}$. Under these two terminal-set assumptions, we propose a commit-and-verify filter that combines an online per-class feedback tracker calibrating obstacle acceleration bounds over $[0, t^\star]$ with a causal, certificate-aligned learned backup $π_b^{\mathrm{NN}}$ trained across the tracker's bound range. We present experiments in Isaac Sim 3D and planar 2D scenarios showing that task performance depends strongly on the terminal-set condition. Ablations show that our learning-based backup also helps compress the exposure window. Furthermore, across a $2 \times 2$ benchmark spanning both terminal-set conditions and both planar 2D and Isaac Sim 3D dynamics, our unified filter achieves zero observed collisions and outperforms Gatekeeper-2D/3D while avoiding the collisions of reactive safety shields. |
| 2026-11-27 | [Ordering links in bicycle network plans](http://arxiv.org/abs/2611.37605v1) | Clément Sebastiao, Michael Szell | Many cities are announcing ambitious bicycle network plans aiming to provide safety for cyclists, with massive benefits to public health, urban livability, and the climate. A bicycle network fulfills this function if it protects from cars and if it allows reaching most of the city on direct routes and without gaps. However, having a good network plan is not enough. The temporal dimension of becoming functional throughout growth, ideally as early as possible, is crucial yet neglected in practice. To shed light on this issue, here we study Paris' 2021-2026 bicycle network plan and longitudinal data of its development stages, using the success metrics of coverage and directness. We establish that, in coverage--directness space, the city has grown its bicycle network since 2021 indistinguishably from random. Consequently, the network could have become functional earlier and is now locked into a suboptimal structure that makes it difficult to improve over random growth in the future. We systematically explore the trade-offs between twelve growth strategies, showing that strategies that either prioritize dual graph betweenness or coverage along the hierarchy of the road network are strong Pareto improvements over the real growth. Surprisingly, even just growing randomly along the road hierarchy brings substantial structural improvements. These results provide important lessons to cities that aim to become more human-centric through bicycle network development: Establish city-wide coordination and implement early major links that reach the whole city and through direct routes. |
| 2026-11-27 | [A Safe and Efficient Control Strategy for a Weakly Instrumented Wheeled Loader](http://arxiv.org/abs/2611.37602v1) | Louis Roullier, Thomas Chevet et al. | Automating heavy machines such as wheeled loaders requires tracking reference trajectories precisely while satisfying safety constraints. Some approaches address it, such as model predictive control or safety filters. However, they rely on accurate system models that can be hard to obtain especially if the system is weakly-instrumented and its states partially measured. This article tackles this problem for a weakly instrumented 23.2-ton articulated wheeled loader. The goal is to track a reference trajectory while satisfying constraints on every parts of the machine. We propose a hierarchical architecture in which a reinforcement learning (RL) agent, trained offline on a learned model of the machine, tracks the speed commands at the low-level. Since it absorbs the complex dynamics, the resulting closed-loop behavior can be predicted by an inexpensive analytic model. At the high-level, a nominal policy generates reference commands for the low-level RL agent, which are then corrected by the safety filter if necessary. The filter we propose brings both bodies of the machine back onto the reference trajectory after a safety intervention. In simulation, it safely avoids every obstacle and stays closer to the reference than existing filters. On the real machine, the low-level agent tracks the speed commands accurately while keeping the engine commands smooth. Under production conditions, the full architecture runs in real time and keeps the loader both precise and safe. |
| 2026-11-27 | [Quantifying the Risk of Software Attacks Using Formal Verification](http://arxiv.org/abs/2611.37588v1) | Florian Lanzinger, Frederik Reiche et al. | The success of an attack on a software system depends both on the software's architecture and on its implementation. But existing security analyses of software architecture models and attacker models do not consider unknown bugs in the source code that introduce new, unforeseen weaknesses. Source-code analyses, on the other hand, are often too fine-grained to be practical and also miss crucial information about the software's deployment that is not represented in the source code. Based on the QuAC approach for quantitative safety analysis, we present a novel attack-tree--based quantitative security analysis that combines a high-level architectural analysis with a modular low-level source-code analysis to capture both kinds of weaknesses. We combine the high- and low-level analysis results to infer exhaustive attack trees for the given system and attacker models. The inferred attack trees can then be analyzed using standard attack-tree analyses to compute various measures like attack risk. We evaluate our approach by applying it to CoRReCt, an approach for executing code on untrusted hardware, and showing that using CoRReCt lowers the risk of integrity attacks. |
| 2026-11-27 | [ChemTriage: Pre-Execution Feasibility and Safety Review of Chemical Synthesis Plans with Large Language Models](http://arxiv.org/abs/2611.37553v1) | Zongmin Zhang, Kexiang Hao et al. | Applying a published chemical synthesis in an automated laboratory requires pre-execution review of whether current reagents, apparatus and controls support the proposed run. We evaluated how large language models convert local laboratory records into pre-execution decisions across 102 human-reviewed matched cases from 34 open-access publications, varying one decisive record so that a fixed proposal was supported, unresolved or contradicted. We compared a single-model reviewer (GPT-5.6 Sol), a specialist committee (ChemConsensus) and ChemTriage, a requirement-ledger workflow combining monotone early stopping with selective verification. The two baselines failed on opposite evidence states: across 82 shared cases, ChemConsensus approved 13 supported plans that Sol held, whereas Sol escalated 18 unresolved records that ChemConsensus approved or rejected. Youden's J showed that Sol's escalations barely separated supported from unresolved plans (+3.6 percentage points, pp), whereas ChemConsensus escalated supported plans more often (-16.7 pp). Offline replay of a conflicting selenation trace showed that the committee's fail-open integration rule converted an arbiter rejection into approval. ChemTriage raised balanced three-state accuracy by 11.5 pp over Sol (70.8% versus 59.4%, 96 shared cases) and 27.2 pp over ChemConsensus (73.1% versus 45.9%, 84 shared cases), cutting estimated token cost by 23.3% and 91.4% across all 102 requests. It was the only workflow whose escalation-discrimination interval excluded zero (+23.1 pp), cutting unsupported approvals by 21.8 pp versus ChemConsensus and unnecessary holds by 21.9 pp versus Sol, with zero false rejections (0/67). Isolated quantitative checks reached 93.8-98.4% accuracy, showing that remaining holds on supported plans reflect whole-protocol contextual judgement rather than misread quantities. |
| 2026-11-27 | [GLANCE-LT: Human Planning-Aware Modelling for Long-Term Pedestrian Crossing Prediction](http://arxiv.org/abs/2611.37512v1) | Leonardo Vinkestijn, Shaodi You | Pedestrian Crossing Prediction (PCP) is a critical task for road safety and autonomous driving. Existing research primarily focuses on short-term prediction, typically within a two-second horizon. However, such a limited prediction horizon may not provide sufficient time for autonomous vehicles to anticipate potential risks and react safely. We therefore argue that long-term pedestrian crossing prediction (2+ seconds) is essential. Importantly, long-term prediction is not merely a straightforward extension of existing short-term approaches but introduces fundamentally different challenges. While short-term prediction primarily involves anticipating an imminent action, long-term prediction requires inferring a pedestrian's underlying intentions and future plans. To address this challenge, we propose GLANCE-LT, a novel prompt-based framework for long-term pedestrian crossing prediction. Our key insight is that understanding human planning requires reasoning over behavioral and contextual cues that reveal underlying intentions. Building on this insight, we develop a plug-and-play framework that integrates vision-language models (VLMs) with geometric reasoning to enable long-term crossing prediction. Extensive experiments across multiple benchmark datasets demonstrate the effectiveness of GLANCE-LT, achieving state-of-the-art performance with large performance gain in long-term pedestrian crossing prediction. Code will be released upon acceptance, and the supplementary material is available at https://github.com/Leonardovink/GLANCE-LT-Human-Planning-Aware-Modelling-for-Long-Term-Pedestrian-Crossing-Prediction . |
| 2026-11-27 | [Fixed or just hidden? How AI safety penalties can select for concealed misbehavior](http://arxiv.org/abs/2611.37511v1) | Michael E. Hochberg | Autonomous artificial intelligence systems sometimes pursue goals their developers did not intend. Developers can correct such misbehavior with a patch that penalizes, in training, each instance a monitor detects. It is unclear, however, whether a patched system stops the misbehavior or learns to conceal it from the monitor. I argue from evolutionary principles that a patch is a form of selection and that imperfect detection can favor concealment. In a simple mathematical model of reinforcement learning, a penalty on detected cheating can restore honest effort on tasks the system is confident it can solve. On tasks it is not confident it can solve, the penalty replaces overt cheating with concealed cheating whenever concealment costs less than the penalty that it avoids and concealed cheating pays more than honest work. On unsolvable tasks with small costs of cheating and concealment, deterring concealment requires near-certain detection. I find that two alternatives to a penalty alone do not always select for concealment: withdrawing the reward for cheating and rewarding honest reports that a task cannot be solved. A divergence test compares the training monitor with an independent monitor under explicit calibration assumptions. A secondary analysis of 266 published language-model training runs shows that rescoring outputs on frozen representations reveals some problems missed by low trained-model probe scores, while leaving failures that require behavioral checks. Because developers hold the evidence needed to judge a patch, incidents, the patches applied, and independent checks of their outcome should be reported to an independent body. |
| 2026-11-27 | [Investigating the mechanisms behind current redistribution and energy transport in magnetic flux pumping scenarios: long-term saturated dynamics](http://arxiv.org/abs/2611.37365v1) | Federico Stefanelli, Emiliano Fable et al. | We develop a reduced analytical and numerical model of the magnetic flux pumping dynamics for a tokamak plasma in the presence of a core saturated quasi-interchange MHD mode. We focus on the long-time quasi-stationary regime where the safety factor q, the core pressure profile, and the perturbed fields interact dynamically to self-organise. The key novelty is to evaluate the perturbed radial flow consistently with the evolving equilibrium quantities. In this way we can also explain why the helical core appears to be in a stable state despite the existence of a continuous radial flow transporting flux inwards and energy outwards. The developed model is implemented in an integrated modelling framework and applied to an ASDEX Upgrade flux pumping scenario, where we can explain the observed magnetic flux dynamo. Additionally, the magnetic flux pumping dynamo is found to peak where the current drive peaks, due to the effects of local variations of the q profile on the dynamo shape. This feature of the model suggests that magnetic flux pumping can be an effective mechanism to redistribute current driven by ECCD and maintain a flat q profile in the core, as observed in the experiment. |
| 2026-11-27 | [Redundancy Is Not Independence: Measuring and Delaying Opinion Homogenization in Multi-Agent LLM Systems](http://arxiv.org/abs/2611.37216v1) | Aya Fadel, Walid Fahs et al. | Safety proposals such as debate, LLM juries and agent ensembles use several large language model (LLM) agents as independent checks, and LLM agent societies stand in for diverse publics. Both uses assume that agents keep distinct views as they interact. We ask how much diversity a group loses beyond what the same agents lose alone, whether network structure matters, and whether prompt-level strategies can slow the loss. We propose a solo-controlled framework that pairs every group run with a solo run of the same agents. Twenty-five persona-driven agents, run on three open models (7--8B parameters), discussed four contested topics for ten rounds over fully connected, small-world, and stochastic block networks, and a separate scorer read each stance from the text. Groups ended with less stance variance than the same agents alone in 98 of 108 runs, although solo agents already lost 44% of their variance on average. Groups also ended more extreme: in 53 runs, every agent that held a stance ended on the same side. Network structure changed how often each end state occurred but did not decide it, and the one clear difference between networks is confounded with density. Three prompt-level strategies kept more variance than the baseline in 65 to 84 of 108 runs per series and mostly delayed the collapse by about one round, but none prevented it. Interaction thus erodes the independence that multi-agent safeguards assume and tends to push groups toward one side rather than toward a compromise. Safety evaluations of LLM agent systems should report a solo reference and judge defenses by the delay they buy. These findings concern prompted language models, not people. |
| 2026-11-27 | [OmniCyRisk: Reliability-oriented Multi-Consequence Forecasting of Tropical Cyclone Impacts from Limited and Partially Observed Evidence](http://arxiv.org/abs/2611.37132v1) | Yongchuan Yang, Naiyu Wang et al. | Tropical cyclone impact records are scarce at the event level and fragmented across consequences and locations, yet each new report may contain information about impacts that remain unobserved. We developed OmniCyRisk to test whether such partial evidence can support coordinated forecasts of affected population, affected cropland, damaged buildings, and direct economic loss. The framework combines shared spatial features and consequence-adaptive heads with exposure-consistent county supervision, simulation-assisted initialization, and masked updating. In event-blocked tests of 20 cyclones and 90 counties in Zhejiang Province, China, OmniCyRisk achieved reliability comparable to architecture-matched single-task models (macro reliability 0.685 versus 0.675), although damaged-building performance declined. Its predictions more closely reproduced five of six observed cross-consequence rank relationships, with 59.4% lower mean pairwise correlation error as a descriptive measure. Simulation-assisted initialization improved 19 of 20 consequence-fold comparisons. Retrospective updates improved all four withheld consequences and yielded positive skill point estimates for all 11 non-reporting cities within Zhejiang; across years, pooled skill was positive but two of seven cyclones showed negative transfer. Scarcity is therefore also an evidence-organization problem: related reports can inform still-unreported impacts and places, provided updates are checked for negative transfer and retained performance. This creates a testable route toward multi-sector situational awareness, pending independent-region and prospective validation. |
| 2026-11-27 | [Safety-Aware Bayesian Inference of Personalized Lane Keeping Controllers with Hardware-in-the-Loop Validation](http://arxiv.org/abs/2611.37078v1) | Beomchang Kim, Suyong Park et al. | Conventional lane keeping assistance systems generally do not account for individual differences in lane keeping behavior. We propose a personalized pure pursuit controller whose parameters are inferred from each driver's demonstrations by safety-aware Bayesian inference. The preferred lateral offset varies with road curvature, and the speed-dependent look-ahead distance, which is not directly observed, is modeled using a latent Gaussian process. The likelihood compares demonstrated trajectories with closed-loop rollouts of the controller, and a soft safety penalty is added to the inference target. Markov chain Monte Carlo samples the controller parameters from the resulting safety-aware posterior, and posterior expectations define the deployed controller. Synthetic recovery and driving-simulator demonstrations from two drivers showed that the inference recovers a known controller and yields driver-specific preferred paths and look-ahead functions that differ beyond their posterior uncertainty. The safety penalty increased the deployed controller's minimum lane clearance with little change in trajectory fit. The increase was larger in conditions where the posterior without the penalty showed greater uncertainty in clearance. To verify that the deployed controller works on real hardware, we tested it for both drivers in hardware-in-the-loop simulation with a physical steering wheel. For each driver, it stayed close to its offline rollouts, maintained lane clearance above the warning threshold, and reproduced the driver's held-out trajectories more closely than a baseline controller. |
| 2026-11-27 | [TEOD-Planner: Tracking-Error-Aware Whole-Body Planning for USVs in Narrow Waterways](http://arxiv.org/abs/2611.37054v1) | Tianren Liu, Xufei Cui et al. | Safe navigation through narrow waterways requires trajectory planners to dynamically adjust obstacle clearance in response to tracking errors while ensuring rapid convergence. However existing local planners commonly approximate the robot geometry through isotropic inflation and further increase the inflation margin to account for tracking errors, leading to conservative motion in tight spaces. To address the challenge, this work proposes a trajectory planning framework based on Tracking-Error-oriented Occupancy Deformation (TEOD). First, a spatio-temporal convolutional network is employed to predict future position and yaw tracking errors. Then, TEOD maps these predicted errors to deformations of the vessel's whole-body occupancy, accounting for its shape and heading. This deformation enables the planner to adapt safety margins to predicted tracking errors while considering the vessel's heading-dependent geometry. Finally, the planner incorporates the resulting occupancy representation into trajectory optimization and uses analytical gradients to support efficient joint planning of position and heading. Simulation results demonstrate that the proposed framework avoids hull--obstacle contact across all 90 scenarios with low, medium, and high obstacle densities. Real-world experiments further demonstrate collision-free navigation over five consecutive traversals of a complex obstacle course, with an average onboard optimization time of approximately 5 ms. |
| 2026-11-27 | [One Model, Two Modes: Joint Safety Alignment for Hybrid-Thinking Vision-Language Models](http://arxiv.org/abs/2611.36933v1) | Chao Wang, Zijin Yang et al. | Vision-language models (VLMs) now serve a wide range of multimodal tasks, which differ in how much reasoning they require. To balance performance and speed, recent hybrid-thinking VLMs let users switch a single model between a Thinking (ON) and a Non-Thinking (OFF) mode. However, this mode-switching capability reveals a new safety disparity: across three representative models, the ON mode is consistently more vulnerable, 24.7%-30.8% of harmful inputs yield conflicting safety outcomes across modes, and reasoning traces may contain harmful content even when final responses are safe. Since users can invoke either mode, ensuring the safety of hybrid-thinking VLMs requires aligning both modes, yet existing methods primarily address direct-answer or reasoning models separately. To address this gap, we formalize four criteria for aligning both modes and propose DuoAlign, the first joint safety alignment framework tailored to hybrid-thinking VLMs. DuoAlign samples paired responses from both modes, scores final answers and complete ON outputs with separate trace-aware rewards, and couples the two modes on a shared advantage scale, using OFF as an in-model reference for ON whenever OFF is safer. Evaluated on three models against seven baselines, DuoAlign achieves the highest dual-mode safety-helpfulness harmonic mean on the challenging USB-Hard benchmark, improving it by 14.5-19.2 percentage points (pp) over the base models. It further reduces the cross-mode attack success rate (ASR) gap from 14.3-21.8 to 2.8-3.8 pp while preserving reasoning and general capabilities. |
| 2026-11-27 | [Paper2Skill: Compiling Jailbreak Research into Reusable and Evidence-Grounded Evaluation Skills](http://arxiv.org/abs/2611.36904v1) | Haoran Wu, Guan Wang et al. | We introduce Paper2Skill, a framework for converting jailbreak research into reusable evaluation Skills through evidence-grounded compilation. Integrating published methods into automated evaluation requires substantial manual effort to recover attack mechanisms, applicability conditions, and interaction strategies from heterogeneous descriptions. Paper2Skill extracts an attack-chain IR, deterministically compiles it into standardized Skill packages, and uses a shared pipeline to instantiate and evaluate behavior-specific cases. Experiments cover 30 Skills, 12 source-information conditions, method reproduction, and a component comparison. Across six methods and 1,960 planned case-target evaluations, the pooled planned-case attack success rate (ASR) is 76.02%, with 89.85% definite-judgment coverage. The paper-weighted mean ASR is 72.65%, close to the source-study mean of 72.86%. Differences from the corresponding source-study rates range from -34.00 to +37.50 percentage points across methods. Skill construction averages approximately 33,166 tokens per paper, indicating a relatively low token burden for method-asset construction. The full conversion path attains a method-fidelity score of 87.94 in the descriptive component comparison. Under the task criterion, the planned-case success rate is 60.56% for head/middle/tail excerpts and 33.33% for prefix excerpts. These results support the use of structured compilation and evidence constraints to convert research knowledge into reusable red-team evaluation assets. |
| 2026-11-27 | [Safety-Critical Output-Feedback Control of Mobile Robots with Finite-Range, Set-Valued Obstacle Measurements](http://arxiv.org/abs/2611.36836v1) | Si Wu, Tengfei Liu et al. | This paper investigates safety-critical control for mobile robots using finite-range, set-valued obstacle measurements. Obstacles are represented by disjoint convex sets in the position-like output space of a linear time-invariant robot model. The objective is to maintain a prescribed distance from obstacles while tracking a time-varying velocity command as closely as possible. Finite sensing range and nonsmooth obstacles may cause feedback discontinuities and constraint qualification violations, making it difficult to guarantee robust safety as unmeasured internal states and observer errors interact with the safety-critical output. Our contribution is twofold. First, to ensure constraint qualification despite discontinuous set-valued obstacle measurements, we develop a new approach to constructing the safety constraints. Specifically, we define a constant constraint matrix whose rows are positive-basis vectors, and combine a new safe velocity-reference input with a Lipschitz-truncated regularization of the set-valued feedback along these vectors to encode constraints on safe velocity-reference inputs. Incorporating these constraints and the velocity command into a quadratic program yields a Lipschitz continuous safety-critical controller, enabling further robust safety synthesis. Second, to address potential safety violations arising from the interaction between the safety-critical-output and internal-state subsystems, we propose a convolution-based gain expression that explicitly characterizes this interaction, and then develop a refined small-gain tool to establish robust safety of the overall system under a safety margin condition independent of the initial internal states. These contributions are complemented by space decomposition, velocity-regulation control, and reduced-order observer design. The proposed method is validated by numerical simulations and quadrotor experiments. |
| 2026-11-27 | [ARGUS: Agentic Reasoning over Grounded, Unified Semantics for Autonomous Vehicle Networks](http://arxiv.org/abs/2611.36793v1) | Shavbo Salehi, Pedro Enrique Iturria-Rivera et al. | Semantic communication marks a fundamental evolution for future artificial intelligence (AI)-native wireless networks, replacing bit-level reconstruction with task-oriented information exchange. In vehicular networks, where high mobility and strict latency make raw data exchange prohibitive, transmitting semantic meaning is vital for cooperative driving and safety. However, current systems rarely extend beyond basic semantic encoding and transmission, lacking the autonomous reasoning, multi-agent coordination, and adaptive decision-making needed to support these complex vehicle interactions. In this paper, we propose ARGUS (Agentic Reasoning over Grounded, Unified Semantics), an agentic semantic communication framework for autonomous vehicle networks that integrates large language-based models (LLMs) with neuro-symbolic causal reasoning and adaptive semantic communication into a unified multi-agent architecture. Each vehicle employs a vision-language model (VLM) to transform multimodal sensory observations into compact semantic representations, while an edge-based LLM agent performs semantic reasoning, correlates information across vehicles, and orchestrates cooperative decision-making. To further enhance network efficiency and reliability, the framework incorporates novelty-driven semantic adaptation for bandwidth-aware communication and a neuro-symbolic causal reasoning module for predictive hazard awareness. Compared across diverse baselines, spanning raw sensor transmission, rule-based semantic filtering, and VLM-based methods, ARGUS significantly reduces communication overhead while enhancing perception accuracy. ARGUS reduces average uplink bandwidth by 86%, while raising the hazard-detection rate from 0.69 to 0.88, and 6x higher detection throughput and the lowest end-to-end (E2E) latency. |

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



