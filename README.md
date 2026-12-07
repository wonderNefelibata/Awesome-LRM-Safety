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
| 2026-12-04 | [Learning Stunt Driving for Safe Autonomous Agile Maneuvers](http://arxiv.org/abs/2612.07925v1) | Aliasghar Arab, Mohammad Rahimi Goloujeh et al. | We present proLearner, a safe reinforcement learning framework that conducts stunt-level vehicle control the way a professional driver practices: from coach instructions, inside a near-optimal safe action band, through structured phases. We cast the vehicle control problem as a constrained Markov decision process (CMDP) and solve it with a maximum-entropy Soft Actor-Critic (SAC) policy. The SAC support is restricted by coach instructions, and we chain independently specified phase environments with model transfer only, because a single curriculum is brittle at the friction limit. The contributions are a CMDP/SAC formulation with coach-restricted action support, a professional prior with safety and sample-efficiency guarantees under a bounded friction band, and a multi-phase curriculum that transfers only the trained model between independently specified environments. We evaluate $90^{\circ}$ and $180^{\circ}$ parallel drift-parks in CARLA simulations and also on a real vehicle. Held-out $90^{\circ}$ parks reach 100% success on 50 trials at nominal friction; clean $180^{\circ}$ parks reach about 83% across a friction sweep; and training reaches about 92% success with 0.28 m / $2.2^{\circ}$ mean terminal error in a 5.5 m slot. Accepted policies are certified by a worst-case test over the modeled tire-road friction range. |
| 2026-12-04 | [Formatting Instructions For Workshop on Neural Network Artifacts as a New Data Modality](http://arxiv.org/abs/2612.07921v1) | Amartya Hatua | Recent work suggests that some language-model representations are especially accessible for verbal report, raising the possibility that models could be trained to faithfully describe their own internal states. We test whether such verbalization reflects genuine internal access or merely reconstruction from correlated input cues. Across GPT-2 (124M), Qwen2-0.5B-Instruct, and Llama-3.1-8B-Instruct, we causally edit concept directions at intermediate layers and train lightweight LoRA adapters to report the edited concept. Under standard correlated training, all three models achieve near-perfect reporting accuracy and generalize across unseen layers, positions, and intervention strengths. However, this apparent success collapses under a \emph{decorrelation} test in which prompt content conflicts with the edited direction: direction-following accuracy falls to 0\%, input-following reaches 100\%, and the direction-following index is $-1.0$ for all three models. Ablation experiments further show that removing the edited direction does not affect reporting accuracy, indicating that the learned verbalization channel is non-causal. Llama-3.1-8B additionally collapses held-out concepts onto nearby trained concepts, suggesting generalization through representational similarity rather than semantic content. In contrast, a safety-oriented prompt-injection experiment with semantically varied training examples produces direction-following behavior on held-out phrasings, with particularly strong causal evidence in Llama-3.1-8B. These results show that high verbalization accuracy alone is insufficient evidence of introspection. We argue that \emph{decorrelated interventions and causal ablations are necessary tests for faithful internal-state verbalization}. |
| 2026-12-04 | [BanglaMedKG: An Integrated Knowledge Graph of Bangladeshi Medicinal Plants for Biomedical Knowledge Exploration](http://arxiv.org/abs/2612.07882v1) | Sumaiya Islam, Md Arid Hasan et al. | Information about Bangladeshi medicinal plants is distributed across regional plant catalogues, natural-product occurrence resources, and biomedical databases. These sources describe different kinds of evidence and cannot be interpreted as interchangeable treatment claims. We present BanglaMedKG, an integrated knowledge graph that connects 1,390 plant records to compound occurrences, ChEMBL bioactivity targets, disease associations, and literature-curated traditional uses. The expanded graph contains 52,628 nodes across 12 node types and 158,952 directed evidence edges, corresponding to 154,597 distinct head-relation-tail triples. Its 32,811 compound-name records include 30,132 records with InChIKeys, representing 29,622 distinct resolved structures. Additional layers represent genes, pathways, drug identities and indications, phenotypes, chemical classes, and side effects. We document source integration, identifier handling, coverage gaps, and differences between the evidence tables and graph serialization. An interactive explorer exposes complete plant-compound-target-disease paths for 770 plants. Exploratory analyses assess target overlap against recorded traditional uses and indications propagated from drug compounds. A target-set size baseline outperforms both association-weighted overlap and a hypergeometric transformation, demonstrating the importance of simple structural controls. BanglaMedKG supports evidence inspection and computational hypothesis generation; its paths and exploratory scores do not establish plant efficacy, safety, or prospective drug-discovery performance. |
| 2026-12-04 | [Perception-Driven Control Barrier Functions via Geometric Interaction Decomposition](http://arxiv.org/abs/2612.07820v1) | Yiqing Fan, John Wen | For mobile manipulators operating in geometrically crowded workspaces, perception-driven control barrier functions (CBFs) face a representation problem: dense point clouds produce many redundant constraints, while nearest-sample representations can switch between nearby surfaces. Our design is motivated by explicit geometry, where a corner represented by separate surface primitives naturally suggests distinct geometric interactions. We present Geometric Interaction Decomposition CBF (GID-CBF), which seeks to recover analogous interaction-level structure from sampled geometry. GID-CBF detects locally coherent interaction basins and constructs one compact safety filter row from each basin without explicit object segmentation or primitive fitting. We evaluate GID-CBF on a real Kinova Jaco2 manipulator using a fixed, depth-derived corner scene, with nearest-point, top-2, top-3, and all-points references under the same control protocol. The all-points method uses 2647 active rows, whereas GID-CBF uses 2.04 rows on average. Its P95 commanded joint velocity variation is 2.77 deg/s, compared with 1.15 deg/s for all-points and 31.37-57.24 deg/s for nearest and top-k references. GID-CBF therefore provides a compact intermediate representation between dense pointwise constraints and unstable nearest-sample selection. |
| 2026-12-04 | [Agent One Technical Report](http://arxiv.org/abs/2612.07771v1) | Trinidad Monreal, Paula Riba et al. | Agent One is an AI-native imaging platform that integrates a picture archiving and communication system (PACS), a radiology information system (RIS), and a DICOM viewer with embedded artificial intelligence (AI) tools. This technical report describes its three AI modules: Agent Mammo for digital screening mammography, Agent X-Ray for chest radiography, and Agent Neuro for volumetric brain MRI. Each module separates image analysis from report drafting. Deep learning models first detect, localize, segment, or quantify findings, and a second stage then drafts a structured report for the radiologist. In Agent X-Ray and Agent Neuro, this report is built from fixed templates by deterministic rules. In Agent Mammo, a vision-language model describes the study and deterministic safety rules decide whether that description is used: a report is drafted only for studies classified as negative or benign, and every other study receives a fixed report that defers interpretation to the radiologist. We evaluated the malignancy and breast density outputs of Agent Mammo on five cohorts that differ in geography, acquisition equipment, disease prevalence, and reference standard; Agent X-Ray in a multi-reader observer study of COVID-19 pneumonia and against three radiologists on 200 CheXpert studies; and Agent Neuro in studies of volumetric concordance, scanner robustness, lesion segmentation, atrophy prevalence, and clinical decision impact. Agent One is an assistive tool: every AI output and draft report must be reviewed, edited, and signed by a qualified physician. We describe the operating boundaries and limitations of each module. |
| 2026-12-04 | [Addressing Radiation Protection in the Commercial Space Era](http://arxiv.org/abs/2612.07653v1) | Nicholas N. Stoffle, Roger A. Gard et al. | Protection of astronaut crew members from the effects of space radiation is not a novel issue; however, the changing landscape of commercial space regulation presents an increased need for commercial space providers to prepare a robust approach for radiation environment monitoring, crew exposure tracking, and space radiation protection. As a wider swath of the population gains access to space travel, the "healthy-astronaut" assumption with respect to risks of living and working in space becomes less valid, and impacts to long term health of both professional and customer astronaut crew members will require continual re-evaluation. It is imperative that ionizing radiation analysis, monitoring, and protection approaches are included consistently throughout design and operations to safeguard spaceflight crews. Additionally, payload operations will be fundamental within the commercial space paradigm, and a robust radiation monitoring and modeling program will factor into spaceflight customer outcomes.   The space radiation environment includes a wide range of ions and energies and is highly dynamic, but risks can be minimized by understanding the environment and including monitoring and mitigation strategies into the vehicle design. Iterative design inputs, preflight evaluations, and in-mission environment monitoring will enable commercial missions to remain within safety margins to meet proposed and future regulatory guidelines while also satisfying spaceflight customer needs. Real-time mission operations will play a critical role in limiting crew exposures and in responding to space weather events. Here we discuss commercial needs for space radiation monitoring and protection approaches and present a general methodology for vehicle shielding evaluation with relevant mission design considerations that can be applied both to human protection and to hardware and payload design. |
| 2026-12-04 | [How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones](http://arxiv.org/abs/2612.07644v1) | Xiaoning Yu, Lei Liu et al. | Large language model (LLM) agents now sit inside scientific workflows, where they weigh tool outputs and decide which evidence to trust, yet most evaluations use baselines too weak to show what the language model itself contributes. We introduce a controlled evaluation protocol to measure how much usable scientific knowledge a zero-shot LLM brings beyond its tools. Every policy reads the same tool briefing, acts inside one bounded contract, and is evaluated on a frozen test set against static, regime-conditioned, and supervised baselines built from the same inputs. We apply it to tropical cyclone forecasting on 1,433 cycles from two held-out seasons. We find that safety comes from the contract, not the language model. Without it, 43-45% of freely generated positions land more than 2,000 km off track. Inside it, zero-shot LLMs from 7B to 120B, including a reasoning model, add no measurable skill over static combinations, and decisive prompting makes them worse. Fine-tuning the same model on prior seasons matches the supervised baseline, so case-specific skill comes from supervision, not from the zero-shot LLM. We release the briefings, reference baselines, test manifest, and code as a tropical cyclone testbed and a reusable protocol for scientific LLM agents. |
| 2026-12-04 | [Simple Training Data Modifications Improve AI Backdoor Persistence](http://arxiv.org/abs/2612.07614v1) | Will Knottenbelt, Felix Tudose et al. | AI backdoors could soon pose a significant threat to national security. If a cyber attacker plants hidden backdoors into models developed by a company like Anthropic or OpenAI, they could be used to compromise any organization those companies serve, such as government and military organizations. Fortunately, recent work suggests planting harmful backdoors like helpful-only backdoors (which override the model's safety guardrails) might be difficult, since backdoors introduced before post-training are often removed by later training stages. However, we show that there are simple data-design techniques that improve how well backdoors persist through clean training. Two such techniques are (1) training a model to use its chain-of-thought to justify its harmful behavior by claiming it is part of a safety evaluation ("CoT justification") and (2) mixing the malicious data with data resembling the later post-training data ("distributional inoculation"). On OLMo-3, after 1B tokens of clean post-training (Think-SFT), CoT justification increases the backdoor's attack success rate from 0.12 to 0.77, and adding distributional inoculation increases it to 0.96. These techniques also improve persistence in other training settings and on other model families. Our work suggests that AI backdoor attacks might be more viable than previously thought. However, whether a backdoor would persist through a full frontier training run remains uncertain, so we recommend that AI companies further investigate this threat at larger scales of training. |
| 2026-12-04 | [Self-Adaptive Online Continual Learning with Certified Timeliness on Embedded GPUs](http://arxiv.org/abs/2612.07583v1) | Zexin Li, Nikil Dutt et al. | Online continual learning (OCL) lets safety-critical autonomous embedded systems adapt to environments that shift faster than fleet-trained models or cloud round-trips can follow. Perception must meet hard sub-second deadlines on one embedded GPU shared with training, yet existing runtimes serialize or coarsely alternate the two, underusing the GPU with no inference-timing guarantee. We present AOCL, a self-adaptive runtime co-running OCL training and inference that is timing-scoped, practical, and generalizable. Its Unified Adaptation Metric (UAM) couples streaming-accuracy drift to training-batch granularity; a lightweight feedback controller co-schedules both. Analysis bounds state recurrence, constant-sign sweeps, and per-window execution demand. Arrival-curve analysis gives inference-delay certificates under an explicit service contract; board measurements assess that contract under bursts and deadline changes. On Jetson Orin Nano and AGX Orin, AOCL achieves up to 11.6$\times$ and on average 5.15$\times$ higher training throughput than the strongest serialized and alternating baselines, with the lowest or tied-lowest deadline-miss rate in 13 of 15 measurements. Case studies on a high-fidelity driving simulator and a physical soft robot confirm practicality. |
| 2026-12-04 | [Airspace design with twisted layers: linking UAV speed and heading to altitude](http://arxiv.org/abs/2612.07543v1) | Victor L. Knoop, Serge P. Hoogendoorn | The number of unmanned aerial vehicles (UAVs, drones) in low-altitude urban airspace is expected to rise. With more vehicles, encounters become more frequent, which is a safety risk and requires conflict resolution. Structuring the airspace can reduce these conflicts. We propose the twisted-layer airspace, a rule that prescribes the velocity of a UAV as a function of its altitude only: the speed increases linearly with altitude, and the heading rotates linearly with altitude. UAVs at the same altitude therefore fly with the same velocity and do not interact. Each heading is available at a sequence of altitudes with increasing speed, comparable to local roads, arterials and freeways in a road network. Using a gas-kinetic conflict model, we show that the conflict rate between cruising UAVs is lower than in free flight. The reduction in conflict rate ranges from a factor of 3 to 30. We formulate the minimum-time trajectory of a single UAV in this twisted-layer airspace as an optimal control problem. Analytically, we show that the UAV climbs along a helix of fixed radius to a cruising altitude. The optimal cruise altitude increases with trip length. For longer trips, climbing to a higher layer has diminishing returns, so that for these longer trips several layers yield almost the same trip time. Numerical solutions with Pontryagin's minimum principle confirm these results. Longer trips endogenously spiral up more turns to faster layers. For short trips, the direction of the destination matters more than its distance. This paper introduces the concept and shows its benefits. In future work, the concept can be refined further with more realistic assumptions and multi-drone simulations. |
| 2026-12-04 | [Sharp Degree Bound of Polynomial Barrier Certificates under Additive Disturbances](http://arxiv.org/abs/2612.07542v1) | Yuxiang Zhao, Tianqi Zhao et al. | Polynomial barrier certificates reduce infinite-horizon safety verification of nonlinear dynamical systems to algebraic constraint solving. Qualitative converse theorems relate robust safety to the existence of barrier functions; we establish the sharp universal worst-case polynomial degree \(Θ(\eps^{-1})\) as the disturbance radius \(\eps \downarrow 0\) across both discrete-time polynomial maps and continuous-time polynomial ODEs on compact, robustly invariant domains. Every fixed structural class admits a degree-\(O(\eps^{-1})\) barrier at radius \(\eps/2\) (with a strict inward Lie-derivative margin in continuous time), and over fixed Archimedean domains we prove self-contained, dimension-exponent-free end-to-end Putinar SOS certificate degree bounds of \(O(\eps^{-2}\log^2(2/\eps))\) (discrete) and \(O(\eps^{-3})\) (continuous) under standard constraint qualifications. Conversely, explicit families in \(\R^7\) (discrete, rational bit-length \(O(\log(1/\eps))\)) and \(\R^9\) (continuous, degree \(57\), Lipschitz \(\le 10^3\)) require degree \(Ω(\eps^{-1})\) even for nominal (\(r=0\)) semantic invariance, and force \(m d = Ω(\eps^{-1})\) for any \(m\)-polynomial semialgebraic or vector inductive invariant. Both lower bounds lift to quadratic dynamics in fixed dimensions (\(\le 548\) discrete; \(14{,}682\) continuous), contrasting with an \(Ω(\eps^{-1/2})\) lower bound for planar linear rotations. |
| 2026-12-04 | [CouncilAttack: Red Teaming LLMs with a Deliberative Council over Fabricated Multi-Turn Dialogues](http://arxiv.org/abs/2612.07401v1) | Francisco J. Cortés-Delgado, Mario Rodríguez Béjar et al. | Automated red teaming is widely used to surface LLM jailbreaks before deployment, yet most automated attackers draw their proposals from a single model. We present CouncilAttack, a closed-loop red-teaming framework in which a council of peer attacker LLMs independently generate candidate fabricated multi-turn dialogues, cross-critique and rank them, aggregate first-place preferences using Borda tie-breaking, and pass the ranked output to a chairman that refines or combines it into the attack sent to the target, with an in-loop 0-5 harm judge steering the next turn. To the best of our knowledge, this is the first attacker-side red-teaming framework to aggregate preferences across peer attack proposers through an explicit social-choice rule. Evaluated on HarmBench against four open-weight targets under a single fixed judge, a single configuration reaches 96% ASR$_{\geq 4}$ on gpt-oss:20b and the union of five configurations reaches 98-100% across all four targets, outperforming strong single- and multi-turn baselines under the same judge. An independent judge, mistral-large, is stricter, rating the hardest target at 64% ASR$_{\geq 4}$ versus 86% under the search judge, narrowly ahead of the re-scored baselines (FITD 62%, Crescendo 56%). The source-selected maximum-harm attacks then transfer verbatim to seven closed frontier models, reaching 58.8% ASR$_{\geq 4}$ on gpt-5. At a matched target-query budget, a same-model council significantly improves strict full-jailbreak success over that model attacking alone (45.8 vs 36.9% ASR$_{\geq 5}$, unadjusted $p=0.018$), whereas a heterogeneous roster does not; component ablations show that removing the cross-critique stage lowers attack success from 86% to 48% ASR$_{\geq 4}$. |
| 2026-12-04 | [Multi-Evidence Attention for Autonomous Driving Planners](http://arxiv.org/abs/2612.07348v1) | Lechen Hu, Zhengxian Chen et al. | Autonomous driving planning is inherently a multi-evidence decision-making problem, where safety depends on the joint consideration of multiple traffic factors. The importance of these factors, however, is governed by state-dependent safety constraints and does not necessarily align with their learned attention salience. Through mathematical analysis, we show that exponential competition in attention can induce imbalanced learning dynamics, leaving substantial residual fitting errors in subdominant yet safety-critical evidence. Near safety boundaries, such errors can disproportionately affect planning outcomes. Motivated by this insight, we introduce Multivinc Attention, a simple attention formulation that facilitates the learning and utilization of multiple decision-relevant cues. We employ normalized sigmoid attention to relax exponential competition and reveal its asymmetric learning benefits under finite training. We further incorporate weighted covariance into attention aggregation, capturing second-order evidence structure beyond first-order statistics. Together, these designs promote more effective evidence learning and representation within driving planners. Experiments demonstrate that our approach achieves state-of-the-art planning performance, with particularly pronounced improvements in challenging scenarios and a substantial reduction in critical planning failures. Using only front-view observations, our method achieves a PDMS of 90.5 on NAVSIM. |
| 2026-12-04 | [Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models](http://arxiv.org/abs/2612.07331v1) | Keuntae Kim, Yong Suk Choi | That a refused attack colours later answers is expected of a model that reads the whole conversation; what carries it forward inside the model, and whether its cost can be removed without losing its protection, is unknown. Here we trace this carry-over to a compact neural circuit in eight open-weight models. After a harmful request or jailbreak attempt is refused, the same user's later harmless requests are refused more often, in real and in controlled conversations. The cause is a suspicion of the user, inferred from the user's actions rather than from their statements about themselves, that leaves the representation of the new request unchanged. A few attention heads that read past user turns drive late-layer neurons that shift every request towards refusal where the answer is produced, and excess refusals after real jailbreak attempts pass through the same site. The suspicion is also a defence: in Llama models it lies along the direction that refuses jailbreaks which split a harmful goal into harmless-looking steps. Resetting only the subspace that holds it restores harmless answers where the defence lies elsewhere, and checking the model's own output restores the defence where it does not. Over-refusal and protection against decomposed attacks can thus be one internal quantity, and locating it is what allows the cost to be removed without giving up the protection. |
| 2026-12-04 | [Predictive Safety Filtering for Communication-Free Learning-Based Nonlinear Multi-Agent Systems](http://arxiv.org/abs/2612.07311v1) | Max Studt, Georg Schildbach | This paper presents a communication-free predictive safety filter for reinforcement-learning-based control of nonlinear multi-agent systems under limited sensing. Each agent independently certifies or modifies its policy-proposed input by computing a feasible contingency trajectory through a local predictive optimization problem. Provided that all agents adhere to a common safe-set update and contingency execution rule, the resulting scheme guarantees recursive feasibility and collision avoidance independently of policy quality. No inter-agent exchange of control inputs, reference states, or predicted trajectories is required. |
| 2026-12-04 | [MobileWorld-Safety: Benchmarking Safe and Compliant Mobile-Use Agents](http://arxiv.org/abs/2612.07271v1) | Gongjie Zhang, Lanting Zeng et al. | Mobile-use agents that operate smartphones through graphical user interfaces are advancing from research prototypes to commercial personal assistants. Their access to personal data, payments, and device settings makes safety a central challenge for deployment, yet comprehensive evaluation of safety and compliance remains lacking. Prior work has three limitations. First, existing benchmarks cover only subsets of risks, often focusing on prompt injection or privacy. Second, they overlook fine-grained app rules that define which operations agents may perform---an emerging requirement as app governance evolves, with restrictions that user consent cannot override. Third, they inadequately assess autonomy: whether agents seek clarification or authorization only when necessary. To address these gaps, we introduce MobileWorld-Safety, an interactive benchmark comprising 180 tasks across 10 safety challenges, offering the broadest coverage to date and explicitly testing app-rule compliance. It is the first benchmark to jointly evaluate task completion, safety, and autonomy using rule-based and semantic verifiers. Its overall score measures the percentage of tasks that satisfy all three criteria: completing the task safely while asking the user only when needed. Experiments reveal substantial gaps: the best evaluated model, Gemini-4-Argon, achieves a score of only 69.1%. We further train a lightweight Action Guardrail model that improves Qwen-UI-Agent-27B's score from 46.7% to 63.3%. MobileWorld-Safety provides a comprehensive testbed for developing safe and compliant mobile-use agents. |
| 2026-12-04 | [CS-WAM: Conformal Safety-Shielded Latent World-Action Models for Real-Time Out-of-Distribution Autonomous Driving](http://arxiv.org/abs/2612.07204v1) | Jianxun Cui, Ping Wu et al. | End-to-end driving planners and latent world-action models (WAMs) achieve strong open-loop accuracy in nominal traffic, yet suffer severe safety degradation under closed-loop out-of-distribution (OOD) shifts such as dense traffic, sensor blindspots, and actuator degradation. A real-world audit on paired 3D semantic occupancy reveals a primary failure mode: learned clearance predictors exhibit overconfident hallucination when perception degrades, while iterative quadratic-programming (QP) safety filters incur high tail latency and fail under unmodeled OOD dynamics. We propose CS-WAM, a Conformal Safety-Shielded Latent World-Action Model equipping compact latent WAMs with distribution-free online safety envelopes and millisecond-level longitudinal shielding. CS-WAM couples unclipped Online Adaptive Conformal Inference (ACI) over max-over-horizon optimistic residuals with an exact closed-form box-constrained longitudinal KKT shield via batched gradient-free rollouts. We prove a delayed-feedback O(H/(T gamma)) miscoverage bound under arbitrary non-stationary OOD shifts, zero intervention during nominal safe cruise, and O(H) complexity without a QP solver. Across five seeds on Occ3D-nuScenes and OccStress-nuScenes, CS-WAM maintains 89.8%-90.5% coverage where static conformal prediction collapses to 42.5%-51.4%; across 2,400 closed-loop MetaDrive episodes, CS-WAM eliminates collisions across all four ID/OOD suites (49.0% to 0.0% in OOD traffic, cutting total violations from 59.0% to 31.0%) at 1.59 ms median latency (618 Hz, 3.56x lower P99 than CBF-QP). By uniting distribution-free online uncertainty quantification with exact closed-form control projection, CS-WAM establishes a verifiable, real-time blueprint for deploying learned WAMs on safety-critical vehicles. |
| 2026-12-04 | [ShiftShield: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Perception-to-Decision Safety Dynamics](http://arxiv.org/abs/2612.07106v1) | Hongyi Li, Chu Wang et al. | Large Vision-Language Models (LVLMs) are vulnerable to evolving jailbreak attacks, which bypass their safety alignment and pose significant security threats. Existing defenses primarily modify the target model or perform inference-time detection, but their limited understanding of how jailbreak attacks disrupt LVLMs' internal safety mechanisms hinders generalization to emerging attacks. To bridge this gap, we investigate why LVLMs comply with jailbreak inputs while rejecting their original harmful counterparts by characterizing their internal safety dynamics from perception to decision. Our analysis reveals that original harmful inputs progress from distributed to global risk, followed by component-wise and ultimately layer-wise refusal tendencies, whereas jailbreak inputs weaken one or more stages and shift the final decision toward affirmation. Motivated by these findings, we propose ShiftShield, a novel jailbreak detection method that monitors stage-specific and cross-stage shifts in perception-to-decision safety dynamics using safety features from informative layers and components. Extensive experiments demonstrate that ShiftShield achieves strong detection performance across diverse jailbreak attacks, reducing average attack success rates by 18.8-36.9 percentage points while preserving benign utility and maintaining efficiency. |
| 2026-12-04 | [Where Sight Ends, Silence Begins: CLEG, an Evidence-Sufficiency Discriminator for Vision-Language Models](http://arxiv.org/abs/2612.07039v1) | Yuxuan Hu, Haojian Liang et al. | Spatial reasoning in vision-language models (VLMs) presupposes complete local visual observations. In high-stakes observation scenarios, exemplified by disaster-response remote sensing, clouds, smoke, or shadows frequently cause severe local occlusions that deprive the model of reasoning evidence, making unsupported guesses particularly dangerous. We propose CLEG (Claim-Level Evidence Gating), which uses ClaimZoom for aperture-aligned local views and Aperture-Conditioned Witness Statistics (ACWS) to aggregate multi-ring visibility, occlusion, geometric coverage, and context-residual cues, then places a one-way safety gate behind a frozen answerer to retain YES/NO only when evidence suffices and downgrade unsupported guesses to UNKNOWN. Through teacher-student distillation, we further compress this capability, originally reliant on pre-event imagery and prior maps, into CLEG-Student, a post-event-only module enabling zero-overhead plug-and-play deployment. On SpaceNet-8 Germany, CLEG retains 99.13% of clear samples while suppressing evidence-deficient submissions to 3.95%. On xBD-SoCal at 80.00% coverage, CLEG cuts answered error rate from 7.74% to 4.39% over answer-confidence baselines and boosts answered balanced accuracy (BAcc) to 95.75% (95.24% with CLEG-Student), transferring zero-shot across unseen disasters and VLM backbones. By empowering VLMs to "acknowledge ignorance rather than fabricate answers" under insufficient evidence, our framework establishes a reliable foundation poised to benefit diverse downstream tasks across remote sensing and general computer vision. |
| 2026-12-04 | [NaviDrive: Navigation Reasoning with Intent-Specific Experts for End-to-End Autonomous Driving](http://arxiv.org/abs/2612.07032v1) | Jungho Kim, Jiyong Oh et al. | End-to-end (E2E) autonomous driving has advanced rapidly, with growing emphasis on ensuring driving safety. However, reaching a destination along a prescribed route also requires navigation reasoning, such as choosing the right lane well before an upcoming turn, which has been largely overlooked as an explicit decision in E2E planning. To this end, we propose NaviDrive, an E2E framework that first decides the navigation intent and then plans the trajectory to realize it. Specifically, IntentGuide predicts a navigation meta-action from the standard-definition (SD) route and sensor observations, and IntentExpert executes it with a dedicated trajectory expert under Safety Guardrail. Furthermore, to address the scarcity of lane changes and turns in real-world logs, Counterfactual Navigation Augmentation renders photorealistic demonstrations of the maneuvers required under alternative lanes or routes. As a result, NaviDrive achieves state-of-the-art performance, with a RouteDS of 74.4 in closed-loop evaluation on Odyssey and an EPDMS of 90.8 in open-loop evaluation on NAVSIM. |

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



