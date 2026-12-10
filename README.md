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
| 2026-12-09 | [FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs](http://arxiv.org/abs/2612.15379v1) | Swastik Bhattacharya, Dipali Jain et al. | The rapid deployment of Large Language Models (LLMs) in safety-critical applications places stringent demands on memory efficiency, energy consumption, and reliability. Low-precision quantization, particularly 4-bit floating-point (FP4) formats, has emerged as an effective approach for reducing memory and computational costs while maintaining high model accuracy. However, the fault resilience of FP4-quantized LLMs remains largely unexplored. Existing mitigation techniques, such as Error-Correcting Codes (ECCs), incur substantial storage and energy overheads that diminish the benefits of FP4 quantization. In this work, we perform systematic bit-flip fault injection experiments on models quantized using different FP4 quantization schemes to characterize their fault sensitivity. Guided by these findings, we propose FR-FP4, a fault-tolerant FP4 quantization format that balances model accuracy, numerical fidelity, and fault resilience. Our results demonstrate that FR-FP4 effectively mitigates the impact of hardware faults without compromising the efficiency gains of low-precision quantization. Under faults affecting 3% of scale values, models quantized using FR-FP4 achieve up to a $1.39\times$ lower $R_{ppl}$ than models quantized using FP4 with only E4M3 scales on LLaMA-3.1-8B. When faults affect 3% of the weights, FR-FP4 achieves a $3.96\times$ lower $R_{ppl}$ than NVFP4 on LLaMA-3.1-8B. |
| 2026-12-09 | [Multiplicity Amnesia and Paralysis in LLM Data Agents](http://arxiv.org/abs/2612.15333v1) | Peter S. Eldridge, Mateusz Faltyn et al. | LLM agents with SQL access to data warehouses test many subgroup hypotheses and report the most striking. We study two failure modes: unassisted agents lost count of their tests and reported noise (multiplicity amnesia), while some prompted to be rigorous over-corrected and reported almost nothing (multiplicity paralysis). We compare a statistician prompt, stratified statistics, and SignalGuard, a ledger that counts every hypothesis the database evaluates and certifies findings against the correlation-adjusted breadth of the search. In two pre-registered studies (328 sessions, four frontier models) on synthetic credit warehouses with known ground truth, unassisted agents reported spurious subgroups in 18 of 28 null-warehouse sessions, against 0 of 28 for both SignalGuard and a prompted statistician (one-sided Fisher p = 6.2e-8); the statistician recovered 13.9% of planted signals, SignalGuard 55.6%. The safety gap replicated on new seeds (21 vs. 4 of 28; p = 4.6e-6). A statistician with a Benjamini-Hochberg procedure and the same statistics but no ledger was about as safe (6 of 28) and recovered more signals (69.4% vs. 57.2%). A third pre-registered study ran both protocols with two local open-weight models (656 sessions). Unassisted agents reported noise in 111 of 112 null sessions; for the primary model, Gemma 4 31B, SignalGuard reduced this to 4 and 5 of 28. It was safer than a statistician with the same statistics (5 vs. 15 of 28; Holm p = 0.017), though the arms also differ in prompt, and no safer than a prompted statistician under the Study 1 protocol (4 vs. 4 of 28). Amnesia was robust across models and studies; paralysis depended on model and prompt. For the frontier models, most protection came from a procedural prompt with correctly stratified statistics, and the pre-registered tests did not show added value from session-level accounting. |
| 2026-12-09 | [From Sensing to Action: 99 Percent Accurate, and Still the Wrong Decision?](http://arxiv.org/abs/2612.15331v1) | Michael Beigl | Wearable computers increasingly not only recognize what happens on and around the body, but act on it: they call for help, give health advice and intervene. In this paper I argue that sensing accuracy alone is not a sufficient criterion for such systems, because accuracy is a property of the sensor, while trust is a property of the decision. I propose an evidence ladder of five steps - signal fidelity, cross-X generaliza-tion, decision utility, intervention efficacy and outcome relevance - and show with examples from the literature and from our own work at TECO/KIT that passing one step does not imply readiness for the next. One example is our re-evaluation of five PPG-based glucose estimation methods on 4626 participants: tested on an independent dataset, all five methods reached R^2 < 0, while 100% of their estimates still fell into the clinically acceptable zones A and B of the Clarke error grid. I discuss typical evaluation pitfalls (data leakage, context-blind metrics, base rates and person-specific bias) and derive acceptance criteria from the intended use and the cost of errors instead of universal accuracy thresholds. In sum, a trustworthy closed loop needs uncertainty-aware decisions, light personalization, safety bounds and the explicit option not to act. The article is based on my keynote at the UbiSense Workshop at UbiComp/ISWC 2026 in Shanghai (October 12, 2026), both the slides and the transcript. |
| 2026-12-09 | [Verifying Distributed Systems with Self-Checking Workloads](http://arxiv.org/abs/2612.15270v1) | Upamanyu Sharma, Joseph Tassarotti et al. | Formal verification can establish the correctness of a distributed system across all executions, including concurrency, crashes, and network failures. While modern LLMs can write formal proofs with little human effort, formulating the right top-level theorems for complex systems remains challenging. We propose formulating correctness theorems for distributed systems using self-checking workloads (SCWs): executable programs that drive a system with client operations and assert end-to-end correctness properties, such as linearizability, on the results. Unlike traditional formal specifications, SCWs are as easy to write and understand as end-to-end tests, yet proving that an SCW never fails guarantees correctness across all concurrent interleavings, crashes, and network failures.   Holt is our framework for using AI agents to automatically construct machine-checked proofs of SCW safety for Go distributed systems. Using Holt, we verified correctness properties for nine open-source production and research systems, including linearizability of etcd's production Raft library. Proving these theorems required several code changes to the systems, some of which have since been adopted by their developers. |
| 2026-12-09 | [OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs](http://arxiv.org/abs/2612.15217v1) | Gary Hahn, Samuel Hildebrand et al. | Before LLM-based agents can safely operate and configure operational technology (OT) devices, we need to measure their baseline knowledge about those devices from their training data alone. Existing benchmarks use closely related methodology or apply to a similar domain, but none of those reviewed combine closed-book recall of actionable OT device facts (settings, commands, point maps) with an oracle-RAG control condition. This study presents the OTKnow benchmark, consisting of 486 questions sourced from vendor and regulatory documentation across protective relays/meters, programmable logic controllers (PLCs), nuclear safety instrumentation and control, and drones. We ran the evaluation across eleven models, grouped into three tiers (small open-weight, mid, frontier), and under closed-book and oracle-RAG (the correct supporting passage supplied directly with each question) conditions. Closed-book accuracy for the best-performing models reaches 44-57% for all domains except PLC, which reaches 85%. The oracle-RAG condition improves accuracy, reaching 86-97% for every model overall. This shows that even small open-weight models can be competitive with frontier models when given the correct context. Because many OT environments are air-gapped and involve sensitive data, this finding supports small open-weight models that can be run locally as a practical option for OT agent deployments. However, the oracle-RAG results do not measure the accuracy of a particular retrieval implementation. |
| 2026-12-09 | [SafeGuide: From Refusal to Positive Guidance, A Large-Scale Bilingual Dataset for LLM Safety Alignment](http://arxiv.org/abs/2612.15066v1) | Qingyuan Zhong, Zhan Yu et al. | The rapid advancement of Large Language Models (LLMs) has highlighted the importance of ensuring their safety. However, progress in LLM safety alignment is hindered by two limitations: (1) current research mainly focuses on designing safety benchmarks and safety classifiers, with little emphasis on developing training datasets; and (2) existing public safety alignment datasets suffer from limitations, including limited coverage of safety categories, low-quality responses that rely on refusals or evasions, and a monolingual (primarily English) focus. These limitations hinder safety improvements and contribute to an infamous "alignment tax". To address these issues, we introduce SafeGuide, a large-scale, high-quality, and bilingual (Chinese-English) dataset designed for LLM safety alignment through Supervised Fine-Tuning. SafeGuide aims to enable models to provide more helpful and constructive positive guidance in response to unsafe queries, rather than issuing simple refusals. We first construct a two-level fine-grained safety taxonomy comprising 10 domains and 56 categories. Based on this, we expand the coverage of data categories using an improved self-instruct method. To ensure high-quality and diverse responses, we utilize a two-stage rejection sampling process guided by a unified 3H (Helpful, Honest, Harmless) Quality Assessment Model. SafeGuide comprises 150,558 samples. Our experiments on Llama-3.1 and Qwen3 demonstrate that fine-tuning on SafeGuide dataset enhances both safety and positive guidance capabilities, while mitigating the alignment tax, and demonstrates generalization to adversarial jailbreak attacks. Our method has been applied in Tencent's safety and trustworthy LLM production environment, demonstrating effective reduction of refusals and improved positive guidance performance. We release the code and data at: https://github.com/qing-yuan233/SafeGuide. |
| 2026-12-09 | [Assessment of VIGIL Care, a Rule-Based Computerized System to Support the Nursing Process: A Randomized Controlled Trial](http://arxiv.org/abs/2612.15019v1) | Cynthia Abi Khalila, Antoine Saab et al. | Background: Nurses play a central role in ensuring patient safety and quality of care, but accurately formulating nursing diagnoses (NDs) remains challenging. Clinical Decision Support Systems (CDSSs) have the potential to support nurses' diagnostic reasoning throughout the care process. However, evidence of their impact on the accuracy and correctness of NDs, beyond nursing documentation, remains limited. Objective: Evaluating VIGIL Care, a rule-based CDSS, with respect to its impact on ND correctness. Design: Randomized controlled trial (RCT) using a sequential group crossover design. Methods: Thirty-two registered nurses from a university medical center in Beirut, Lebanon, assessed 12 real-world, pseudonymized ICU patient cases, both with and without VIGIL Care support. Consensus-based NDs established by an independent expert panel for each patient case served as the gold standard. The primary outcome was diagnostic correctness. Results: Across 2,655 diagnostic decisions, using VIGIL Care significantly increased the proportion of correct NDs from 73% to 87% (p < 10-12). Diagnostic specificity improved substantially (+12%), whereas sensitivity increased modestly (+2%). Mean decision-making time initially increased by 1 min 40 s with VIGIL Care but decreased with repeated use, suggesting a potential learning effect. However, when VIGIL Care provided incorrect recommendations, nurses were more likely to make incorrect diagnostic decisions, highlighting a potential risk of automation bias. Conclusion: This study provides evidence that VIGIL Care improves the correctness of NDs in critical care settings with limited digital maturity. However, nurses' increased susceptibility to follow VIGIL Care's incorrect recommendations underscores the risk of automation bias and the need for CDSS designs that promote critical thinking and calibrated reliance on system advice. |
| 2026-12-09 | [PRESAGE: Predictive RErouting for Safe Action GEneration](http://arxiv.org/abs/2612.14886v1) | Gabriel Peixoto de Carvalho, Fernanda Miyuki Yamada et al. | From diffusion planners to vision-language-action models, generative motion policies learn complex manipulation from demonstrations. However, they have no mechanism to avoid collisions with a previously unseen or moving obstacle. We present PRESAGE, a training-free safety layer that uses a single control barrier function specification to protect the whole arm of a robot under a frozen generative policy against collisions. The specification is enforced as soft guidance at generation time, as a model predictive control filter at execution time, or as both. The layer reroutes every arm link and the carried object around the obstacle, using its predicted motion, instead of restricting the constraint to the end effector or braking along the motion plan. The layer is generator-agnostic and embodiment-agnostic by construction. We evaluate it on diffusion and flow-matching policies, across two manipulation tasks, four simulated robot arms and a real robot, with a human arm model as the moving obstacle. In the pick-and-place task with a moving human arm, the filter raises the safe success rate of Diffusion Policy from 20.5% to 61.5% with no collision, while no baseline exceeds 32.7% with our generators. Furthermore, we evaluate it on two vision-language-action benchmarks, where it lowers the collision rate of two checkpoints of a frozen policy without retraining. To the best of our knowledge this is the first training-free safety layer that reroutes the whole arm of a robot under a frozen generative policy around a moving obstacle, as is common in shared human-robot workspaces. |
| 2026-12-09 | [Monitorability Is Not Portability: Directed Evidence for Runtime Monitor Reuse](http://arxiv.org/abs/2612.14846v1) | Zhuang Qiang Bok, Zhongtian Sun | AI safety monitors cannot be assumed to remain reliable when the underlying agent changes, even when upgrading to a more capable model. Across multiple language models and agent environments, we show that previously reliable monitors can perform no better than random guessing or even mistake safe behavior for harmful behavior and vice versa. Neither greater model capability nor similarity between environments reliably predicts successful monitor reuse.   In our experiments, directly evaluating monitors on up to 20 labeled examples outperforms more sophisticated statistical prediction methods. We introduce SELECT TRUST, a framework for determining when sufficient evidence exists to reuse a monitor while controlling the risk of misplaced trust under stated assumptions. We further show that detecting harmful behavior and detecting it early enough to enable intervention are distinct challenges.   For researchers, these findings call for separating detectability, transferability and actionability in safety evaluations. For AI practitioners, they highlight the need to revalidate safeguards whenever an agent's model, tools, permissions or operating environment materially changes. |
| 2026-12-09 | [Topology-Aware Hidden-Branch Beliefs and Counterfactual Active Perception for Risk-Constrained UAV Navigation in Dense Forests](http://arxiv.org/abs/2612.14752v1) | Rytis Maskeliunas, Arianit Kurti et al. | Flying a UAV autonomously under a forest canopy is hard: GNSS is unreliable, branches are thin and often hidden behind others, and localization error builds up over time. We present THICKET, a belief-space framework that reasons about hidden vegetation in terms of what matters for the next decision, instead of trying to reconstruct every obstacle exactly. It combines stochastic 3D branch-graph completion, counterfactual active perception, trunk-anchored localization, chance-constrained neural model predictive control, and an independent safety supervisor. We also derive a finite-sample bound on the Monte Carlo error in accepting a trajectory. On real NIBIO and WildScenes forest data, structural inference improves navigation relevant perception much more than it improves segmentation accuracy (mIoU: 0.849 to 0.867; thin-branch recall: 0.782 to 0.843; critical false negatives: -32.9%). In the navigation scenario, mission success rises from 85.0% to 93.0% and collision exposure drops by 66.7%, and active perception adds further safety at moderate cost (p95 latency: 94.8 ms). Ablations show that accounting for unknown space, enforcing branch connectivity, and keeping several posterior hypotheses all matter, while moving vegetation remains the hardest case for risk calibration. The broader point is that a robot should resolve the uncertainties that affect its actions, not the ones that most reduce reconstruction error. |
| 2026-12-09 | [CrowdSPH: A Learnable Weakly Compressible SPH Model for Dense Crowd Simulation](http://arxiv.org/abs/2612.14653v1) | Tengfeng Lin, Chuanbo Hua et al. | Crowd simulation is crucial for evacuation planning and public safety management. Existing learned methods built on the social force model assume that crowd motion is generated by individual-level responses to neighbors. However, as density rises, pedestrian motion becomes increasingly governed by collective mechanics, which breaks this assumption, especially in dense evacuation scenarios. Yet existing crowd models based on smoothed particle hydrodynamics (SPH) keep density estimation and the equation of state hand-crafted. We propose CrowdSPH, a learned crowd simulation model built on weakly compressible SPH, leveraging its stability at high densities. CrowdSPH is the first learnable weakly compressible SPH model for dense crowd simulation. It retains the weakly compressible SPH force structure while learning density and the equation of state from real per-agent trajectories. Experiments on the Juelich dense crowd evacuation datasets demonstrate that CrowdSPH achieves state-of-the-art trajectory accuracy and net-flow validity. Zero-shot experiments show its robust transferability across previously unseen corridor widths. Ablations identify weakly compressible SPH as the most effective scaffold among the architectures evaluated. Together, these findings suggest that collective crowd mechanics need not remain fully hand-crafted: density and the equation of state can be learned from real per-agent trajectories within a physical scaffold. |
| 2026-12-09 | [GeoHyper: A Geometry-Constrained Hypernetwork for Context-Conditioned LoRA Generation in Multimodal Jailbreak Defense](http://arxiv.org/abs/2612.14611v1) | Xi Wang, Songlei Jian et al. | Despite advances in safety alignment, Vision-Language Models (VLMs) frequently fail to generalize across structurally diverse and evasive attack scenarios. While recent defenses use independently derived safety-reference signals to guide inference-time decisions, they remain vulnerable to diverse jailbreaks. We first conduct an empirical study and discover that complex multimodal attack-context variations significantly weaken the safety-reference signals used for defense decisions, motivating safety interventions derived directly from the joint image--text context rather than from an isolated reference signal. To address this limitation, we propose GeoHyper, the first multimodal jailbreak defense framework that learns to generate an adaptive LoRA update for each request from its full image--text context. GeoHyper learns this mapping through representation-level refusal redirection and benign preservation, while constraining the generated updates to a safety-oriented subspace. Extensive experiments across five VLMs and diverse multimodal jailbreak attacks demonstrate that GeoHyper achieves superior jailbreak resistance over existing defenses, effectively mitigating the safety-utility trade-off and preserving the models' general capabilities. |
| 2026-12-09 | [ESIMoF: Embodied Safety-Informed Motion Filtering for Robot Manipulators](http://arxiv.org/abs/2612.14562v1) | Ashok Kumar, Salamah Almazrouei et al. | Candidate trajectories for redundant multi-robot manipulators may satisfy their intended Cartesian tasks while violating kinematic or collision constraints. We present ESIMoF, an offline full-body motion-filtering framework that locally modifies such trajectories before execution. Given a candidate pose and twist sequence, ESIMoF performs a forward numerical rollout in which the Cartesian twist and redundant nullspace motion of each manipulator are jointly optimized. Closest-point signed-distance queries yield locally linearized barrier constraints for robot-environment, self-collision, and inter-robot body pairs, while locally linearized workspace and orientation constraints, sampled Cartesian-motion limits, and joint limits are incorporated in the same per-sample optimization. Each fixed-data per-sample problem is convex, and completed rollouts undergo samplewise post-validation. Dual-FR3 evaluations show negligible changes to feasible trajectories, correction of modeled geometric and motion-limit violations at sampled states, and hardware execution of selected outputs. |
| 2026-12-09 | [TimelyRT: Compiling LLM Serving Engines with Explicit Time](http://arxiv.org/abs/2612.14413v1) | Zhuohang Bian, Xuxiao Yang et al. | Large language model (LLM) serving performance depends jointly on model architecture, inference method, and hardware. General-purpose frameworks split a host scheduler from a model runner behind a fixed boundary, adding cross-layer porting effort, hybrid-state waste, and GPU resource conflicts. Stateless graph compilers and kernel languages optimize only within single steps or individual kernels, leaving state lifecycles and cross-stream timing in handwritten host code.   We present TimelyRT, a compiler for programming bespoke LLM serving engines from modular model, method, and hardware specifications. Above individual operators, the Timely language pairs single-request math and per-axis state formats with explicit logical time ($t$), checked statically for well-formedness across readiness, slice safety, and deadlock freedom. Over a unified intermediate representation (TimelyRT IR), TimelyRT removes the scheduler-runner split by co-generating a single-table host runtime and fused kernels. From $t$ and hardware rules, the compiler derives buffer lifetimes and stream events while co-optimizing memory, compute partitions, and batch schedules. Across dense, mixture-of-experts (MoE), and hybrid models, TimelyRT compiles engines from 113-150 lines of Timely in 13-23 s (23-55x less porting code), achieving up to 1.85x higher throughput and 7.6x lower p95 latency than vLLM and SGLang. |
| 2026-12-09 | [Safety Gates for Vision Language Agents That Act on Screenshots](http://arxiv.org/abs/2612.14401v1) | Orkhan Javadli, Anni Zimina et al. | Vision language agents that control computers from screenshots often click the wrong element. Existing guardrails check clicks before execution, yet report benchmark accuracy without bounding executed error rates and call a slow vision language model on every step. We study a two-stage visual gate that executes a click or holds it for user confirmation. A fast image-text encoder inspects local crops to resolve clear cases directly, deferring only borderline clicks to a single-pass visual verifier. Using Learn then Test on a calibration split, we select routing thresholds jointly so executed unintended clicks stay below a chosen risk limit with high probability. On ScreenSpot-v2 click grounding (ordinary misclicks rather than labeled harms, analyzed overall and on state-modifying instructions), the calibrated cascade enforces its risk limit across repeated calibration draws where naive thresholding and expected-risk conformal risk control frequently exceed the target, while skipping most verifier calls and lowering confirmation friction with a stronger verifier. Under shift, the guarantee breaks on dense web pages and task-echoing pop-ups; target recalibration restores the bound under pop-ups only by holding nearly every click, halting autonomy rather than solving the attack. |
| 2026-12-09 | [Forecast-Guided Interaction Forces for Crowd Simulation](http://arxiv.org/abs/2612.14383v1) | Tengfeng Lin, Donghyun Kwon et al. | Accurate crowd simulation is crucial for public safety management and emergency evacuation planning. Physics-based models such as the Social Force Model characterize pedestrian interactions through interpretable, hand-crafted rules. Recent physics-guided deep learning frameworks learn interaction dynamics from data and support long-term autoregressive simulation. Despite advances in social, environmental, and macroscopic dynamics modeling, these recent physics-guided frameworks map current and historical crowd states directly to the interaction force, leaving anticipated neighbor motion implicit in their learned representations. Pedestrian decision-making, however, is inherently anticipatory: individuals modulate their motion based on anticipated encounters beyond the instantaneous proximity available at the current step. We propose ForCrowd, a crowd simulation framework that uses trajectory forecasts as internal interaction signals to produce forecast-guided interaction forces. ForCrowd forecasts neighboring trajectories, estimates first-contact time-to-collision (TTC), maps this first-contact TTC to risk energy using an empirically grounded law of pedestrian interactions, and differentiates this energy to obtain an anticipatory force for autoregressive rollout. Extensive experiments on real-world crowd datasets show that ForCrowd achieves state-of-the-art long-term simulation performance. It attains the lowest mean absolute error on UCY, GC, and HOTEL and ties with STDDN on ETH at the reported precision, while matching real-crowd collision levels most closely. Beyond the comparison with prior methods, our ablations attribute these gains to the forecast-to-force mechanism, demonstrating the benefit of explicitly modeling anticipation through trajectory forecasts as internal interaction signals. |
| 2026-12-09 | [Network Composition of Local Neural Operators for Predicting Power System Dynamics Across Topologies](http://arxiv.org/abs/2612.14347v1) | Zongqi Hu, Ahmed Mesfer Alkhudaydi et al. | Power system dynamic surrogate models that have an accurate dynamic safety prediction under given system topology may fail to generalize to a new topology. We propose a composition framework by using Newton iteration to overcome this gap by considering causality-aware DeepONet and composing via topology. This model is trained with local information to learn the dynamic response of grid-forming IBR and data center load, which does not rely on topology, with the input and output predicted through model and network algebraic equations. Our method is compared with Graph Convolutional Network and Graph Attention Network on IEEE 9-bus and 39-bus systems. Our method shows a higher voltage, current, and rotor angular speed deviation prediction accuracy, as well as a superior generalization capability in unseen topologies. |
| 2026-12-09 | [Chimera: Jailbreaking Text-to-Image Models via Multilingual Syllable Mixing](http://arxiv.org/abs/2612.14330v1) | Minjae Seo, Junhyuk Kang et al. | Text-to-image (T2I) models are widely used for realistic image generation, and their misuse for harmful content generation is growing. However, existing jailbreak attacks face two critical limitations against the reasoning-capable safety filters of recent T2I models: (i) limited obfuscation space and (ii) irrecoverable context loss. Substitution-based attacks leave the harmful context detectable to such filters, while multilingual attacks bypass the filters but distort the harmful context needed to generate the intended images. This paper presents Chimera, a novel multilingual jailbreaking framework that generates adversarial prompts through syllable-level mixing, which replaces each harmful keyword with a mixed form composed of syllables from multiple languages that share its underlying morphemes. Chimera also leverages image-guided adaptive search to refine language combinations until the generated image depicts every harmful keyword. We evaluate Chimera on four commercial T2I models, including Nano Banana Pro and Seedream 5.0, using harmful prompts whose original forms all fail to generate images. Chimera achieves an average attack success rate (ASR) of 83.8%, whereas existing attacks achieve only 13.2-24.9%. We further propose a layered defense combining text- and image-level filtering, which reduces the average ASR of Chimera to 10.3%. |
| 2026-12-09 | [Quantum circulant operators: a novel tool for sound source localization](http://arxiv.org/abs/2612.14310v1) | Tal Gurfinkel, Yusen Wu et al. | We present a novel quantum algorithm for Sound Source Localization (SSL) built on the framework of Quantum Circulant Operators (QCOs). This approach integrates QCOs with Quantum Singular Value Transformation (QSVT)-based regression, forming a powerful computational primitive for detection and pattern-matching tasks. By exploiting the structure of circulant operators, our method provides a significant quantum advantage over classical algorithms for estimating the Time Difference of Arrival (TDOA), the key component in multilateration-based SSL. Specifically, the complexity of computing the TDOA between two signals of length $N$ is reduced to $\mathcal{O}(\log N)$, improving upon the classical complexity of $\mathcal{O}(N\log N)$. This performance gain is especially impactful when dealing with large number of signal pairs and long sample lengths frequently encountered in practical applications. The algorithm is validated through numerical simulations and tested on real-world acoustic datasets, delivering a high-performance quantum solution to a key signal processing problem, which has broad applications, including environmental monitoring, audio surveillance, and industrial safety. |
| 2026-12-09 | [Collision Avoidance Driving Behavior Reference Models (CA-DBRMs): An emerging safety tool for ADS researchers, developers and regulators](http://arxiv.org/abs/2612.14304v1) | Johan Engström, Gustav Markkula et al. | This chapter summarizes the findings from a breakout session at the 2026 Automated Transportation Symposium (ATS 2026) on collision avoidance driver behavior reference models (CA-DBRMs). CA-DBRMs can be seen as a way to operationalize the notion of the level of safety of a competent and careful human driver, as used in the UNECE ADS Global Technical Regulation for ADS, and there is recent convergence around the idea of using CA-DBRMs to define preventable boundaries in scenario-based collision avoidance testing. The DBRM research field is relatively new, has grown rapidly, and there is still significant diversity in the approaches adopted for model development and validation. While CA-DBRMs hold great promise as a tool for ADS safety evaluation, focused research efforts as well as consensus-building initiatives like the 2026 ATS CA-DBRM breakout session are needed to bring the field to a more mature state. |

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



