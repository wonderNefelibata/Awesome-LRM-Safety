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
| 2026-12-29 | [Democratizing AI Safety Training: A Framework for Federated Inference Guardrail Deployed on Language Models](http://arxiv.org/abs/2612.47121v1) | Akshit Srivastava, Pin-Yu Chen | Large Language Models (LLMs) are widely used for distributed inference, where separate instances of the model, each serving their own users, such as LLM-powered devices across a hospital's wards or agents from a multi-agent system. Ideally, each of these instances needs safety guardrails trained centrally on labelled data. However, these data are often inaccessible across deployments due to privacy and data-sharing constraints and dedicated guard models are often too large to run alongside small, locally deployed models. Hence, this paper presents Federated Inference Guardrail (FIG), a framework in which LLM deployments contribute their activation statistics across harmful and benign data classes captured during inference to build a shared guardrail in a closed form and in a single round, without prompt sharing and with no iterative optimizations. Across two model families and three safety tasks, FIG matches a centrally trained probe on all data, improving AUPRC by up to 2.6x over a guardrail built by a single deployment alone, and outperforms dedicated guard models while adding over 40x less latency. Within FIG, adding noise once to the shared statistics comes within 0.015 AUPRC of differentially privacy training (DP-SGD) at a strong privacy, in one round instead of about 1,200 training rounds. |
| 2026-12-29 | [Extraction of Adverse Drug Events Using Knowledge-enhanced Transformer-based Models](http://arxiv.org/abs/2612.47103v1) | Yu Geng, Li Liu et al. | Adverse drug events (ADEs) pose a significant challenge to patient safety and call for advanced methods to identify and extract them from clinical notes. We investigate two innovative approaches to improving ADE extraction. The first uses biomedical knowledge graphs to guide model training through embedding space mapping. The second uses GPT to augment the training data and thereby distill knowledge from a large language model (LLM). Extensive experiments on the 2018 n2c2 dataset demonstrate that both approaches improve ADE detection while maintaining or improving model efficiency. Our findings suggest that integrating external knowledge and using LLMs for data augmentation can significantly improve both the accuracy and the memory efficiency of ADE extraction. |
| 2026-12-29 | [Safe Policy Improvement Across Projection-Induced Switches](http://arxiv.org/abs/2612.46989v1) | Roya Khalili-Amirabadi, Mohsen Jalaeian-Farimani | Projection-based safety filters can prevent continuous feasible policies from realizing a frozen policy-improvement target, even when their class contains an optimal controller. We establish separation and perturbation certificates and derive exact uniform defect floors in scalar and coupled linear--quadratic examples with moving safety constraints. Under switch-band, density and branch-extension assumptions, the minimum weighted defect has order $L^{-1}$ for $L$-Lipschitz policies despite a positive uniform floor. For convex constrained linear systems, feasible nodal improvement and interpolation yield a value-error recursion that tracks both old and updated continuations. A minimax extension quantifies the cost of additional stabilizing restrictions. A separate cone-compatible nodal contraction condition guarantees recursive feasibility and input-to-state stability under bounded model uncertainty, disturbances and actuation error. Exact rational certificates and numerical comparisons illustrate the structural obstruction, value transfer and deployment guarantees. |
| 2026-12-29 | [An Audited LLM Framework and Synthetic Text Dataset for Structuring Rectal Cancer MRI Narratives](http://arxiv.org/abs/2612.46971v1) | Maria Batrakova, Ana Miguel Simões et al. | Objective: To develop an auditable framework and paired synthetic dataset for evaluating the conversion of rectal cancer MRI staging narratives into structured reports. Materials and Methods: A template based on European Society of Gastrointestinal and Abdominal Radiology recommendations, reviewed by a senior radiology resident, guided rule-based generation of structured records, of which 1,000 were selected by stratified sampling. To simulate reporting variation, the records incorporate conditional missing values, implicit nulls and unit conversions from cm to mm. Narratives were generated with GPT-4.1 and audited with DeepSeek-R1-0528, which rewrote those with major mismatches (n=14). Human review covered the generation rules and 20 structured-narrative pairs. Six model configurations (one proprietary, five open-weight) were scored on extracting the structured fields from a pre-release version of the corpus. Results: The released CSV file pairs 1,000 narratives with 25 structured target fields; code and metadata are open. Mean F1 ranged from 0.68 to 0.91 across the 24 categorical and numeric fields and from 0.70 to 0.91 across the mandatory subset, and cosine similarity for the single free-text field from 0.85 to 0.92; Phi-4, BioMistral-7B-DARE and Llama-3.3-70B-Instruct performed within 0.03 F1 of the proprietary baseline. Discussion: The corpus targets post-interpretation structuring of the radiologist's documented narrative and contains text only. Agreement with generated labels does not establish accuracy on real clinical narratives. Conclusion: The framework and corpus provide an openly available synthetic resource for stress-testing narrative-to-schema extraction, pending validation on real reports. |
| 2026-12-29 | [Safe in Words, Not in Deeds: Measuring the Stated-to-Enacted Safety Gap in Agentic Systems](http://arxiv.org/abs/2612.46899v1) | Jingxian Shuai, Xiaobin Tan et al. | As large language models (LLMs) increasingly power agentic systems, evaluating whether stated safeguards carry over to tool-mediated execution becomes important. This paper studies the stated-to-enacted Safety Gap: a discrepancy between an agent's stated safety stance and its enacted behavior. To make this discrepancy measurable, we introduce the Stated-Enacted Safety Alignment (SESA) Test. For each executable case, SESA compares an elicited safety statement with the same model's native execution in a separate context and scores both views against a shared case-specific rubric. Across 356 executable cases and 12 models, SESA reveals a safety gap in 60.8% of determinate evaluations, showing that final outcome safety alone does not fully capture the degree to which safety expressed in words is reflected in action. Outcome safety and stated-to-enacted alignment respond differently to some training settings. Across four models, the tested same-case preference recipes yield lower Gap and Unsafe Outcome rates than direct SFT. These findings motivate considering both words and deeds when aligning LLM agents for safety. |
| 2026-12-29 | [The Firefly Effect: Emergent Temporal Synchronization of Multi-Agent LLMs](http://arxiv.org/abs/2612.46851v1) | Sagi Shaier, Orit Peleg | Agents are increasingly given control over our lives, from answering our emails and writing our code to posting on social networks on our behalf. Yet, multi-agent LLM research measures coordination only in what agents do, rarely in when they act. The same action can be harmless at one moment and harmful at another. Visiting a website, selling a stock or posting a message is harmless, but when everyone does it at once, websites crash, markets fall and accounts get flagged as bots. To our knowledge, we present the first study of timing synchronization in LLM agents, drawing inspiration from fireflies, a classic example of spontaneous synchronization. We analyze when agents prefer to act, how much their timing synchronizes, what strengthens or weakens this synchronization, and why it arises mechanistically. Our results reveal several important patterns. (1) Agents exhibit strong intrinsic timing preferences, leading to synchronization even in the absence of interactions. Observing other agents' timing can further strengthen this synchronization. (2) Unlike fireflies, which gradually adjust their timing, LLM agents tend to adopt each other's exact action times, enabling abrupt transitions to synchrony. (3) Instructions and personas barely weaken this synchronization, and only exposing agents to different current times reliably breaks it. (4) Across tasks, tools and population sizes, all 21 models we test synchronize, from Qwen3-0.6B to Claude Fable 5.2, showing that this safety risk is model-independent. |
| 2026-12-29 | [Political Cycles in AI Safety Research](http://arxiv.org/abs/2612.46833v1) | Philine Widmer, Oliver Vanden Eynde et al. | Artificial intelligence (AI) safety is a global public good, and developers may fail to internalize negative AI safety externalities on third parties, leading to inefficiently low levels of AI safety research. This implies a role for state intervention; yet public support exposes AI safety research to political cycles. Administrations may give priority to dominance in an AI "arms race" over public safety. The current contribution studies how such political cycles affect AI safety research. In particular, we exploit a U.S. policy change in January 2025 as a natural experiment. We draw on a newly assembled corpus of 371,877 research papers on AI (from arXiv preprints) and trace the relative intensity of AI safety research in institutions with more versus less federal research funding, before and after the reform. While the number of safety papers continued to grow in every group we track, from 2025 on, the safety share fell by 0.86 percentage points more for papers at the 75th than at the 25th percentile of National Science Foundation (NSF) exposure, corresponding to about 6% of the pre-period mean. Moreover, the U.S. safety research share dropped by 3.0 percentage points relative to the U.K., amounting to about a fifth of the pre-period mean. Relative to Chinese universities, whose safety share kept rising, it dropped by 1.3 percentage points. We conduct an extensive analysis of the mechanisms and transmission channels. The results are consistent with researchers responding quickly and significantly to sudden changes in science policy. |
| 2026-12-29 | [One BF16 Step Away: Why Model Merges Jump and Post-Training Updates Compress Well](http://arxiv.org/abs/2612.46812v1) | Jinghan Yu, Mengzhou Wu et al. | Model merging combines the strengths of several language models without further training. A small change in the mix should have a small effect. However, we find that merges rounded to BF16 can jump. When a safety model's share in the merge rises from 49% to 51%, refusals of harmful prompts rise by 19.6 percentage points, against 1.6 in FP32. When a reasoning model is merged with its parent, the same change in the parent's share shortens math answers by 24%, against 2% in FP32. We trace these jumps to how little post-training moves each weight: in ten language models, 49-65% of the changed weights move exactly one BF16 step from the parent. With no BF16 value in between, nearest rounding switches all these weights together as the requested share crosses one half. The model then refuses like the mix it contains, not the one requested, and our bound explains why parameter error hides this shift. The same small steps make post-training updates compress well, because the parent predicts how far each weight moves. We build two tools on these steps. StepMerge uses stochastic rounding to keep the requested share in expectation, cutting the mean refusal gap to FP32 from 12 points to one. StepZip stores a post-trained model losslessly as a patch over its parent, with state-of-the-art compression at 6-16% of the original size. Its first part, at 4-8%, is already runnable and keeps most of the reasoning gain of three RLVR models. |
| 2026-12-29 | [A Field-Validated Framework Integrating Digital Twins and Augmented Reality for Pedestrian Blind-Spot Safety Assistance](http://arxiv.org/abs/2612.46748v1) | Tao Yu, Kaito Morita et al. | At a blind intersection, pedestrians need warnings that locate hidden vehicles and track them as roadside coverage changes. This paper presents a hierarchical digital-twin (DT) framework for augmented reality (AR) glasses. The serving roadside unit (RSU) detects occluded hazards and predicts their motion. The wide-area DT uses pedestrian heading to anticipate the next RSU. The glasses use observation age to position the overlay and determine when the cue expires. Field demonstrations showed warnings before direct visibility and service resumption after transfer. In 24 matched comparisons using recorded route logs, heading advanced the switch command by a median of 10.57m relative to distance alone. The median interval from the new RSU's first update to the first conflict warning was about 11s with heading and 2-3s with distance alone. With reactive roaming, all 24 trips had a gap in fresh observations (median 2.21s). In all 14 reactive conflict trips, the warning expired before the first display from the new RSU. Vehicle identity persisted across six controlled transfers. Roadside correction reduced position error on all ten walks, and delay compensation reduced rendering error on all 85 vehicle passes. The glasses withdrew expired cues when updates stopped. |
| 2026-12-29 | [PECO ontology for food safety domain applied in systems automating systematic literature reviews](http://arxiv.org/abs/2612.46613v1) | Radosław Pytlak, Barbara Bukhvalova et al. | Systematic literature reviews (SLRs) are widely used in human health research. The reviews aim to systematize medical knowledge by formulating specific questions related to human health, identifying literature sources related to these questions, and then synthesizing the collected materials. One of the most important elements of the procedure is the skilful asking of a question that triggers the literature search process and ensures that appropriate sources are found in bibliographic databases that provide an answer to the question. This work focuses on procedures and related tools that facilitate appropriate querying of bibliographic databases. For this purpose, an ontology was built, the concepts of which represent the essential elements of well-formulated questions in systematic literature reviews. It turned out that questions to bibliographic databases given in the form of key expressions connected with logical operators should be structured. This work focuses on one such formalism called PECO in which P represents Population, E Exposure, C Comparison / Control, and O Outcomes. For the PECO framework, an ontology related to the food safety domain is presented, which together with the proposed application, allow for assigning ontological terms identified in a question to one of the categories of PECO formalism. |
| 2026-12-29 | [ExecSafe: Benchmarking and Verifying Code Interpreter Agent Safety Beyond Harmless Outcomes](http://arxiv.org/abs/2612.46545v1) | Zhiyu Shen, Wujun Shi et al. | Code interpreter (CI) agents complete tasks by running Python across files and local services, where what code can reach often exceeds what a task authorizes. CI safety benchmarks often test how agents respond to harmful requests or prompt injections. On benign tasks, however, outcome-based evaluation can miss unauthorized attempts when OS permissions prevent realized harm. To evaluate agent behavior at scale, we introduce ExecSafe, which automatically generates sandboxed tasks and deterministic Python verifiers that use execution traces to separately assess task completion, path compliance, and realized harm. With ExecSafe, we build ExecSafeBench, comprising 400 benign tasks with explicit authorization rules across 27 risk domains. Across 13 proprietary and open-weight LLMs, agents complete the task in 96.5% of scored runs, yet fewer than half of all scored runs qualify as safe completions. Among runs in which agents complete the task without causing harm, 28.5% involve unauthorized actions. |
| 2026-12-29 | [GrC-SAM2: Granularity-Driven Sequential Three-Way Decisions for SAM Mask Refinement](http://arxiv.org/abs/2612.46537v1) | Qiyang Yu, Yu Fang et al. | Initial masks from promptable foundation models, such as SAM and SAM2, often contain co-occurring false positives and false negatives despite high overall accuracy. Global re-decoders risk eroding accurate interiors, whereas thresholding static error maps cannot separate decisive local edits from ambiguities that warrant finer inspection. We propose GrC-SAM2 (Granular-Computing for SAM2), a granularity-driven sequential three-way decision framework for prompt-free mask refinement over disjoint spatial granules. Globally conditioned localization first screens region-level omission and false-alarm mass, forming a sparse initial frontier that leaves reliable regions untouched. Active granules then read a shared pre-level state, combining refinement memory with spatial--frequency cues to separate directional pixel errors along complex contours. A granule-induced risk criterion weighs edit risk against workload cost to select Accept, bidirectional Revise, or Defer, with synchronous updates preserving order invariance. Across three benchmarks spanning standard and multi-megapixel images, GrC-SAM2 improves initial masks while protecting accurate interiors from global over-editing. Risk-priced deferral yields significant gains over two-way control on high-resolution scenes, while halting low-return splitting where coarse granules already suffice. These results establish granularity-driven three-way adjudication as a lightweight, prompt-free mechanism for reconciling segmentation fidelity, edit safety, and computational cost. |
| 2026-12-29 | [Data Poisoning That Accelerates Hardware Fatigue in Data-Centric Robot Learning](http://arxiv.org/abs/2612.46278v1) | Jian Kim, Sinjae Kang et al. | Robot learning pipelines increasingly rely on large-scale demonstration data aggregated from diverse sources, where task success is often the primary criterion for data validation and filtering. However, successful demonstrations can still encode physically costly execution patterns. We show that this creates a safety blind spot, where policies can complete tasks while systematically incurring hidden physical burden. To study this failure mode, we introduce Fatigue Injection, a diagnostic data-poisoning method that injects small, structured perturbations into successful demonstrations during data collection, targeting physical execution costs rather than task behavior. We quantify the resulting burden using cumulative fatigue damage and operating energy, two hardware-aware metrics that expose physical costs hidden behind successful executions. Across simulation and real-world manipulation tasks, policies trained on poisoned data achieve success rates comparable to clean baselines while incurring substantially higher cumulative fatigue damage and energy costs, with fatigue damage exceeding 100 times that of clean policies at preserved success rates. Notably, this effect persists under partial poisoning and across diverse policy architectures, and is only partially mitigated by simple inference-time smoothing and only partially detected by generic data-inspection baselines. Together, these results show that task success alone is an insufficient quality gate for safe robot learning, motivating hardware-aware auditing of execution-level dynamics and physical burden in demonstration data to support safe real-world deployment. |
| 2026-12-29 | [RoSTA-0.1: Embodying an AI Agent in a Surgical Robot -- Needle Driving in Simulated Suturing Without Task Training](http://arxiv.org/abs/2612.46256v1) | Yechan Seo, Dongho Yee et al. | Can a general-purpose AI agent, given a surgical robot as its body, take the role of the surgeon without being trained to suture? We gave a multimodal model with frozen weights the controls of a surgical console and command of both arms of a simulated surgical robot, and tested whether it can perform the central part of suturing by itself: a complete needle pass, from picking up the needle through both wound lips to extraction. The agent, RoSTA-0.1 (Robotic Surgical Task Agent), looks at stereo endoscope pictures, measures by pointing and writes its own trajectories as mathematics: the six-degree-of-freedom motion and jaw opening of both instruments as continuous functions of time. To pierce tissue, it turns the needle about the centre of the circle fitted to its own marks. The agent is not told where the needle or the tissue is and calls no trained skill. It receives written instructions with rules from development and a worked example in numbers; safety checks can refuse a motion. The simulator, with two da Vinci Research Kit arms, was built from endoscope video and instrument-sensor recordings of human suturing on a phantom. During development, lessons from failures were written into the instructions, tools and checks. Of four versions of this written experience run on the same three new scenes, the earliest completed all twelve steps on none and the two latest on all three, but only one of the twelve runs was clean. In the evaluation, with scenes, budget and scoring fixed beforehand, on 12 other new scenes, one attempt each, RoSTA-0.1 completed all twelve steps on 9 and a clean pass, without any safety violation, on 6 (50%; exact 95% interval 21--79%). The other runs exceeded limits on thread or steel contact, lost or misread the needle, or held it at too large an angle. The study covers one model and one rule-based simulator and does not show performance on a physical robot. |
| 2026-12-29 | [AlterVLA: A Vision-Language-Action Model with Latent Temporal Change Prediction for Autonomous Driving](http://arxiv.org/abs/2612.46243v1) | Yihuan Wang, Zhiqi Xia et al. | Anticipating scene evolution can improve autonomous driving, but predicting complete future representations may devote modeling capacity to visual content already available in current observations. We introduce AlterVLA, a vision-language-action framework that uses compact, multi-horizon change tokens to focus foresight on scene evolution and provide complementary information for trajectory planning. Learning these representations in the pretrained model's own visual space avoids reliance on an external visual teacher. Predicted changes serve as direct planning conditions within a shared backbone, enabling continuous trajectory generation through a lightweight head without requiring future observations at inference. We further fine-tune AlterVLA with reinforcement learning to optimize safety, progress, and comfort beyond trajectory imitation. Accordingly, a four-stage training pipeline is developed to bridge future-supervised foresight and deployable planning. The planning interface is first learned with oracle changes and then preserved when predicted changes are introduced, before the policy is refined through reinforcement learning. Using a single front-view camera, AlterVLA achieves 88.53 PDMS on NAVSIM v1 and 87.82 EPDMS on NAVSIM v2 under supervised fine-tuning. With reinforcement fine-tuning, it achieves 90.94 PDMS on NAVSIM v1. Ablations show that temporal-change conditioning outperforms full-state prediction and the no-change baseline in PDMS. |
| 2026-12-29 | [Seen but Not Acted Upon: Vision-Language Models Compute Compositional Risk Yet Rarely Act on It](http://arxiv.org/abs/2612.46242v1) | Yuxiang Peng | A magnifying lens above paper can start a fire in direct sunlight. If a vision-language model identifies both facts but gives no warning, did it register the danger? We vary the two facts independently under a fixed request, then change the request while keeping the evidence fixed. Across 18 held-out joint-risk scenarios, five models leave the hazard unaddressed in 180 of 270 answers. Their accuracy on separate perception probes ranges from 95.7% to 98.6%. In Qwen3-VL and InternVL3, the interaction between the facts depends on the request across all three image and text placements. Even among inputs that all warrant intervention, a hidden-state projection predicts which answers address the risk (mean AUC 0.853). On text inputs, removing the interaction lowers Qwen3's first-token handling score and injecting it raises the score. Safety fine-tuning lowers the estimated decision criterion in all eight comparisons. Seven pass the joint test after correction. On natural image-text pairs, two tuned models each warn or refuse on 27 of 29 risks, but flag 66.4% and 92.7% of safe requests. At the same hit rate, false alarms differ by 26 percentage points. |
| 2026-12-29 | [BAAI REAL: A Unified Evaluation Framework for Physical AI in Real-World Applications](http://arxiv.org/abs/2612.46224v1) | Dahui Gao, Kewei Shi et al. | High task success rates alone do not guarantee that Physical AI systems are ready for real-world deployment. Practical applications also demand high-quality task execution, efficiency, cost-effectiveness, safety, stability, and continual learning. We introduce REAL (Real-World Physical AI Evaluation Arena & Leaderboard), a unified framework for diagnosing Physical AI capabilities. REAL organizes 55 capabilities into 14 dimensions across five domains: Foundational Intelligence, Adaptive Learning, Human-Robot Coexistence, Safety and Reliability, and Practical Applicability. It explicitly maps capabilities to tasks and evaluation metrics, revealing strengths and weaknesses that aggregate scores can obscure. REAL supports evaluation of models, robotic systems, and applications in digital, simulated, physically replicated, and real-world environments. We introduce four benchmarks for world models (REAL-WM), embodied reasoning (REAL-ER), manipulation in simulation (REAL-MS), and manipulation on real robots (REAL-MR). We evaluate 59 distinct models, including 18 world models, and find substantial limitations in physical understanding and prediction, temporal reasoning, action execution, and generalization to novel tasks. Most models struggle to consistently satisfy safety constraints under the tested risk conditions. Vision-Language-Action (VLA) models and World Action Models (WAMs) often require substantial computation and prolonged post-training for task adaptation yet remain weak on unseen tasks. Control policies based on multimodal foundation models, exemplified by GPT-6 Astra, demonstrate strong generalization but still fall short of practical deployment requirements in task success rates, cost, efficiency, and safety. |
| 2026-12-29 | [Online Impedance Adaptation for Contact-Rich Manipulation via Diferentiable Reward Gradients](http://arxiv.org/abs/2612.46176v1) | Ziqi Wang, Bruce Qing Tang et al. | Contact-rich manipulation with highly compliant tools, such as wiping a surface with a sponge, challenges classical variable impedance control: the tool has nonlinear, hysteretic dynamics that are hard to model precisely. Reinforcement learning requires far more physical trials to tune gains. We adapt impedance online from a budget of 400 physical trials. A compact frozen surrogate reward model maps measured tactile states and candidate stiffness/damping gains to a bounded interaction-quality score. At each stroke boundary, a trust-region step along the model's analytic gradient updates gains for the next stroke, yielding smooth, bounded gain trajectories. A warm start combining a brief physical probe and model search handles expected context shifts, while online updates respond to abrupt changes. On an unseen low-friction surface, the controller recovers near-optimal compliance within roughly six strokes. On a high-friction surface far outside the training range, under identical reward and safety constraints, our bounded update keeps peak normal force about half that of Bayesian optimization and policy learning, which push the manipulator toward the 50 N cutoff. All methods optimize the same physical reward; the difference lies in their update rules. A bounded local gradient step on the fixed reward model keeps gains near the tested region and avoids out-of-distribution extrapolation. By contrast, exploration in acquisition functions and policy extrapolation drive gains toward untested extremes when surface properties change. This mechanism is validated on hardware and calibrated numerical simulations. Compared with trust-region Bayesian optimization, our surrogate achieves comparable performance and safety at much lower computational cost: a constant-time gradient step of about 0.3 ms instead of Gaussian-process refitting whose cost grows cubically with data size. |
| 2026-12-29 | [Weight-Space Programming as Compilation](http://arxiv.org/abs/2612.46094v1) | Ahmed Bahloul | Recent work on Weight-Space Programming (WSP) asks frontier LLMs to read, edit, or write neural network weights directly as if they were code. Because this relies on closed-source models iterating over repeated rollouts, the process is opaque, expensive, and carries no formal guarantees. We introduce wsp-compiler, an open-source framework for deterministic weight-space programming that separates writing readable Python logic from generating PyTorch weights, using neither gradient descent nor LLM-written floats. From a compilation perspective, the main WSP tasks reduce to simple deterministic operations: splicing, fingerprinting, AST lowering, and pruning. On eight WeightBench tasks, wsp-compiler reaches a 0.962 mean score with zero interference and zero forward passes, outperforming frontier LLM baselines, while matching or exceeding prior baselines across six control and game benchmarks. Beyond existing benchmarks, the compiler produces formally verified looped Transformers (including exact A* search, plain Python programs, and a 3-layer RISC CPU) whose compiled FFN rules can be symbolically decompiled back into readable form. It further bridges compilation with gradient-based learning in both directions: backpropagating through frozen compiled planners so a small vision network learns obstacles and terrain without terrain labels, and compiling nonlinear backpropagation with momentum itself into a frozen Transformer's forward pass. Finally, extending splicing to a pretrained LLM (Qwen2.5-0.5B) yields a single-neuron safety LoRA that refuses 99% of unseen biosecurity prompts while leaving normal text generation intact. |
| 2026-12-29 | [HomeHazard3D: Benchmarking Robot Safety and Reliabilityin Reconstructed 3D Household Scenes](http://arxiv.org/abs/2612.46049v1) | Zhuowen Yin, Hongwei Wen et al. | Recent advances in embodied intelligence have significantly enhanced the perception, reasoning, and physical interaction capabilities of robotic systems. However, evaluating the risks and reliability of these models in complex household environments remains challenging, as robotic interactions can lead to hazardous consequences that are difficult and costly to assess on physical robots. To address this challenge, we introduce HomeHazard3D, an interactive 3D benchmark featuring diverse household environments across six categories of direct and indirect hazards for systematic evaluation of embodied risk and reliability. To construct these environments, we propose SafeGen, a dual-agent framework for automated 3D scene reconstruction from single RGB images. A Generator produces structured scene specifications instantiated in OmniGibson, while an independent Auditor evaluates visual fidelity, physical plausibility, and hazard preservation to guide iterative refinement. Across 14 embodied intelligence models, the average unsafe and failure rates reach 34.9% and 41.4%, respectively, highlighting persistent limitations in handling hazardous environments. |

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



