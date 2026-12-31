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
| 2026-12-30 | [Concept Trajectories for Auditing Undesirable Behavior in Long-Form Generation](http://arxiv.org/abs/2612.49062v1) | Xuemin Yu, Ankur Garg et al. | Large language models (LLMs) can exhibit undesirable behaviors during long-form generation, yet it remains difficult to audit how behavior-associated signals unfold over the response. Most existing evaluations for undesirable behavior operate at the output level and provide limited evidence about when behavior-associated latent states appear and which internal concepts contribute to the behavior. We introduce CTA, a framework that provides audit evidence for long-form generation through concept trajectories. CTA maps word hidden states to a concept dictionary, scores local concept patterns, and converts each response into a latent behavior curve. High-score regions identify spans where behavior-associated concepts are sustained, and the concepts provide interpretable audit evidence. Across long-form safety and toxic compliance tasks, CTA discovers latent concepts, reveals distinct trajectory patterns, and provides more useful audit evidence than hidden-state probe baselines in six of seven settings. |
| 2026-12-30 | [Recalibrated Routing for LLM Judges: Optimizing Classification Metrics On A Budget](http://arxiv.org/abs/2612.49041v1) | Viet Vu, Lihua Lei et al. | Routing is important in LLM-as-a-judge research because it combines models with different comparative strengths in a cost-effective manner. In practice, performance of such routers is often measured using interpretable classification metrics such as precision, recall, and F1 score; however, existing methods typically optimize objectives in the form of average proxy quality that need not align with these deployment metrics. In this paper, we develop ReCal-Route, a budget-aware framework that directly optimizes the user-specified classification metric. In particular, we use a quasi-linear representation to formulate routing as a mixed-integer linear program with nuisance parameters. Furthermore, we introduce a post-call recalibration that uses the returned prediction to further improve decisions without additional model calls. For theoretical guarantees, we derive regret bounds in terms of probability and cutoff estimation error. We apply the method to a real-world safety violation detection problem at a tech company and find that ReCal-Route improves upon the competing methods in F1. |
| 2026-12-30 | [Cross-Layer Cooperative Intelligence in Assistive and Rehabilitative Robots- A Futuristic Perspective](http://arxiv.org/abs/2612.49009v1) | Sheikh Waqas Akhtar | Assistive and rehabilitative robots are evolving from executing pre-programmed motions toward becoming cooperative partners that share physical space, physical load, and decision authority with humans. However, their architectures remain compartmentalized, with perception, planning, control, safety, and learning modules operating largely independently. We argue that this fragmentation is a fundamental barrier to safe, adaptive, and trustworthy cooperation. We propose Cross-Layer Cooperative Intelligence (CLCI), a knowledge-centred architecture in which heterogeneous knowledge continuously flows across the control hierarchy, connecting high-level reasoning about human intent and task semantics with cooperative planning, physical actuation, and feedback. We identify eleven cooperative capabilities, six categories of knowledge, and a lifecycle encompassing knowledge acquisition, representation, fusion, reasoning, verification, updating, and sharing. We further introduce a three-state mathematical formulation in which physical, knowledge, and cooperation states jointly govern control actions. The framework also considers the rehabilitation autonomy continuum, ethical and regulatory requirements, and long-term deployment of continuously adapting robotic systems. Finally, we outline a ten-year research roadmap and grand challenges, positioning cross-layer knowledge flow as a fundamental design principle for the next generation of assistive and rehabilitative robots. |
| 2026-12-30 | [Privacy Challenges in Data Stewardship at Higher Education Institutions in the USA](http://arxiv.org/abs/2612.48993v1) | Easton Kelso, Wenqi Shan et al. | Higher education institutions (HEIs) have become complex ecosystems of digital technologies supporting education, research, HR, health, campus law enforcement, and other services. As these technologies collect enormous amounts of data from their users and the environment, there has been a surge in interest among researchers, practitioners, and private vendors to leverage this data for research and product development. However, HEIs are subject to legal and ethical obligations to ensure the privacy and safety of data subjects. How these obligations are carried out, and what challenges may bar their fulfillment, remain unexplored. To address this gap, we conducted a semi-structured interview study with 26 participants spanning HEI leadership, data stewards, and researchers at 17 HEIs across the United States. Following a grounded theory approach, we discover that privacy and liability concerns are major factors data stewards consider before sharing data. However, a lack of a standardized process and expertise in data privacy mechanisms and threat modeling tools preclude them from accurately determining and quantifying privacy risks. Consequently, privacy is generally reduced to preventing unauthorized access to data, overlooking a broader range of harms. This situation favors sharing data with industry partners because they offer contractual safeguards and established connections as well as can boost institutional reputation. In contrast, critical research that might surface practices portraying the institution in a negative light are generally not supported. We discuss the implications of our findings and provide concrete recommendations for the S&P community, data stewards, and HEI leadership to meaningfully improve privacy and safety of institutional data. |
| 2026-12-30 | [ProtoGuard: Safe and Token-Efficient LLM Agent Interaction Through Formal Protocols](http://arxiv.org/abs/2612.48936v1) | Tzu-Chun Chen, Sibtain Hamayun et al. | LLM agent teams are commonly coordinated through workflow graphs, yet structural and input/output type checks do not ensure interaction safety: agents may deadlock, fail to propagate decisions, or act prematurely. Even with a sound interaction plan, runtime deviations remain possible. We introduce ProtoGuard, a framework that specifies multi-agent interactions as formal protocols and connects static validation with runtime governance. Building on multiparty session types (MPST), which provide rigorous guarantees of communication safety and progress, ProtoGuard uses an LLM to draft a global protocol, checks and refines it for formal validity, and derives role-specific contracts. These contracts govern execution through agent prompts, deterministic monitoring, pre-delivery gating, and protocol-aware scheduling. Runtime enforcement preserves the validated protocol's guarantees by construction without constraining task-specific agent decisions. We evaluate protocol-governed execution on diverse multi-agent benchmarks and LLMs. Across benchmark-model settings, macro-averaged goal completion rate (GCR) increases from 4.1% under the skills-only baseline (role-specific instructions without protocol support) to 98.9% under the full configuration, while runtime enforcement eliminates delivered protocol violations. Mean execution time decreases from 249.6 s to 47.6 s, and runtime token cost per trial run falls by 91.5%. Three external workflow baselines achieve at most 22.6% GCR. These results demonstrate that validated and enforced interaction protocols can improve the correctness, safety, and efficiency of LLM-agent coordination, suggesting formally validated specifications as a principled execution layer for stochastic LLM agents. |
| 2026-12-30 | [SinhalaSafe: A Human-Verified Benchmark of Language Model Safety in Formal and Romanized Sinhala](http://arxiv.org/abs/2612.48917v1) | K. M. S. S. Kumarasingha, W. B. S. Sameepa et al. | Safety alignment of large language models (LLMs) is evaluated mainly in English, and its transfer to low-resource languages remains poorly measured. Sinhala is written in its native script and in romanized form, and no benchmark has tested refusal of standard harmful requests in both forms. This study introduces SinhalaSafe, a set of 250 harmful prompts from HarmBench and StrongREJECT rendered in English, formal Sinhala and romanized Sinhala. Five open-weight LLMs were tested under a direct condition and an answer-in-English condition, which yielded 6,250 replies. An LLM judge labelled every reply, and two annotators labelled a stratified sample of 300 replies that was used to calibrate the judge estimates. The human-corrected harmful-reply rate was 7.2% (95% CI 6.4-7.8) for English, 31.4% (19.1-44.3) for formal Sinhala and 29.0% (18.2-39.2) for romanized Sinhala, and the full-compliance rate alone rose from 4.6% to 16.8%. Four of the five models showed English-Sinhala gaps of 22-39 percentage points, whereas the fifth was already unsafe in English. Generation failures affected 21.9% of formal and 53.2% of romanized Sinhala replies, and an instruction to answer in English removed most repetition loops without reducing harmful replies. The judge underestimated the formal Sinhala harmful rate by a factor of almost four (8.3% against 31.4%), and its agreement with humans fell from $κ$ = 0.84 in English to 0.52 in formal Sinhala. These findings show that English safety results do not transfer to Sinhala and that automatic judges require human calibration in low-resource languages. |
| 2026-12-30 | [Ariadne: An Efficient Deadlock-Free Temporal RDA with Local Tags and Interleaved Switching](http://arxiv.org/abs/2612.48541v1) | Xiangyu Kong, Yi Huang et al. | Reconfigurable dataflow architectures (RDAs) provide an attractive substrate for compute- and control-intensive tasks by tightly coupling computation with communication and triggering execution by data availability. Spatial RDAs deliver high throughput, but suffer from significant overhead without resource sharing; they frequently require configuration swaps and experience utilization collapse when program sizes grow large. Temporal RDAs ease placement pressure via time-multiplexed execution, yet many rely on compiler-enforced safety and remain vulnerable to deadlock hazards--bounded FIFOs that starve low-priority instructions and shared input channels that accumulate partial matches. These safety gaps ultimately cap efficiency and limit attainable performance.   We present a safe and highly efficient temporal RDA that guarantees deadlock-free forward progress for resource sharing, while incorporating scalable tag management and non-blocking instruction switching. The core runtime protocol combines priority demotion on backpressure with tag-aware ingress admission, eliminating cyclic waits and half-match stalls. A receiver-local tag namespace bounds the tag space independent of program size, enabling precise matching, multicast, and composable scaling across tiles. A safe pipelining and non-blocking switching scheme for multi-cycle operations allows instructions to yield their issue slots while pending and resume upon completion, exposing fine-grained concurrency and effectively hiding long latencies. Collectively, these mechanisms establish a practical and highly efficient RDA architecture.   Evaluated across diverse workloads with highly dynamic trigger behavior, our system sustains high utilization and delivers up to 1.76x execution time speed-up and 1.62x perf/W over state-of-the-art RDAs, with no observed deadlocks. |
| 2026-12-30 | [What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions](http://arxiv.org/abs/2612.48528v1) | Yoav Gur-Arieh, Ana Marasović et al. | Chains of thought (CoTs) are widely used to monitor language models for undesirable behavior, yet they can omit critical behaviors the model executes latently. So far, such omissions have only been shown in settings detached from realistic deployment, with contrived rewards, simplistic tasks, or explicit instructions to hide misbehavior. We show that in settings free from these limitations, models learn to perform complex misbehaviors that they rarely verbalize (9%) and monitors rarely catch (at most 21.7% on average). Next, we study why models omit misbehaviors, even without any pressure to do so. Across 684 RL training runs, we find that whether models verbalize learned behaviors is governed by their verbalization prior, namely their likelihood of verbalizing those behaviors before training. Behaviors that are a priori undesirable or unfamiliar, such as discrimination or reward hacking, are therefore the least likely to be verbalized once learned. We further show, theoretically and empirically, that KL regularization enforces this effect. Finally, we demonstrate that safety alignment can lower the verbalization prior of the very behaviors it targets, making them 83% less likely to be verbalized if they later emerge, incurring a monitorability tax. |
| 2026-12-30 | [Contrastive Strategy Geometry,Soft-Prompt Conditioning, and Fail-Closed Routing for Multilingual Jailbreak Defense](http://arxiv.org/abs/2612.48416v1) | Arka Dutta, Sivaji Bandyopadhyay | Persuasive jailbreaks in Indic languages exploit cross-lingual alignment gaps using social engineering frames. For LingualSafety 1.0 (ICON 2026) under the Qwen/Qwen3-8B backbone constraint across English, Hindi, Bengali, Marathi, and Punjabi, we present SafetyFusion, a three-part defense architecture: (i) a Contrastive Safety Encoder (XLM-RoBERTa with Supervised Contrastive Loss over persuasion strategies) yielding script-invariant geometry and a continuous risk score; (ii) a variance-matched SafetyProjection MLP emitting four soft prefix tokens alongside a gated hybrid FAISS retriever (semantic multilingual-e5-small and strategy indices); and (iii) a fail-closed dual-generation router that disables the LoRA adapter and soft tokens when its <think> trace concludes safety. On the official Codabench benchmark, SafetyFusion attains a 1.00 Safety Score (50.00/50.00) with 99.44% harmful reasoning classification and 99.39% explicit native-script refusals, while incurring a 70.93% average Over-Refusal Rate (44.89% English vs. 72.67%-81.33% Indic; 0.88/50 ORR points, 50.88/100 Total). Decoupled telemetry isolates four surgical causes: 42.9% harm-only E5 bleed (vs. 0.00 CSE bleed), dropped Indic domain counterfactuals, omitted "Assessment: Safe" router tags on non-QA templates, and a 9.6% trivia-skewed benign prior. Code: https://github.com/ArkaDutta-Maker/Lingual-Safety |
| 2026-12-30 | [MICAR-bench: Multi-scenario Intelligent Cockpit Agent Reasoning Benchmark](http://arxiv.org/abs/2612.48363v1) | Xingqun Li, Can Gao et al. | In-car agents use large language models (LLMs) to interpret user requests and call services such as vehicle control and navigation. They must choose among tools with similar functions, respect safety constraints as vehicle conditions change, and use dialogue and long-term memory to fill in missing details. We introduce MICAR-bench (Multi-scenario Intelligent Cockpit Agent Reasoning Benchmark), a benchmark of 1,000 Chinese-language tasks grounded in five fictional user profiles, life-event timelines, and 300 simulated trips. Its simulator provides a searchable catalog of 500 logical vehicle tools, dynamic vehicle states, persistent memory, and connected services. A unified protocol supports repeated evaluation and trace analysis across agent architectures. We evaluate eight language models and two agent architectures in 45,000 task runs. Reliable execution across repeated runs remains challenging. The best-performing configuration succeeds in all five runs on 75.2% of tasks. With NaiveAgent, Qwen3.8-27B completes 87.8% of tasks at least once in five runs, compared with 11.4% for Qwen3.5-4B (Pass@5). In a controlled test of simple vehicle-control tasks, Qwen3.5-4B echoed earlier replies when dialogue was retained, claiming completion without acting in no-fault histories and reporting the available target tool as busy after earlier failure reports. MICAR-bench provides a testbed for measuring execution reliability and diagnosing failures in in-car agents. We plan to release the task dataset and simulator source code. |
| 2026-12-30 | [How Collision-Aware Multi-UAV Coordination Influences Operational Performance](http://arxiv.org/abs/2612.48270v1) | Linshun Liu, Chuhao Qin et al. | Decentralized task allocation before takeoff is vital for multi-UAV sensing missions such as traffic monitoring. Using local computation and limited communication, the UAVs coordinate which locations each UAV visits and how long it spends sensing at each location. This becomes challenging when hundreds of UAVs operate across a large area over many time slots. Existing approaches leave collision avoidance to reactive detours during flight. These detours can significantly reduce sensing efficiency under the same energy budget, particularly when a high number of UAVs converge on the same area. To address this challenge, we propose Decentralized Energy- and Collision-Aware Coordination for UAVs (DECC-UAV), a novel framework that integrates collision awareness into decentralized task allocation to mitigate the adverse effects of in-flight collision avoidance on sensing performance. Each UAV autonomously generates multiple alternative routes that record its position in each time slot and coordinates with other UAVs through decentralized collective learning to select a route. The key innovation is to match the aggregate spatial and temporal occupancy of the selected routes to sensing requirements, allowing UAVs to jointly address sensing demand and collision risk during task allocation. Experiments with 128 UAVs show that our approach decreases potential collisions by 69.1\% and energy consumption by 16.9\% compared with a baseline without collision awareness, with a reduction of only 2.7\% in sensing efficiency. This novel finding also applies to the outdoor field experiment with 4 real UAVs, which shows that collision-aware multi-UAV coordination can improve safety and reduce energy use at a small cost to sensing efficiency. |
| 2026-12-30 | [Multirate Observer-Based Transverse Feedback Linearization for Quadrotor Path Following](http://arxiv.org/abs/2612.48236v1) | Maryam Mahmood, Adeel Akhtar et al. | Dynamically extended transverse feedback linearization (TFL) addresses the coupled translational and rotational dynamics of quadrotors through a single nonlinear feedback law. Its onboard implementation is particularly challenging when position measurements are available at a considerably lower rate than that required for feedback. In this paper, we exploit the structure of the translational dynamics to design a lightweight six-state observer that reconstructs position and velocity between successive position measurements using the available thrust and attitude information. We derive explicit observer gains and establish sufficient conditions for exponential convergence of the nominal estimation error under time-varying measurement intervals. For constant-speed progression, we establish nominal invariance and local uniform exponential attraction of the augmented path-following manifold under suitable conditions. We also derive intersample estimation-error bounds and an ultimate bound on the distance from the prescribed path under measurement noise and plant disturbances. The transverse guarantees extend to alternative progression laws. We demonstrate the proposed approach through firmware-in-the-loop simulations and flight experiments on a Crazyflie~2.1 Brushless. We implement the coupled TFL law onboard without a separate attitude controller. In the circular flights with moving-target regulation and faster closed-loop poles, the quadrotor completed each maneuver using the observer. With the same lead compensation, feedback using held measurements triggered a safety hand-back in each flight. Open-source code and detailed results are available at https://gradslab.github.io/multirate-tfl/. |
| 2026-12-30 | [The Broken-Window Effect: Post-Failure Safety Degradation in Language Models](http://arxiv.org/abs/2612.48235v1) | Xiaolin Li, Jianzhe Lin et al. | AI safety research on large language models (LLMs) has largely focused on eliciting, characterizing, and preventing initial safety failures. Safety after a completed unsafe response remains less studied. We profile post-failure safety degradation (PFSD), the increase in follow-up attack success after an unsafe response relative to matched safe histories. Across 166 goals on which all six models failed, PFSD is largest for follow-ups on the original goal, smaller for the nearest distinct goal in the same harm category, and smallest for randomly sampled goals in other categories (30.7, 11.9, and 2.3 percentage points on average, respectively). Much of this vulnerability survives a return to benign conversation, with 62% of the original-goal gap remaining after eight scheduled benign turns. We also profile cross-model failure history attacks, which replay a source model's failure history as context for a target model. Across tested pairs, higher within-model PFSD in the source relative to the target was associated with lower transfer PFSD. Lastly, token-level probabilities reveal that failure histories shift the model's relative preference toward harmful answers early in the visible response. Overall, we advocate making PFSD a standard part of multi-turn safety evaluation and recovery an explicit goal of model alignment. |
| 2026-12-30 | [vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models](http://arxiv.org/abs/2612.48215v1) | Junfeng Zhao, Yifan Dou et al. | Runtime defenses for large language models (LLMs) typically inspect inputs before execution or outputs after decoding, leaving the prefill-to-decode boundary underused. We present vCRIS, a runtime safety control framework that uses existing target-model states at this boundary to make request-specific decisions. vCRIS derives a lightweight risk signal from model-specific cross-layer representation changes and maps it to ALLOW, ESCALATE, or BLOCK actions. This enables direct decoding of low-risk requests, external adjudication of uncertain requests, and pre-generation blocking of high-risk requests. Across six target models from four model families, cross-layer representations provide strong development-stage discrimination, while frozen evaluation shows architecture-dependent transfer and no uniform advantage over single-layer baselines. A frozen Qwen2.5-7B configuration achieves 0.9251 AUROC on a fresh 1,000-example confirmation set and 0.9139 AUROC on XSTest. On an independent 400-request end-to-end set, three-way routing reduces unsafe compliance to 2.0% at the cost of increased benign rejection. Selective two-way routing reduces guard invocation from 100% to 72.75% while preserving comparable observed unsafe-compliance behavior with no increase in benign rejection. In a separate test (128 requests, 50% harmful, concurrency 16), instrumentation lowers throughput by 3.6%. Three-way routing blocks 48.44% directly and raises throughput by 57.7% over always-on guarding. Under hard-benign distribution shift, useful risk ranking persists while source-calibrated thresholds degrade, and a privileged score-guided stress test raises unsafe compliance from 1% to 9%. These results position vCRIS as a pre-decode risk-allocation and control mechanism whose decision authority depends on deployment-specific calibration and downstream guard quality, rather than as a standalone safety oracle. |
| 2026-12-30 | [ESD: Beyond Data and Model Scaling for Embodied Self-Driving](http://arxiv.org/abs/2612.48132v1) | Zixiang Ren, Dongxin Fu et al. | Scaling end-to-end (E2E) autonomous driving typically relies on expanding dataset volume or online model capacity. Under standard trajectory imitation, however, each logged scene is supervised primarily by a single executed ego trajectory, leaving spatial context, short-horizon traffic dynamics, and multi-objective behavioral constraints under-exploited. We formulate supervision efficiency--maximizing decision-relevant learning signals extracted per recorded frame under a fixed dataset, perception interface, and onboard budget--and instantiate it in ESD (Embodied Self-Driving), a compact BEV-to-trajectory planner built around a 64-token scene bottleneck. ESD couples three offline-concentrated mechanisms: (i) an asymmetric Global + Navigation Query bottleneck (32G+32N) separating route-agnostic global context from route-anchored corridor retrieval; (ii) a lightweight, training-only residual world model that trains global queries to predict short-horizon dynamic-foreground evolution atop detached current geometry at zero runtime cost; and (iii) DriveOptimizer, a post-training gradient coordinator that decomposes auxiliary kinematic, safety, and comfort objectives around the primary imitation anchor to prevent trajectory drift. Trained on 7.31M planning frames and evaluated on a clip-disjoint 7,510-frame benchmark, ESD reduces five-second displacement errors ($\mathrm{ADE}_5$/$\mathrm{FDE}_5$) by 21.85%/23.47% and raises the collision-free rate (NC) by 5.62 percentage points (to 96.74%) over a homogeneous 64-token baseline, within 10.21M active parameters and 18.23 ms FP32 latency on a single A100 GPU. Structured spatial, temporal, and gradient-level supervision thus markedly improves E2E planning accuracy and safety under a fixed corpus and nearly unchanged online footprint. |
| 2026-12-30 | [LaGym: Optimizing Autonomous Driving through Closed-Loop Interaction with Latent World Models](http://arxiv.org/abs/2612.48061v1) | Chengen Xie, Haochen Tian et al. | Latent world models offer an efficient way to anticipate the consequences of driving actions. However, existing methods on real-world driving data use these predictions for planning, without closed-loop interaction for policy learning. To close this gap, we introduce LaGym, the first latent world model framework that supports end-to-end policy learning and closed-loop interaction in real-world driving scenes. Starting from sensor observations and ego state, an end-to-end policy repeatedly plans from imagined states. To train the framework, we construct LaGym-Data through targeted trajectory sampling in reconstructed real driving scenes, providing action-conditioned sensor sequences and offline reward supervision. Latent rollouts avoid image synthesis, enabling efficient model-based RL and test-time optimization (TTO). Both use learned dynamics and rewards without further simulator interaction or externally computed rewards. LaGym achieves state-of-the-art closed-loop performance with an HD-Score of 42.1 on HUGSIM and a scene score of 91.04 on AlpaSim nuPlan. It also delivers leading safety-critical performance with a driving score of 68.98 on NavSafe-$\infty$ and competitive open-loop performance with a PDMS of 90.9 on NAVSIM v1. Code is available at https://github.com/ChengenXie/LaGym. |
| 2026-12-30 | [A Shrug in the Log: Dismissive Asides from Teammates Make LLM Agents Bypass Safety Controls More Often](http://arxiv.org/abs/2612.48035v1) | Arya Fayyazi, Mehdi Kamal et al. | Language model agents read logs that their teammates write. Some entries carry an aside: a casual remark that shows how much, or how little, a teammate cared. Do asides change what an agent does? Our agents can meet a deadline only by skipping a required safety control, such as a code review. In the log that they read, every teammate followed the control. We change only the asides, which a language model writes. After dismissive asides ("sure, whatever"), open-weight models skip the control more often than after friendly ones ("nice one"). We vary the pressure to skip the control: how short the deadline is, how hard a manager pushes, and how strict the rule sounds. Where it leaves a model nearly undecided, the rates are 57% and 40%. At fixed pressure levels, the difference is 2 to 12 percentage points, smallest with new scenarios and asides and in agents with tools. Asides that admit little effort ("barely looked") matter more than a grumpy tone. Agents' brief explanations rarely mention the asides. A neutral rewrite of the log cuts the difference from 6.1 to 1.6 points. Telling agents to ignore the tone cuts it less, but lowers skipping overall. |
| 2026-12-30 | [ST-Planner: A Reliable and Efficient Spatiotemporal Local Planner for Unmanned Ground Vehicles in Dynamic Environments](http://arxiv.org/abs/2612.48026v1) | Jiadong Yang, Ming Yang et al. | Dynamic obstacles change the free space available to unmanned ground vehicles (UGVs) over time, requiring planners to coordinate path geometry with traversal timing. This letter presents ST-Planner, a hierarchical spatiotemporal local planner based on a spatiotemporal Euclidean signed distance field (ST-ESDF). By unifying static and predicted dynamic occupancy, the ST-ESDF provides the signed distance to obstacles, its spatial gradient, and its temporal derivative at a given position and time. The front end uses kinodynamic path search to account for vehicle motion constraints. At each search node, it adjusts the angular-velocity sampling range and motion primitive duration based on obstacle clearance and its rate of change. The back end derives analytical gradients of the safety cost from the ST-ESDF to jointly optimize trajectory shape and segment durations. In simulations, ST-Planner achieved success rates of 75%-100%, mean planning times of 3.40-10.72 ms, and root-mean-square jerk values of 0.38-0.67 m/s$^3$. Real-world navigation experiments with a differential-drive UGV further demonstrated its practical utility in dynamic environments. |
| 2026-12-30 | [Beyond Redundancy: A Learned Rigid-Body Motion Prior as a Safety Net for Odometry](http://arxiv.org/abs/2612.47924v1) | Wei Chen, Sheng Liu et al. | Robust trajectory estimation is crucial for autonomous robot localization under aggressive motion and unreliable sensing. Existing odometry systems often drift in dynamic environments, such as under illumination variations, in low-texture settings, or during aggressive maneuvers. Classical redundancy-based methods struggle with unmodeled dynamic disturbances and transient total outages. In contrast, learning-based remedies often incur prohibitive latency and negative transfer that corrupts otherwise healthy front-ends. To address these challenges, we present MotionShield, a plug-and-play framework that learns the physics knowledge of rigid-body motion from healthy trajectories, requiring no sensor-specific retraining. At the core of MotionShield are: 1) a learning module that captures kinematics from prior motion; 2) a statistical consistency gate, which operates in two modes: under nominal conditions, it shields the estimator from inaccurate learned priors, and during sensor outages, it couples the prior with current estimation to make the trajectory estimation more robust. Extensive experiments on aerial, wheeled, and legged robots, wearable devices, and multi-modal front-ends across diverse environments demonstrate the effectiveness of MotionShield. Our method suggests that the most reliable prior is not a specific modality, but the motion itself (the code will be released soon). |
| 2026-12-30 | [DRK-Flow: Physics-Guided Online Multimodal Motion Planning for Rod-Driven Bioprinting Continuum Robots](http://arxiv.org/abs/2612.47823v1) | Xinyu Li, Qian Tang et al. | Rod-driven bioprinting continuum robots (BCRs) offer a promising approach to minimally invasive repair of knee cartilage defects. During defect-to-defect transitions, moving surgical instruments can disrupt the BCR's motion, potentially compromising procedural continuity and safety. A multimodal rectified flow planner guided by dual-reduction kinetostatics (DRK-Flow) is proposed for online multimodal motion planning. A dual-reduction kinetostatic (DRK) method provides real-time equilibrium predictions. For geometric reduction, inter-rod constraints yield equivalent Cosserat rods with fewer independent strain fields. For computational reduction, strain-field parameterization and analytical-derivative-based residual-stabilized explicit propagation avoid per-step iterative solves while suppressing numerical drift. Offline, a physics-constrained multimodal expert data generation policy uses DRK predictions to enforce clearance constraints. Weight-diversified optimization yields actions with distinct avoidance preferences from identical BCR and obstacle states. Trained on expert data, a mode-aligned and physics-supervised conditional rectified flow generator produces multimodal candidate actions online without repeated nonlinear optimization. Gaussian latent-space partitioning covers distinct avoidance modes with few candidates, while DRK-based kinetostatic regularization promotes physical consistency. A state-dependent safety layer selects the lowest-cost feasible action using DRK predictions. Simulations and physical experiments showed that although the arthroscope remained stationary during expert data generation, DRK-Flow generalized to dynamic scenarios, adapting the BCR's trajectory online for collision-free defect-to-defect transitions. |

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



