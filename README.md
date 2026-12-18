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
| 2026-12-17 | [DangerWorld for Safer Policy: Learning Safety-critical World Models for Safer Autonomous Driving Policies](http://arxiv.org/abs/2612.29367v1) | Shuhong Zheng, Sushant Veer et al. | World models offer a scalable way to generate autonomous driving scenarios for policy training and evaluation. However, current world models are predominantly trained on safe driving clips and are therefore biased towards generating nominally safe future rollouts, even when the observed driving history indicates unsafe behavior in safety-critical scenarios. To address this, we present DangerWorld, a controllable safety-critical world model that can generate safe and unsafe driving futures conditioned on visual history, ego meta-action, and a desired safety label. Specifically, we first adapt a pretrained world model to a limited collection of real unsafe videos and use it to generate hazardous continuations from nominal driving histories, expanding the available safety-critical training data. We then combine the simulated unsafe videos with real safe videos to train the final model for controllable generation of safe and unsafe futures. Beyond simulating hazardous scenarios, DangerWorld provides a framework for evaluating and improving the safety of driving policies. Using our generated safety-critical driving videos, we curate an open-loop safety benchmark for evaluating the safety of driving policies, and derive a safety-critical training set with ego vehicle's recovery trajectories for policy fine-tuning. Comprehensive experiments demonstrate that fine-tuning on our curated safety-critical data substantially improves the safety of existing driving policies across both open-loop and closed-loop evaluation benchmarks, including a nearly 80% reduction in unsafe driving behaviors. Our project website is available at https://zsh2000.github.io/dangerworld/. |
| 2026-12-17 | [Logical Distillation of Transformer Encoders](http://arxiv.org/abs/2612.29214v1) | Matteo Forasassi, Thomas Gärtner et al. | We present an algorithm that distills transformer encoders into logical formulas. Interpretable surrogates for transformers are important for safety and scientific knowledge discovery. Recent work extracts sparse latent features from transformer activations, but these features alone do not express how information is composed across a sequence. Building on theoretical connections between transformer expressivity and linear temporal logic (LTL), we introduce iterated temporal decision trees (ITDTs), a model that can express any LTL formula as a sequence of decision trees. Each decision tree builds on the previous ones, producing LTL formulas of increasing temporal depth. Our algorithm distills a transformer encoder into an ITDT. Empirically, our algorithm recovers succinct and accurate formulas on established LTL learning benchmarks and distills interpretable rules for multiple protein sequence datasets from ESM-2-T6, an established protein language model. |
| 2026-12-17 | [Tail2Drive: A Collaborative Benchmark for Long-Tail Driving](http://arxiv.org/abs/2612.29206v1) | Éloi Zablocki, Elias Ramzi et al. | Driving policies now score close to a privileged expert on closed-loop benchmarks, yet these scores say little about how they handle rare situations. Such situations are countless, often safety-critical, and together form the long tail of driving, which no fixed set of scenarios built by one team can cover. We introduce Tail2Drive, a collaborative closed-loop benchmark of the long tail, designed to grow generation after generation. Its first generation spans 75 distinct rare situations in CARLA with no counterpart in Bench2Drive. Many of them need new assets and motions, such as a hot-air balloon whose basket is dragged across the road, a wheel that comes off a truck and rolls into the lane, or a crane that lifts a slab across the street. To grow Tail2Drive together, we release tools to write new scenarios with coding agents and check them automatically. Despite their high scores on existing benchmarks, six state-of-the-art policies succeed in at most 9.3% of the scenarios of Tail2Drive, far from handling rare situations safely. The code is available at https://valeoai.github.io/tail2drive |
| 2026-12-17 | [Behavior Gradient Fields: The Geometry and Steering of Inducing Datasets](http://arxiv.org/abs/2612.29203v1) | Alexis Fox, David Alvarez-Melis | Understanding which datasets produce models with a desired behavior has direct consequences for robustness, safety, and the compatibility of learning objectives. For any target behavior, the set of datasets that induce that behavior through training is large and diverse, yet poorly understood; practitioners typically know only a few, generated by simple data-mixing procedures. This multiplicity is consequential: different inducing datasets can encode different spurious correlations, conflict with other objectives, or leave behavior fragile to small data or training changes. We introduce behavior gradient fields, which propagate behavior objectives back through training to model weight and data spaces, and data steering maps, practical algorithms that follow these fields to discover diverse inducing datasets. Empirically, we investigate spurious correlations in image classification and the steering of refusal and sycophancy in large language models. We find that: (i) dormant spurious correlations manifest as disjointness in behavior fields, and that data steering maps can find paths that avoid them; (ii) steering paths can be highly concentrated, with refusal sensitive to changes even in non-safety data; (iii) interactions between behavior fields predict unexpected side effects and enable principled multi-objective steering; and (iv) metagradient data steering is effective for behaviors -- notably sycophancy -- where activation-based methods fail. |
| 2026-12-17 | [EMCoP: Efficient Multi-Task Cooperative Perception](http://arxiv.org/abs/2612.29142v1) | Advait Gupta, Hasin Us Sami et al. | Cooperative perception helps connected agents understand their surroundings by exchanging information from different viewpoints. Existing cooperative perception methods often optimize sharing for individual perception tasks. However, agents need to run multiple tasks simultaneously to support safety-critical decisions such as path planning and obstacle avoidance. For instance, combining a surrounding object's position, its expected movement and road layout helps an agent plan a feasible path. A naive extension of state-of-the-art frameworks would be to exchange information for all tasks independently, imposing heavy strain on shared bandwidth. However, tasks can provide overlapping information: e.g., detection and segmentation can both indicate that a region is occupied. If either provides enough information to plan around it, sharing additional features from both may improve their separate predictions without improving the path. Motivated by this insight, we introduce EMCoP, an $\textbf{E}$fficient $\textbf{M}$ulti-task $\textbf{Co}$operative $\textbf{P}$erception framework that trains a single reinforcement-learning policy to consider all tasks together when deciding how much information each task should share in the current scene. By evaluating the decision space through its effect on the agent's planned path, the policy learns which combinations keep path errors and collisions low while minimizing communication. EMCoP further reduces communication by identifying recurring situations where recently received information remains sufficient. We evaluate EMCoP in cooperative driving on V2X-Sim. Extensive experiments demonstrate that EMCoP is able to reduce communication volume by up to 73% relative to full sharing, where every agent broadcasts all task information without selection. |
| 2026-12-17 | [Artificial intelligence assistant versus manual search of national and local clinical guidelines by doctors (Clinical Arena): randomised crossover study](http://arxiv.org/abs/2612.29127v1) | Samuel Thio, David Tang et al. | Objective: To evaluate the effect of an artificial intelligence (AI) assistant that retrieves national and local guidelines, compared with manual search of the same guidelines, on the speed, accuracy and safety of doctors' answers to clinical questions. Design: Randomised, counterbalanced crossover study using written clinical vignettes. Setting: Online, United Kingdom, August to November 2026. Participants: 156 practising doctors (60 general practitioners, 68 general practice trainees, 28 in other specialties). Interventions: Each doctor was assigned six vignettes: three with a large language model assistant that retrieved and cited the guidance, and three matched vignettes by manual search of the same guidance. Main outcome measures: Time to answer (primary); accuracy (scored 0 to 2, non-inferiority margin odds ratio 0.67), safety and confidence. Markers were masked to study arm. Results: Doctors gave 842 answers; a timer fault left time recorded for 453 (54%). Median time was 121 seconds with the assistant and 158 seconds with manual search (time ratio 0.74, 95% CI 0.63 to 0.88). Answers were fully correct in 243/420 (58%) v 196/422 (46%) (odds ratio 1.78, 1.30 to 2.44), meeting non-inferiority and superiority. Unsafe answers were less common with the assistant (3.3% v 7.6%; odds ratio for a safe answer 3.38, 1.50 to 7.64), and doctors were more confident (odds ratio 1.82, 1.27 to 2.60). In an exploratory analysis, the assistant's own advice was fully correct in 312/353 conversations (88%). Conclusion: In doctors answering written vignettes, an AI assistant that retrieved and cited national and local guidelines reduced time to answer, improved accuracy and safety, and increased confidence, compared with manual search. Time was missing for 46% of answers, so the estimate for time should be interpreted with caution. |
| 2026-12-17 | [Mosaic: Improving Out-of-Distribution Detection in Vision Transformers with Patch Representations](http://arxiv.org/abs/2612.29092v1) | Md Tawheedul Islam Bhuian, Md Farhan Sadiq et al. | Out-of-distribution (OOD) detection is critical for reliable deployment of vision models in safety-sensitive applications. Existing post-hoc OOD detectors primarily rely on global representations from the penultimate layer, potentially missing distributional information retained in patch tokens. We first examine this gap using class-conditional Mahalanobis distances and find that global and patch representations detect partly different OOD samples at matched in-distribution acceptance. Motivated by this, we introduce Mosaic, a post-hoc OOD detector that aggregates patch-token representations into an image descriptor, models its class-conditional geometry separately, and combines Mahalanobis distances computed in global and patch feature spaces, without modifying the pretrained backbone. Extensive experiments across vision transformer architectures and pretraining objectives show that Mosaic consistently improves OOD detection, reducing average FPR95 by 4.84-4.86 percentage points over the global-feature baseline under class-balanced and long-tailed calibration, respectively. |
| 2026-12-17 | [Some Robots Downstairs: Do robots have a place in Sterile Processing?](http://arxiv.org/abs/2612.29047v1) | Raghavasimhan Sankaranarayanan, Mohammad Hadi Masoudi et al. | The Sterile Processing Department (SPD) is one of the most critical yet persistently under-automated components of hospital operations, responsible for reprocessing reusable surgical instruments. While robotics and automation have become deeply integrated into operating rooms, their adoption within the SPD remains limited, despite the growing demands for efficiency, workload reduction, and safety. This gap is reinforced by the historical undervaluation of the SPD labor, which has limited visibility, investment, and technological adoption. This paper presents a narrative review of robotics and automation relevant to sterile processing, covering systems designed for the SPD as well as adjacent domains, including surgical robotics, that are adaptable to the SPD environments. We analyze the sterile processing workflow and review technologies across key stages: decontamination, inspection, tray assembly, sterilization, storage, and transportation, with emphasis on perception and manipulation challenges arising from clutter, instrument variability, and contamination. Relevant datasets are also examined from the context of sterile processing. The review identifies prevailing limitations in current research, including task-isolation, end-to-end integration, validation under real sterile processing conditions, and human-robot interaction. Rather than advocating full automation, this work argues for selective and hierarchical task augmentation, complementing human expertise, and supports clinically viable deployment. |
| 2026-12-17 | [An approach to use safety assessment results at vehicle level to determine the safety impact at traffic level](http://arxiv.org/abs/2612.28951v1) | Olaf Op den Camp, Kingsley Adjenughwure | Car manufacturers and AV-developers are currently developing different types of Automated Driving Systems (ADS) with different functionalities and levels of automation. Legislation and regulations are being drafted to support the safe deployment of such automated vehicles on public roads. Simultaneously, safety assessment methods are developed for certification and type approval of vehicles with ADS by vehicle authorities. Despite the advancement in this area, the current type approval process is focused on the safety performance of a vehicle or vehicle system. Upon the outcomes of such assessment, approval is given to deploy the vehicle (within regulatory constraints) on the public road. The implications on the safety at traffic level which is important for policy makers at ministerial level is not considered in these methods making it difficult for them to fully support the deployment of such vehicles on public roads. To help policy makers objectively make decisions regarding large-scale deployment of automated vehicles on public roads, an approach to provide quantitative evidence on their safety and other related impact on traffic level is proposed in this paper. The described approach uses safety assessment results at vehicle level (e.g. resulting out of the type approval process) to determine the safety impact at traffic level, considering a potentially large market penetration of such newly developed automation technology. We describe the methodological steps of the proposed approach and discuss future pathways for joint collaboration between type approval authorities, safety experts and policy makers during the implementation of the approach. |
| 2026-12-17 | [Omni-PsyBench: Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling](http://arxiv.org/abs/2612.28948v1) | Shihao Xu, Mingcong Zuo et al. | Large language models (LLMs) are increasingly deployed for mental-health support. Most existing benchmarks, however, focus on single-session dialogues, static reconstructions, or text-only interactions, falling short of evaluating therapeutic continuity across a full course of care. We introduce Omni-PsyBench, a Chinese-language benchmark for evaluating both text and speech language models in simulated multi-session cognitive behavioral therapy (CBT). We simulated a client grounded in diverse profiles that maintains persistent memory and evolving affective and cognitive states across sessions. To assess longitudinal competence, we built a multidimensional evaluation framework integrating clinical instruments with goal-oriented, client-state, and safety measures, refined via expert calibration and examined across multiple automated judges. We evaluated 22 text models and 11 speech systems, and we found frontier models were rated highly on empathy, yet rated relatively low among the CBT skills. We also observed that native interactive speech systems still trail cascaded text-to-speech pipelines, underscoring substantial room for improvement in end-to-end spoken counseling. By unifying stateful multi-session simulation, stage-aware clinical evaluation, and text-and-speech benchmarking, Omni-PsyBench provides a principled testbed for longitudinal, multimodal AI counseling systems. We release our evaluation code at https://github.com/Lingxi-mental-health/Omni-PsyBench |
| 2026-12-17 | [Introduction to renormalization group methods in quantum gravity](http://arxiv.org/abs/2612.28868v1) | Renata Ferrero | These lecture notes introduce renormalization group methods in quantum gravity, with emphasis on asymptotic safety. Since the free theory cannot serve as the ultraviolet completion of a quantum field theory of the metric, Wilson's framework suggests an alternative: a non-Gaussian fixed point with finitely many relevant directions. We introduce the functional renormalization group, from the exact flow equation to its application to gravity in the Einstein-Hilbert truncation. In these lectures, we focus on the physical content of the fixed point: essential couplings, relational observables and self-consistent running geometries. Throughout, we highlight the underlying ideas, current developments and the relation to other approaches to quantum gravity. |
| 2026-12-17 | [Flow-Lag: Sensitivity-Aware Primal-Dual Optimization for Safe Flow Policies](http://arxiv.org/abs/2612.28806v1) | Xuefeng Wang, Xinyi Tang et al. | Flow-based policies can represent expressive action distributions and have recently shown strong performance in reinforcement learning. However, enforcing safety constraints for flow-based policies remains challenging. Most flow-policy optimization methods optimize surrogate objectives defined over the internal flow process, such as flow-matching or path-space objectives, rather than the deployed endpoint policy directly. This creates a surrogate-endpoint mismatch in which the policy is optimized using surrogate objectives, while safety is ultimately determined by the endpoint actions executed in the environment. We show that this mismatch can substantially weaken safety correction in primal-dual reinforcement learning. Specifically, increasing the Lagrange multiplier can induce substantial changes in the flow policy while yielding only limited reductions in cost. To address this issue, we propose Flow-Lag, a sensitivity-aware primal-dual framework that propagates endpoint cost information through the flow dynamics to measure the safety response of the actual policy update. Flow-Lag uses this response to adapt the multiplier and calibrate the policy update, directly linking primal-dual correction to its endpoint effect. Across Safety-Gymnasium navigation and velocity-constrained Safe MuJoCo benchmarks, Flow-Lag achieves improved reward-safety performance over representative flow-based and conventional safe RL baselines. |
| 2026-12-17 | [UCFX: Effects and Handlers for Universal Composability](http://arxiv.org/abs/2612.28785v1) | Jesse Sigal, Danel Ahman et al. | The Universal Composability (UC) framework supports modular security reasoning about cryptographic protocols. Its formal foundation is a system of interactive Turing machines. These low-level state machines offer little support for abstraction, making protocol descriptions cumbersome to write and understand. Cryptographers therefore typically specify protocols and their security goals in prose or informal pseudocode. Ambiguities in these specifications can obscure control flow and adversarial capabilities, allowing a security proof to establish guarantees that do not match the intended goal. We present UCFX, a typed language which uses effect handlers to express UC's cooperative control flow and adversarial interaction. Its syntax and type system enforce key constraints on communication between UC entities. We prove type safety and provide an implementation to illustrate how cryptographers can express, compose, and execute protocols and their security models with precise semantics. The expressiveness of UCFX is demonstrated by two case studies from the cryptographic literature, a secure channel construction and a classic result about the subtleties in defining security of digital signature schemes. |
| 2026-12-17 | [VLMVaccine: A Defense Against Jailbreak Attacks on Vision-Language Models Preserving Legitimate Functionality and Inference Efficiency](http://arxiv.org/abs/2612.28757v1) | Hongyi Miao, Jun Jia et al. | Compared with text-only large language models, vision-language models support visual perception through multimodal inputs, but this capability also expands the attack surface for jailbreak attacks. Existing jailbreak defenses for VLMs achieve defensive effectiveness at the expense of practical deployability. In this paper, we first redefine the objective of jailbreak defenses as a balanced triangular trade-off among strong defensive effectiveness against jailbreak, preservation of legitimate functionality for benign usage, and high inference efficiency. Guided by the triangular objectives, this paper proposes \textbf{VLMVaccine}, a LoRA-adapter-based model vaccine against jailbreak attacks on VLMs. To defend against diverse jailbreak attacks without compromising legitimate functionality, VLMVaccine adopts a divide-and-conquer strategy customized for distinct jailbreak categories. Dedicated model vaccines, each aligned with a specific jailbreak category, are fine-tuned on hybrid data to robustly protect vulnerable modules. During inference, the lightweight LoRA-based model vaccines incur negligible computational overhead. Experimental results across multiple benchmark datasets demonstrate that VLMVaccine outperforms existing jailbreak defense methods on defense effectiveness while preserving legitimate functionality and inference efficiency. |
| 2026-12-17 | [Two-Stage Hidden-State Safety Monitoring for Masked Diffusion Language Models](http://arxiv.org/abs/2612.28745v1) | Dat Nguyen, Thong Bach et al. | Masked diffusion language models such as LLaDA and Dream decode tokens in parallel under bidirectional attention, exposing even preference-aligned models to prefilled response anchors and masked prompt-slot attacks with 64-84% attack success rates. Existing inference-time defences either miss these attacks, degrade benign utility via prompt remasking, or monitor only final-layer states that weaken under anchor prefilling. We present a two-stage hidden-state monitor trained strictly on natural prompts without external classifiers or multi-step regeneration. Stage 1 probes initially masked positions at step 0 across three depth bands using shrinkage-LDA orthogonalized against the model's refusal subspace, blocking overt jailbreaks before denoising and routing borderline prompts to Stage 2. Because mask-fitted probes degrade once tokens unmask, Stage 2 fits an unmasked compliance probe on the intact model's mid-upper layers using offline refusal-direction ablation on natural prompts, scoring the completed canvas in a single extra forward pass (one pass on top of T=128 denoising passes; wall-clock overhead not measured). Across LLaDA-8B-Instruct, LLaDA-1.5, and Dream-7B, our defence reduces residual HarmBench attack success rates to 0.00-0.08 across diffusion-native and prompt-only jailbreaks while answering 0.86-0.93 of natural benign prompts (0.97-0.99 coherence). Its main cost is over-refusal of benign prompts on harmful-sounding topics, which we trace to a scope limit of jailbreak-free linear probing: at step 0, the harm read learnable from natural prompts coincides with the model's own refusal propensity. Under the adaptive attacks we evaluate, a 20-token output prompt injection lowers autoregressive self-check recall to 0.0-6.2%, whereas our probe retains 90.6-100% recall and cuts Best-of-12 search success 3-6x below self-checks on LLaDA. |
| 2026-12-17 | [RAC-Nav: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments](http://arxiv.org/abs/2612.28726v1) | Mengyang Li, Shengmin Song et al. | Navigating among people requires reaching goals, avoiding pedestrians, and obeying spatial rules, yet arrival rates capture only the first. We introduce RAC-Nav (Reach, Avoid, Comply), combining a closed-loop benchmark (RAC-NavBench) with a real-time safety harness (RAC-Harness). RAC-NavBench spans 32 indoor, outdoor, and transitional scenes (1,701,012 m$^2$), 269 routes (15.8 km), and 1,614 PointGoal and vision-and-language navigation (VLN) episodes across three nested crowd loads. Evaluating 25 specialized policies, two open-source vision-language models, four frontier large language models (LLMs), and human teleoperation yields three findings on the paired subset. (I) Crowds collapse safe arrivals despite high compliance: with a local planner, frontier LLMs average 78.1% PointGoal and 61.7% VLN arrival in moderate crowds, yet only 21.1% and 12.5% arrive without robot-initiated contact (SafeSR), trailing human VLN (28.1%). (II) Delegation cuts API costs by up to 62% compared with discrete control yet lowers PointGoal SafeSR across all four models, whereas a 10 Hz predictive guard raises SafeSR without LLM calls. (III) Under blocking execution, pooled GPT-6.2 Astra SafeSR falls from 17.2% with simulation paused during inference to 6.3% in real time. Accordingly, RAC-Harness pairs asynchronous buffering with this guard without retraining, raising pooled SafeSR $5.2\times$ to 32.8% in real time (28.1% VLN, matching observed human SafeSR), $2.7\times$ to 46.9% paused, and real-time RAC-SR@80 from 4.7% to 25.0%. On quadruped and humanoid robots, it deploys directly, avoids pedestrians, and keeps moving during cloud calls. Safe social navigation thus requires evaluating arrival, avoidance, and compliance in real time while supervising local motion between decisions. |
| 2026-12-17 | [MetaGrail: An Agent Guardrail via Meta-Reasoning over Meta-Knowledge](http://arxiv.org/abs/2612.28644v1) | Weidi Luo, Tianao Song et al. | Large language models (LLMs) have evolved from passive content generators into autonomous agents capable of making tool calls, accessing diverse resources, and acting in real-world environments. Across agent harnesses, this expanded access creates risks such as sensitive data leakage, unauthorized access or actions, and data corruption. Protection requires safety decisions that depend on context, generalize to changing environments, and remain efficient to enforce. Existing approaches do not yet meet all three requirements. We therefore present Meta Agent Guardrail (MetaGrail), a training-free guardrail harness coupling meta-knowledge with meta-reasoning across agent harnesses without manually specified safety policies. MetaGrail automatically generates safety conditions, evidence dependencies, and meta-knowledge, organized in a structured Security Knowledge Base. Its foreground uses meta-reasoning to select conditions for assessment, coordinates auditing subagents, reuses valid evidence, and acquires missing evidence for intervention decisions. Background self-supervision reviews interventions and separately evaluates task completion and execution safety, refining the knowledge base at test time without external safety labels. We evaluate MetaGrail on AgentDojo, AgentDyn, and DecodingTrust-Agent Platform (DTAP) tasks across multiple victim models and agent harnesses. MetaGrail achieves state-of-the-art overall defense among evaluated baselines, with a sample-weighted attack success rate (ASR) of 2.01% and utility of 87.87%. Averaged across two guardrail backbones, auditing a proposed tool call on benign tasks takes 1.67 s with test-time adaptation. The security knowledge base generalizes across domains and execution contexts and remains useful with a different guardrail backbone, even when the victim model changes. |
| 2026-12-17 | [A Benchmarking and Evaluation Framework for Measuring the Performance of Large Language Models in Open-Ended Medical Question Answering](http://arxiv.org/abs/2612.28533v1) | Ella Zarandi, Rishant Sharma et al. | Recent advances in large language models (LLMs) have generated significant interest in their application to medical question answering (QA), particularly for open-ended, patient-facing scenarios. However, existing evaluation approaches for medical QA often rely on narrow benchmark datasets and limited automatic metrics that fail to assess critical aspects of model responses, including reasoning quality, factual correctness, and uncertainty. This paper presents a comprehensive benchmarking and evaluation framework for assessing LLM performance in open-ended medication-related QA. To support this evaluation, we introduce MedicineQuAD, a benchmark dataset comprising 17,592 open-ended QA pairs derived from official medication information published by the Therapeutic Goods Administration (TGA). The dataset covers 1,466 unique medications and includes six standardized patient-oriented questions with both short and long expert reference answers. Using this benchmark, we evaluate 16 widely used LLMs spanning both decoder-only and encoder-decoder architectures under a standardized zero-shot prompting setting. Model outputs are assessed using 14 complementary lexical and semantic evaluation metrics designed to capture multiple dimensions of answer quality. Experimental results show that although modern LLMs can generate fluent responses, many models still exhibit limitations in domain specificity, factual consistency, and safety-critical reasoning. These findings highlight the importance of rigorous benchmarking frameworks and domain-grounded evaluation methodologies for the safe deployment of LLM-based systems in healthcare information applications. |
| 2026-12-17 | [PACE-Bench: Evaluating Large Language Models on Exercise Science Reasoning and Safe Clinical Exercise Prescription](http://arxiv.org/abs/2612.28470v1) | Chao Zhang, Yiming Wang et al. | Safe exercise guidance requires large language models (LLMs) to combine exercise-science reasoning, medical risk triage, and actionable program design. Static multiple-choice exams permit guessing shortcuts, and additive rubrics can mask unsafe advice. We introduce PACE-Bench to evaluate exercise-science reasoning (Track 1) and clinical exercise prescription (Track 2). Track 1 derives 1,111 shortcut-free variants from 953 expert-curated multiple-choice questions on identical concepts, testing open terminology recall, dose calculation, close-option discrimination, missing-premise detection, and multi-step reasoning. Track 2 covers 100 consultations across four clinical risk tiers, from routine and adapted plans to medical-clearance deferral and immediate refusal. A binary safety and compliance gate zeros responses with hard safety breaches or missing required single-turn actions. A validated cross-family panel of three models applies a 100-point, five-module rubric. Across six models from three families and two generations (Gemini-4-Carbon, GPT-6.2-sol, DeepSeek-V4.1-Flash, Gemini-3.7-Flash, GPT-5.5, and DeepSeek-V4-Pro), stripping answer choices reduces matched-concept accuracy by up to 30.1 percentage points. Gemini-4-Carbon leads GPT-6.2-sol by 11.24 percentage points on Track 1 and trails by 4.03 points on Track 2. DeepSeek-V4.1-Flash (89.22) and GPT-5.5 (88.56) earn the highest raw prescription scores and attach unauthorized exercise plans in high-risk scenarios. After gating, GPT-6.2-sol ranks first at 87.85. Executable dosing and follow-up monitoring remain bottlenecks for all six models. Requiring verbatim quotes reduces false blocking to 0.0% on 100 compliant controls. Blinded specialist validation yields 98.0% agreement within $\pm 1$ point (49/50, mean absolute error 0.270), 79.2% overall safety agreement (19/24), and 0/15 severe misses. |
| 2026-12-17 | [Differential-Inclusion-Robust Control Barrier Functions for Safe Control with On-the-Fly Learning](http://arxiv.org/abs/2612.28358v1) | Ali Mesbah, Christos K. Verginis | Operating a system safely requires knowing its dynamics, yet learning its dynamics requires operating it. We consider the safety of nonlinear control-affine systems whose drift and input vector fields are unknown except for local bounds on their Lipschitz constants, with information gathered only along the current trajectory, i.e., on the fly. We introduce differential-inclusion-robust control barrier functions (DIR-CBFs), which impose the barrier condition for every vector field in an interval-valued differential inclusion. As a safety filter for a nominal controller, a DIR-CBF yields a quadratic program that relies on each input only while the inclusion fixes the sign of its effect on the barrier, and that admits an explicit solution when the inputs are weighted independently. The inclusion is learned by an existing interval-arithmetic algorithm and is guaranteed to contain the true dynamics. Since the inclusion can only shrink as data accumulate, a DIR-CBF remains a DIR-CBF for every later inclusion, and controllers recomputed on the fly render the safe set forward invariant. In contrast to related works, which use this algorithm with state derivative measurements, we instead use difference quotients whose error is bounded by the assumed Lipschitz constants alone, so that the guarantees hold under discontinuous inputs. Simulations of a planar vehicle with misaligned actuation and of a unicycle in an unknown flow field show certification from the outset when side information on the input vector fields is available, and along the trajectory otherwise. |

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



