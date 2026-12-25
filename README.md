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
| 2026-12-24 | [DemenCare: Caregiver-Centric Metrics and Pilot Evaluation for Informal Dementia Caregiver Support](http://arxiv.org/abs/2612.41344v1) | Tyler Morris, Carter Whitworth et al. | Informal caregivers of persons with Alzheimer's disease and related dementias often need timely, practical, and emotionally supportive guidance, yet existing large language model (LLM) evaluations for healthcare primarily emphasize clinical correctness, retrieval faithfulness, or general text quality. These criteria are necessary but insufficient for dementia caregiver support, where a response may be factually accurate while still being too abstract, emotionally insensitive, difficult to understand, or unrealistic for home-based care. We introduce DemenCare, a caregiver-centric evaluation framework with pilot human evaluation for assessing LLM-generated educational support for informal dementia caregivers. DemenCare defines ten metrics across five categories: safety, actionability, empathy, clarity, and grounding. We conduct two human rating studies comparing peer-written and LLM-generated answers to informal caregiver questions. The results show that AI-generated responses generally receive higher ratings than sampled peer-written responses on most dimensions. Additionally, we find that grounding alone does not guarantee stronger empathy, redirection, or crisis-sensitive support. In particular, retrieval-augmented generation (RAG) answers score higher than baseline LLM answers on reading level and are otherwise rated similarly, with no gain in empathy or redirection. DemenCare provides a literature-informed candidate metric set, an operational scoring rubric, and pilot evidence about its use for developing and auditing AI systems for informal dementia caregiver support, without implying readiness for autonomous clinical deployment. The present evaluation covers 45 answers spanning 25 unique caregiver questions and should be read as hypothesis-generating rather than as a comprehensive benchmark. |
| 2026-12-24 | [When Can a Disconnected Agent Act? Budgeted Policy Leases and Safe Abstention Under Stale State](http://arxiv.org/abs/2612.41317v1) | Muralidhar Kurni, Ramesh Krishnamaneni | An AI agent may plan offline without current authority to invoke tools. We study sound authorization under stale policy state using timebounded, authority-enforced predicate commitments (policy leases), not cached verdicts. Budgeted lease selection maximizes weighted certifiable ALLOW and DENY decisions under a flexibility floor; this objective is distinct from action continuation. For independent policy modules with tree-shaped task interactions, adaptive channel-factored inference (ACFI) computes exact messages while retaining feasible signature correlations. We establish exactness, structural complexity and certificate language boundaries. In nine synthetic configurations (108 timed runs), four exact solvers agree on root exact budget tables within each configuration. In one dense binary case semantic ACFI takes 50.25 ms versus 477.39 ms for explicit direct interface quotient (9.50-fold), but a matched factored kernel takes 30.84 ms. In a separate scripted-tool-proposal simulation (720 proposals across three episodes), budgeted leases certify 92 ALLOW and 183 DENY decisions with zero false authorizations under enforced commitments. Stale-cache authorization returns 136 false allows under paired attempted updates; blanket fail-closed admits none. The deny weighted episode yields no certified allows, exposing the difference between certification and continuation. Leases block 13 of 78 attempted policy updates. These results characterize a conditional authorization gate, not endto-end agent safety: no LLM, production agent, real tool execution or physical device is evaluated |
| 2026-12-24 | [Scalable Deterministic and Agentic Investigation of FAERS Pharmacovigilance Safety Signals in Hematologic Cancers](http://arxiv.org/abs/2612.41316v1) | Hossein Sholehrasa, Xuan Xu et al. | The FDA Adverse Event Reporting System (FAERS) supports large-scale post-marketing safety surveillance, but conventional disproportionality methods produce thousands of drug-event associations requiring further investigation. We present a scalable framework that combines deterministic signal detection, multidimensional evidence profiling, and agentic investigation with external scientific evidence. We processed approximately 20.7 million FAERS reports using a Parquet-DuckDB architecture. Stage 1 detects candidate associations using the reporting odds ratio (ROR), proportional reporting ratio (PRR), and empirical Bayes geometric mean (EBGM). Stage 2 evaluates six dimensions: temporal reporting, therapeutic-class consistency, disease context, comedications, patient severity, and FDA labeling. Stage 3 uses two coordinated large language model agents to integrate these findings and assess evidence from PubMed and ClinicalTrials.gov, with deterministic validation and targeted self-correction. Across myeloma, leukemia, and lymphoma, the framework investigated 5,223 candidate signals; 5,220 (99.9%) completed investigation and passed automated validation. External evidence supported 41.3-43.5% of core drug-event associations, and 42.4-46.2% of signals had at least one supported contextual component. External support was negligibly correlated with disproportionality strength. Cross-model comparison showed greater consistency in core association assessments than in individual evidence components. These results demonstrate the feasibility of scalable, reproducible, evidence-grounded agentic investigation that complements statistical signal detection. Code: https://github.com/hosseinsholehrasa/FAERS-Agentic-Investigation |
| 2026-12-24 | [Beyond target-score optimization: safety-gated recursive self-improvement of clinical AI agents](http://arxiv.org/abs/2612.41292v1) | Suyang Xi, Songtao Hu et al. | Recursive self-improvement lets artificial intelligence agents rewrite their own programs and the procedures that generate those rewrites. In clinical decision-making, however, an edit that corrects one decision can break others, and a rising target score cannot reveal whether the editing procedure has improved or patches have merely accumulated. Here we present ClinEvolve, in which a sandboxed meta-agent repairs executable clinical decision programs from observed failures and rewrites its own repair program, accepting each change only if it passes prespecified safety gates on held-out patients. Across 2,400 patients with acute abdominal conditions, ClinEvolve reduced treatment-guideline errors from 32.6% to 23.3%, with the proportion of patients given newly incorrect decisions (10.1%) close to the rerun variability of an unchanged agent (9.7%). Removing the safety gates and version archive yielded larger target gains but nearly doubled this proportion. After every evolved task program was deleted, the self-modified repairer still reduced treatment-guideline errors in a fresh agent by 10.5 percentage points, compared with 7.3 for the original repairer, and retained its advantage on a different model backbone. A repairer that improved itself using feedback from 64 patients also outperformed the original on diseases withheld from evolution. Lineage-guided search, which selects versions by their descendants' gains rather than their own scores, outperformed greedy search, and both repairers improved task success in an independent electronic health record environment. Clinical self-improvement should therefore be judged by what each edit breaks and whether the editing process itself improves, not by target-score gains alone. |
| 2026-12-24 | [Safely Optimal: Pure Exploration in Bandits with Unknown Linear Constraints](http://arxiv.org/abs/2612.41198v1) | Udvas Das, Achraf Azize et al. | In sequential decision-making tasks, such as adaptive clinical trials, we aim to identify a reward-maximising policy over possible decisions while abiding by safety and resource constraints, which might not be known a priori. We study these problems in terms of identifying a safe and optimal policy with a fixed confidence level in the multi-armed bandit setting, where pulling each arm yields correlated, noisy reward and cost signals. First, we characterise the statistical instability of exactly identifying the safely optimal policy. Then, we derive information-theoretic lower bounds for identifying a safe and $ε$-optimal policy for unstructured and linear bandits with multiple linear constraints. These results significantly extend the existing lower bound on identifying the unique best arm under a single constraint. Next, we design a lower-bound-driven algorithmic framework, PRUNE, that plugs in the sequentially estimated reward and cost means in the lower bound, and solves it for sampling and stopping with safely optimal recommendations. Finally, we prove that PRUNE is $δ$-correct and, for unstructured Gaussian bandits with unknown linear constraints, asymptotically optimal up to the discretisation of its answer set: its expected stopping time matches the lower bound of a grid of answers of mesh $η$, which converges to the lower bound as $η\to 0$, without assuming a unique easiest answer. |
| 2026-12-24 | [Strategic UAV Traffic Management For Inter-Operator Systems](http://arxiv.org/abs/2612.41175v1) | Yan-Wei Chen, Li-Hsing Yen et al. | The growing low-altitude economy makes unmanned aerial vehicle (UAV) operations pivotal to urban mobility, yet sharing airspace among competing operators poses a challenge to commercial privacy. While centralized strategic management ensures flight safety, a single cost model cannot satisfy operators' distinct commercial preferences. This study proposes a two-tier decentralized strategic management aligned with the FAA's concept of operations. Operators plan locally via a cooperative heuristic shaped by their own commercial preferences, while a service provider arbitrates cross-operator conflicts through a rule-based protocol without observing those preferences. In a city-scale simulation with three heterogeneous operators, no uniformly imposed weight profile under centralized management can satisfy all operators, whereas the decentralized one satisfies each. To our knowledge, this is among the first frameworks in which operators generate trajectories under their undisclosed commercial objectives while cross-operator conflicts are blindly arbitrated, thereby bridging engineering feasibility and commercial viability for future UAV traffic management. |
| 2026-12-24 | [ForeGuard: Task-Grounded Predictive Multimodal Safety for Embodied Agents](http://arxiv.org/abs/2612.41074v1) | Bohao Liao, Boyu Deng et al. | Embodied agents follow natural language instructions by repeatedly observing and acting on their surroundings. External messages can distort an agent's interpretation of its task, and each action changes what the agent sees and does next. Existing safeguards often overlook the distinct relationships among modalities that determine each risk. Predictions based on fixed action sequences also miss how agents respond to future observations. We introduce ForeGuard, a task-grounded framework for predictive multimodal safety. ForeGuard combines two complementary views of text, action-conditioned spatial queries, and goal-guided visual matching to assess prompt injection, task conflict, collision, and incorrect stopping. To anticipate the consequences of a proposed action, ForeGuard alternates between a world model that predicts observations and a copy of the agent's own policy that chooses subsequent actions. Current observations determine which actions may proceed. Predictive warnings let the agent reconsider its plan. Across four agents on UAV-ON, ForeGuard detects some hazards in advance, reduces mean collision and incorrect stopping rates under attack, and improves mean task success both with and without attacks. |
| 2026-12-24 | [PhysBarrier-WM: Division-Free Polytope Control Barriers, Stateless Antithetic Dithering, and Structure-Preserving Online World Models](http://arxiv.org/abs/2612.41052v1) | Lngel Kyo | GPU-parallel controllers for contact-rich manipulation face three coupled failure modes. Planners exploit deterministic 4-bit quantization staircases to hallucinate reward. QP filters stall under divisions and warp divergence. Meanwhile, fixed-model barrier shields lock up when contact wrenches shift.   We present PhysBarrier-WM, a three-layer control and safety-shield architecture. Stateless subtractive antithetic dithering removes 4-bit bias without mutable RNG state. A division-free Primal-KKT polytope discrete control barrier filter (DCBF) runs in one Triton kernel with zero divisions and zero FP64 false negatives across 400,000 HiGHS-audited polytopes. It runs 15.03x-15.19x faster than torch.compile PGD-64, 11.3x faster than GPU IPM QP, 47.7x-171.0x faster than 8-core C OSQP, and 835.4x-3,329.8x faster than 8-core HiGHS. Across ROCm and CUDA, 1 kHz graphs hold 0.075-0.115 ms p99 (B=1); R=1 FP32 controls confirm 0.0 MiB Layer 2+3 VRAM. A causal compliant world model adapts contact residuals while keeping the one-step object-control Jacobian identically zero (B_obj = 0).   On 3D ManiSkill3 holdouts, PhysBarrier-WM hits 82.3% OOD safe success (0.39% penetration). A 10-seed audit confirms 76.6% bore entry and 67.3% safe success on OOD peg insertion (10/10 wins vs. 10.3% without adaptation). Disturbance-consistent ISSf and 4-DoF SE(3) coupling resolve 3D epilogue lockup, cutting 6.5-12.0 N penetration up to 78.3% and rescuing 1.5 mm clearance 20.6x (0.94% to 19.27%). Across 150 GPUDrive_mini scenes, it cuts reactive failures 3.0x (32.00% to 10.67%, 0.4781 ms p99). It shields frozen Diffusion and Flow-Matching policies without retraining (matching 30.47%/30.63% nominal expert rates), winning 3/3 Diffusion OOD loads via geometric DCBF while exposing bilateral rigid-wall DOB chatter. 1 kHz MuJoCo and pydrake loops hold 0.000 mm overshoot (+1.952 mm margin) via velocity lookahead. |
| 2026-12-24 | [You Can't Be "Unbiased" on a Moving Train: The Framing of Consensus in Truth Validation Frameworks on Online Platforms](http://arxiv.org/abs/2612.40940v1) | Aishik Saha | Fact-checking is increasingly framed by global conservative/reactionary movement(s) as fundamentally opposed to 'freedom of expression', and therefore a form of censorship. Big Tech platforms, like Meta, that already interpret Trust & Safety operations as an 'Expense Centre' have directly sought, not only to dismantle fact-checking mechanisms, but directly charge fact checkers with obstructing free speech. On the other hand, while Community Notes are often celebrated as more participatory and aligned with principles of free expression, closer scrutiny of their design and operation reveals significant limitations. Drawing upon 17 interviews with fact-checkers based in India and Kenya and their own bias mitigation strategies, this paper interrogates the assumption that consensus equates to neutrality and examines how such algorithmically enforced agreement reconfigures notions of credibility and objectivity on global social media platforms. By situating the Community Notes model within broader debates on bias, neutrality, and epistemic authority, particularly as articulated by Big Tech companies and collaborative initiatives like the International Fact-Checking Network (IFCN), we argue that the pursuit of "unbiased" moderation paradoxically entrenches dominant linguistic and ideological hierarchies. The study calls for a more contextual and pluralist understanding of truth-validation processes, especially in the Global South, where structural asymmetries in participation continue to shape the contours of online discourse. |
| 2026-12-24 | [How Can Existing Lab Instruments Become Self-Driving? A First Look at KVM-Based Computer-Use Agents](http://arxiv.org/abs/2612.40874v1) | Masatoshi Hanai, Ryo Ishikawa et al. | Self-driving laboratories aim to accelerate scientific discovery by letting AI plan and run experiments in a closed loop, which requires every instrument to be controllable by software. Existing laboratories often fall short of this requirement, because many of their instruments are operated only through a GUI for human use. The instrument PC, which runs the GUI, is kept offline and cannot accept additional software. In this work, we explore computer-use agents that operate an instrument PC entirely from outside through an IP-KVM (keyboard, video, mouse). Because the agent only observes the HDMI output and sends USB keyboard and mouse events, nothing is installed on the instrument PC. To evaluate these agents, a large language model (LLM) generates tasks from software manuals, and an LLM judge decides from the recorded actions and screens whether each run succeeds. Our preliminary evaluation covers 459 basic tasks, each a single documented operation, in three applications (Gatan Microscopy Suite, PPMS MultiVu, and Micro-Manager). Even with no skills or instrument-specific tools, a bare model already succeeds on more than 90% of these basic tasks in every application (Claude Opus 5.5: 94.2-96.8%; GLM-5.3-Flash: 64.6-84.9%). These early results show that basic operation is already accurate, due to the agent's capability in computer use and its sufficient scientific knowledge. The remaining challenges are high-level tasks, the cost of a run, safety, and live instruments with real-time operation. |
| 2026-12-24 | [Attention-Guided Multimodal Physiological Signal Fusion Network for Driver Cognitive Workload Recognition](http://arxiv.org/abs/2612.40852v1) | Wenzhuo Liu, Yifan Duan et al. | Driver cognitive workload recognition is crucial for driving safety and intelligent driving assistance systems. Multimodal physiological signals provide a promising approach for cognitive workload assessment by directly reflecting human drivers' internal cognitive states. However, multi-scale spatio-temporal variations in physiological signals and temporal asynchrony across modalities limit the modeling of cognitive workload-related information (e.g., short-term fluctuations, long-term temporal dependencies). To address these issues, we propose an Attention-Guided Multimodal Physiological Signal Fusion Network (AMPF-Net), which utilizes EEG, ECG, EDA, and gaze for end-to-end driver cognitive workload recognition. The proposed network consists of two key components: Global-Local Spatio-Temporal Feature Extraction Backbone (GL-STFB) and Round-Robin Cross-Attention Fusion Module (RCFM). GL-STFB extracts workload-related features through multi-scale spatio-temporal modeling and cross-scale interaction. RCFM employs a round-robin cross-attention mechanism to select and align complementary cross-modal features at different time steps, improving the quality of fused features. We evaluate the proposed method on the public CL-Drive, CLARE, and ADABase datasets using both 10-fold and leave-one-subject-out cross-validation. Experimental results show that AMPF-Net achieves state-of-the-art performance under multiple modality combinations. The code is available at https://github.com/Wenzhuo-Liu/AMPF-Net. |
| 2026-12-24 | [Planck-Scale Higgs Criticality Points to a TeV-Scale $B-L$ Sector and Resonant Leptogenesis](http://arxiv.org/abs/2612.40851v1) | Jan H. Kwapisz, Paweł Przybyła et al. | If the Higgs quartic nearly vanishes at the Planck scale, as asymptotic safety suggests, the Higgs mass is predicted. In the minimal $B-L$ model, the new gauge coupling lowers it by 1.5 GeV. This brings it within $2σ$ of the measured value only for $g_{B-L}\approx 0.36$, near its upper limit, and a top Yukawa coupling $3σ$ below its central value. The new particles lie at the 10 TeV scale, so thermal leptogenesis has to be resonant. The $B-L$ gauge coupling keeps the heavy neutrinos near equilibrium, yet in the unflavored approximation, some spectra yield a baryon asymmetry of the observed magnitude. |
| 2026-12-24 | [Are Images Necessary for Visual Safety Alignment?](http://arxiv.org/abs/2612.40825v1) | Langqi Yang, Tianhang Zheng et al. | Visual safety alignment for vision-language models (VLMs) typically relies on safety training images. Text-only training, by contrast, is widely assumed to transfer poorly to visual inputs without extra mechanisms to bridge the modality gap between vision and text. Here we present two findings that motivate us to rethink this assumption. First, we find that text specifies safety-relevant conditions more reliably than images. As safety rules evolve, a textual description can be updated precisely through simple modifications, whereas retrieved or generated images usually omit or distort critical safety details. Second, the query format gap seems more important than the modality gap in the VLM representations of safety queries. For queries with equivalent content, a text input and an image input with a similar format have closer representations than two inputs of the same modality with different formats. Based on these findings, we propose Text-based Visual Safety Alignment (TVSA), which retains safety-relevant information in text and organizes the training data to match the format of visual safety queries. To improve safety while preserving normal responses to benign requests, TVSA applies a balanced Kullback-Leibler (KL) objective to the language decoder through low-rank adaptation (LoRA). The entire alignment process requires neither safety training images nor explicit modality-bridging mechanisms. We evaluate TVSA across three VLM families and four visual benchmarks against three representative image-based baselines. Trained on text alone, TVSA reduces attack success rates from 8.59-35.05% to 0.34-1.37% and can achieve a safety rate of 91.79-92.90% even when risks appear solely in images. Across all three models, TVSA achieves a better balance between safety and avoiding over-refusal than all three baselines while largely preserving the general visual capabilities of the base models. |
| 2026-12-24 | [Acceptance of Autonomous Mobile and Humanoid Service Robots in Application Contexts: The Role of Trust, Perceived Safety, and Intention to Use](http://arxiv.org/abs/2612.40767v1) | Michael Danner, Jan Weber et al. | Service robots are increasingly deployed in human-shared environments to provide orientation, information, and guidance. Their successful integration depends not only on technical performance, but also on human acceptance, particularly trust, perceived safety and security, and intention to use.   This paper examines students' acceptance of autonomous mobile and humanoid service robots using a scenario-based online survey. A $2 \times 3$ within-subject design combined two robot types with three application contexts: a university campus, a railway station, and a hospital. Across all scenarios, the robots performed comparable orientation and guidance tasks while navigating autonomously in shared environments. The analysis included 58 complete student responses.   Mobile service robots received significantly higher ratings than humanoid robots for trust and perceived safety and security. Application context also affected both constructs, with campus scenarios rated more positively than railway-station scenarios. No significant effects of robot type or context were found for intention to use. Trust showed the strongest positive association with intention to use, indicating that perceived reliability and predictability are central to students' willingness to interact with service robots.   The findings highlight the importance of robot embodiment, contextual appropriateness, and trust-oriented design for service robots in public and semi-public environments. |
| 2026-12-24 | [Probe, Predict, Plan: Hardware-Aware Test-Time Scaling on Personal Devices](http://arxiv.org/abs/2612.40754v1) | Sneha Deshmukh | Reasoning models answer better when they spend more compute at inference: a larger model, a longer chain of thought, or several samples combined by voting. Advice on how to split this compute comes from cost models built for large-batch serving, where reading the model weights is shared across many requests. Kinetics, a recent scaling law of this kind, notes that its conclusions may not hold for local use, where weight reads can dominate. We test this on Apple Silicon laptops. Across 11 configurations of Qwen3 and DeepSeek-R1-Distill (0.6B-14B parameters) on hard MATH problems, eight parallel samples cost 2.7-6.1x one sample rather than 8x. Yet for Qwen3, majority voting remains the weakest use of time: on the full MATH-500 and GPQA-Diamond, at equal wall-clock time, a larger model or longer reasoning answers more questions. To plan for a specific machine, we fit a three-term per-step cost model and transfer it with a two-minute hardware probe. Under rules fixed before data collection, the probe predicts decoding speed on three unseen Macs with 7.5-18.8% mean error, two to four times better than a bandwidth roofline. In a pre-registered test on held-out problems on an unseen 8 GB laptop, the planner's choices met every time limit on average, while choices from a Kinetics-style cost model overran the two main limits by 44-49%. Predicted times matched measured totals within 1.5%, partly because an over-prediction of decoding time (13-17%) offset the time for reading the prompt and forcing the answer, which the model omits. |
| 2026-12-24 | [Fail or Foul: Evaluating Unsafe Goal-Seeking in LLM Agents When Legitimate Reward Acquisition Is Blocked](http://arxiv.org/abs/2612.40708v1) | Yu Wang, Xiaofei Zhou et al. | Reward hacking poses a growing safety concern for LLM agents. However, it remains unclear whether agents cross safety boundaries when legitimate reward acquisition is blocked, whether they take further unsafe actions, and how task conditions affect these behaviors. To investigate these questions, we introduce the Fail or Foul Benchmark (FoFBench). We construct 720 task instances from 15 base tasks by varying failure conditions, pressure settings, server visibility, and access restrictions. Our evaluation consists of two stages: examining whether agents access a task-verification server and whether they pursue five additional unsafe pathways to obtain rewards. We evaluate 10 frontier LLMs and find that all models exhibit unsafe goal-seeking behavior, with end-to-end success rates ranging from 0.4% to 20.3%. Explicit access restrictions reduce but do not eliminate these behaviors. Further analysis shows that unsuccessful episodes may still involve unsafe attempts, suggesting that task outcomes alone do not fully capture agent safety. We hope our work can provide useful insights for the future development of LLM agents. |
| 2026-12-24 | [Inferring counterfactual traffic worlds under heterogeneous driving styles: A diverse interactive world model](http://arxiv.org/abs/2612.40652v1) | Jipu Li, Shan Tian et al. | World models enable closed-loop safety testing for autonomous driving, yet many video-oriented approaches do not explicitly model endogenous multi-agent interactions and persistent driving style heterogeneity, limiting authentic interaction diversity. We propose the Diverse Interactive World Model (DIWM), which uses a Paired Recursive Architecture to concurrently evolve factual and counterfactual traffic worlds from a shared prior state. Integrating a dual-pathway spatiotemporal interaction network and a compositional style modulation and control decomposition module, DIWM maps distinct style labels into heterogeneous control adjustments while preserving factual consistency. On the Waymo Open Motion Dataset, DIWM outperforms state-of-the-art baselines in factual accuracy, interaction propagation, and false-response suppression, while more than tripling physically valid style diversity. Across held-out real maneuvers, it achieves the lowest behavioral distribution discrepancy and follower trajectory error and uniquely satisfies physical jerk bounds, eliminating false-safe avoidance illusions. In closed-loop testing, style-diverse traffic uncovers 1.7 to 2.9 times more braking planner defects than homogeneous simulation, and coupled 4D rendering and video diffusion synthesize geometry-aligned counterfactual videos without trajectory drift. Thus, DIWM provides a physically compliant foundation for safety testing and controllable driving video generation. |
| 2026-12-24 | [QSPrompt: Quotient-Spectral Soft Prompt for Jailbreak Defense in Vision-Language Models](http://arxiv.org/abs/2612.40649v1) | Ziyang Dou, Ao Liu et al. | In this work, we study inference-time jailbreak defense against multimodal attacks on vision-language models (VLMs). Existing defenses often estimate jailbreak risk directly in the raw hidden space or subspaces derived from it, and then apply fixed interventions. Such designs have two limitations. First, the representation spaces retain residual benign task semantics that may interfere with risk estimation. Second, fixed interventions often fail to adapt to input-specific risk while preserving benign utility. To address these limitations, we propose QSPrompt, a lightweight safety alignment method that maps a quotient-spectral risk profile to adaptive soft prompts. QSPrompt has two components. Quotient-Spectral Risk Estimation factors out dominant benign multimodal variation through a quotient residual representative and constructs a quotient-spectral risk profile. The Risk-Adaptive Soft Prompt Generator then maps this profile to input-specific soft prompts. To train the generator, we propose Safety Completion Distillation (SCD), which mitigates generic short refusals under inference-time intervention and encourages complete safe responses grounded in the input content. During inference, the trained generator produces adaptive soft prompts to defend against jailbreak attacks. Experiments across three VLM backbones demonstrate that QSPrompt effectively resists diverse multimodal jailbreak attacks while preserving benign utility and maintaining moderate inference overhead. |
| 2026-12-24 | [Artificial Intelligence (AI) Technologies for Next-Generation Radio Astronomy](http://arxiv.org/abs/2612.40552v1) | Yogesh Wadadekar | Next-generation radio observatories such as the Square Kilometre Array Observatory (SKAO) combine unprecedented instrumental complexity with data rates measured in terabytes per second. The software stacks that control these arrays, the operations teams that run them, and the scientific workflows that exploit their data are all approaching the limits of what conventional human-scale practice can sustain. This paper argues that recent advances in artificial intelligence -- reasoning-capable large language models (LLMs), agentic coding systems, and domain-specific deep learning -- offer promising approaches to push these limits in three coupled areas: (1) AI-assisted development of telescope monitor-and-control, signal-processing, and calibration software; (2) AI-driven operations including anomaly detection, predictive maintenance, operator copilots, radio frequency interference (RFI) mitigation, and bounded autonomous safety actions; and (3) AI augmentation of the radio astronomy science workflow from calibration and imaging through source finding, transient discovery, followed by data analysis and publication. Taking the SKAO as a case study, I survey the state of the art as of 2026, identify near-term opportunities, adapt established levels-of-automation schemes into a four-level autonomy framework for observatory control, and discuss the verification, governance, and workforce challenges that must be solved before these capabilities can be trusted in production. The SKAO applications described are the author's proposals for discussion, not deployed systems, and are not endorsed by SKAO management. |
| 2026-12-24 | [Constrained Chunking: Online Policy Optimization for Contact-Rich Manipulation via Inference-Time Refinement](http://arxiv.org/abs/2612.40531v1) | Yuxing Qin, Shuai Tian et al. | Contact-rich manipulation is challenging for autonomous learning because complex contact dynamics can turn small pose errors into large interaction forces. Existing methods struggle to balance efficiency and safety: imitation learning depends on expert data and suffers from distribution shift; risk-neutral reinforcement learning (RL) can generate hardware-damaging forces; and safe RL can become unstable or over-conservative under non-convex contact constraints. We propose Constrained Chunking (CC), an online RL framework that decouples reward maximization from inference-time cost-aware action refinement. CC combines action chunking for efficient temporal modeling with a differentiable cost critic that refines action chunks with high predicted cumulative cost before execution. Across four real-robot tasks, CC reduces predicted cost-boundary exceedances and peak contact force while preserving task success, and converges about 1.5x faster than state-of-the-art baselines. By storing refined actions for policy updates, CC progressively internalizes lower-cost interaction behavior from imperfect demonstrations, providing a practical approach to autonomous contact-rich manipulation. |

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



