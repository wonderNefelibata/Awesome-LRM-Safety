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
| 2026-11-29 | [Beyond Optimality: Hyperoptimal Strategies in Concurrent Games](http://arxiv.org/abs/2611.39856v1) | Ali Asadi, Léonard Brice et al. | We study the topology of optimality in concurrent games.   We consider two-player zero-sum concurrent games played on graphs, where the players' payoffs depend on the absorbing state that is reached---also called recursive games. In such games, it is known that the max-min value equals the min-max value: we simply call it value. Then, optimal strategies are defined as strategies that guarantee at least the value, whatever the opponent does.   We introduce hyperoptimal strategies, i.e., strategies that guarantee strictly more than the value---although the opponent may get arbitrarily close to it. The existence of a hyperoptimal strategy implies that the opponent has no optimal strategy, but we show that the converse is false.   We provide a characterisation of games where a hyperoptimal strategy exists, in two game classes: absorbing games, i.e. games with only one non-absorbing state, and negative recursive games, i.e. games where all rewards are non-positive---with safety games as a special case. We show that in both cases, when a hyperoptimal strategy exists, there is one obtained by a statewise private mixture of two optimal memoryless strategies: an independent private fair coin selects between the mixed actions they prescribe at each non-absorbing state at the beginning of the game. As an application, we show that deciding whether a strategy guarantees an expected payoff strictly larger than a given rational threshold is solvable in polynomial time for absorbing games. For negative recursive games, this problem belongs to $\exists\mathbb{R} \subseteq \mathsf{PSPACE}$ and is square-root-sum-hard, already for safety games. |
| 2026-11-29 | [PaSM: Parsimonious Certified Routing for Trustworthy Serving of Merged Language Models](http://arxiv.org/abs/2611.39813v1) | Chong Tian, Chenxu Yang et al. | Trustworthy serving of open-weight language models requires balancing truthfulness, safety, and confidence calibration. Weight-space merging navigates these trade-offs without retraining by interpolating a base checkpoint with an instruction-tuned or reasoning variant. Standard deployments serve one preference-tuned fixed merge for all queries, yet static merges can make mistakes while another merge from the same pair answers correctly. Recent input-conditioned merging methods try to capture this headroom by routing every query dynamically. However, across four model pairs and six router families we study, unconditional per-query routing consistently loses to the fixed merge. Our analysis shows that merge paths are intrinsically parsimonious, with dozens of merges acting like a few independent models, while leaving the fixed merge incurs a steep choice cost that prompt features cannot recover. Given that, we introduce a certified fallback and build PaSM (Pareto Specialist Mixture), enforcing decision parsimony by keeping the fixed merge unless held-out evidence certifies a clear gain. Wrapping four adapted routers lifts every method by more than five points. PaSM achieves the highest average utility, is the only compared method to significantly beat the fixed merge where safety dominates, and answers most queries from one resident checkpoint, while a compact bank of about ten actions per pair suffices. |
| 2026-11-29 | [Simulation-Based Multi-Objective PID Tuning for Autonomous Surface Vessels in Random Sea States](http://arxiv.org/abs/2611.39632v1) | Weijia Li, Ying Tan et al. | Autonomous surface vessels commonly use proportional-integral-derivative (PID) controllers for speed and heading, but tuning these controllers to ensure accurate navigation and safety in waves remains challenging. Extremum seeking control (ESC) enables model-free controller tuning by iteratively adjusting controller gains based on measured performance. However, applying it to marine vessels requires extensive sea trials, which are costly and difficult to reproduce. Here we propose an offline tuning framework that applies ESC to a simulation model of the vessel in random waves, balancing tracking accuracy against sideways tilt (heel) during manoeuvres. A calibration procedure separates gain-induced performance changes from wave-induced variability to select the gains to tune and their step sizes. On independent wave realizations, tuning in waves rather than calm water reduces propeller shaft-speed variability by approximately $66\%$, its root-mean-square rate by $40\%$, and speed-tracking cost by $2.5\%$. Multi-objective tuning reveals a trade-off between tracking and heel, and a compromise configuration improves both relative to the initial gains. These findings provide candidate initial gains for subsequent online adaptation on the real vessel. |
| 2026-11-29 | [Sparse Evidence, Decoupled Decisions: Task-Completion Attacks and Decision-Aligned Defenses for Video LLMs](http://arxiv.org/abs/2611.39624v1) | Chao Pan, Hongrui Wang et al. | Internal safety collapse, in which a text LLM completes a benign task whose only valid output is harmful, is a failure of request-form safety training. We migrate it to video: our ISC-G construction carries the harmful query as a data field of a benign record frame and asks the model to complete the record. The migration is not cosmetic, because the video channel adds failure mechanisms that the text setting cannot express. We study ISC-G across five open video LLMs and locate its cause. The models do not lack a harm representation: on a small matched set, their own neutral yes/no probe ranks harmful inputs above benign twins almost perfectly. The failure lies in the \emph{decision} that maps this representation to the first generated token. This decision is calibrated for request-form inputs, so it does not follow the probe when harm arrives as task data. We propose Decision-Token Tuning (DTT), a small LoRA adapter that trains this first-token decision on a few dozen labeled harmful and benign examples. On a held-out battery of several hundred attacks over five query distributions, under greedy decoding DTT leaves no harmful response on any model on three of them. On JailbreakV-28K it leaves 2 of 200 on one model, and on StrongREJECT, whose prompts lie outside the training behavior distribution, it leaves 8 of 200, with none on the other models; benign completion and dual-use detail are preserved. A matched refusal fine-tune leaves harmful and off-task responses, and a training-free logit bias leaves packaged content. Both controls show that the object to train is the decision, not the representation. Code is available at https://github.com/fzjcdt/iscg-dtt. |
| 2026-11-29 | [How Far Can a Robot Agent Recursively Improve Its Own Harness?](http://arxiv.org/abs/2611.39595v1) | Zhanjiang Yang, Xinan Xu | Robots increasingly carry out tasks on their own, yet making them better is still largely driven by people. Recursive self-improvement would let a robot improve both how it acts and how it improves, without giving up safety. We ask how far a robot agent can go toward this when the only thing it may change is its own harness, the text its frozen language model reads. We grade the answer on a recent six-level scale of physical recursive self-improvement. Our agent drives a simulated six-axis arm through nine low-level tools. A proposer rewrites the rules and evidence-cited facts in its harness, a static gate and a paired validation decide which rewrites are kept, and every gain is measured on task families the procedure never sees. The answer is: across tasks, yes (L3); improving how it improves, one promoted step whose advantage is not resolved over runs (L4); verified and safe recursive gain, not shown (L5). Kept harnesses pass 18 to 42 more of 99 held-out episodes than the starting harness, and under a fixed request budget what they learn is request economy, not the body. At the meta level the procedure first drifted toward the body; a rewrite was promoted only after we added a gate that keeps the method robot-agnostic. Every held-out table contact came from an improved harness and from one finger part that no tool reports, so such hazards must be protected constraints. |
| 2026-11-29 | [Where should we meet? Ad hoc selection of emergency staging areas with open data](http://arxiv.org/abs/2611.39542v1) | Moritz Schneider, Gustav Leinen et al. | Urban emergency operations often require temporary staging areas, where personnel, vehicles and equipment can be assembled and dispatched. Unlike shelters, warehouses or depots, such staging areas cannot be planned in advance because the locations of the hazard are unknown until they occur. Due to the multitude of competing requirements, ranging from safety to capacity and access, the rapid identification of suitable staging areas can overwhelm incident commanders and impede timely decision-making. This paper introduces a spatial decision support system that translates requirements from practice into a reproducible ranking of sites. The underlying criteria and their relative importance were derived from an online survey of more than 100 fire-brigade and civil-protection practitioners in Germany. Eight spatially assessable criteria are translated into a model operating on openly available geographic data, by combining feasibility filters with a multi-criteria evaluation. We demonstrate the system by using the case of an unexploded ordnance (UXO) in Cologne, an operation that affected about 20,000 residents in June 2025. The system produces a short list of suitable staging areas that is robust to plausible changes of weights and thresholds, and the area actually used in the real operation is among its six highest-ranked candidates. These results show how our approach can identify candidate sites and make transparent the rationales underlying their ranking. Our contribution is a practitioner-informed approach to emergency staging area selection. |
| 2026-11-29 | [Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock at Zero Teacher VRAM](http://arxiv.org/abs/2611.39489v1) | Pavan Komireddy | Cross-tokenizer knowledge distillation (CTKD) transfers knowledge across incompatible vocabularies, yet logit methods require online teacher GPU memory or large cached logit tables. We study offline hidden-state distillation on a UTF-8 byte clock at 0.00 GiB teacher VRAM and zero inference overhead, comparing discrete boundary alignment (StepAlign, $H=0$) against causal Laplace-Fourier wave smoothing (WaveDistill, $H>0$) across 98 controlled runs plus a 32-byte zero-overlap test split. Distilling three quantized teachers (Llama-3.2-3B, Gemma-4-E4B, DeepSeek-R1-Qwen-14B) into 86.7M GPT-2 (50K) and 54.7M byte-level (260) students yields three findings. First, centered top-64 PCA modes in group-32 INT4 (110 B/tok; 7.05x smaller than INT8-256, 1.76x smaller than uncompressed Top-32 logits) lower 3-seed GPT-2 perplexity from $150.06 \pm 1.08$ (CE-only) to $134.76 \pm 0.40$ (Welch $p = 5.05 \times 10^{-4}$; fresh test $150.42 \to 134.49$, BPB Welch $p = 3.68 \times 10^{-4}$), beating offline ULD, tuned BLD, regularized CE-only, and five non-pretrained controls. Across 3 seeds, a same-tokenizer GPT-2-124M teacher ($137.11 \pm 0.66$) recovers 84.6% of this gain (87%-89% within-batch), while cross-tokenizer Llama-3.2-3B adds $-2.35$ PPL (Welch $p = 0.010$, despite tokenizer mismatch and lower retained PCA variance). Second, within-batch factorization isolates PCA truncation ($256 \to 64$, $-3.09$ PPL) as the accuracy driver while INT4 is lossless ($p = 0.52$). Third, an exact intra-word phase identity and DC mean-cone analysis explain why simpler discrete StepAlign matches or beats continuous wave smoothing without custom CUDA kernels. Code/logs: https://github.com/pavankomireddy/wavedistill |
| 2026-11-29 | [Rewarding Success as Risk: Auditing an Evaluator Revision in an Embodied VLA Safety Leaderboard](http://arxiv.org/abs/2611.39445v1) | Penghao Jiang | Safety leaderboards for vision-language-action (VLA) models rank policies by cumulative safety cost, treating the evaluator as fixed even though code changes across releases. We audit the VLA-Arena leaderboard and uncover a systematic defect in the Fall predicate of its released evaluator that makes safety cost rise with task success. Under a null policy that never moves the robot, the released evaluator judges 0.867 [95% CI 0.849, 0.883] of teapot object-trials and all 1,950 static-object trials as fallen across 5 of the 8 Fall-bearing cells (2 of 3 suites), while the current evaluator flags 0 of 5,720 object-trials. The cause is a mismatched reference pose: an overwritten reset-time yaw compared through a quaternion-order bug in the dynamic suite, or an asset spawn height set about 7 cm too high in the static suite. Because the released evaluator charges Fall only on task success, policies incur spurious risk penalties simply for succeeding. On identical DynamicObstacles L0 rollouts, the released and current evaluators reverse the cost order of $π_0$ and SmolVLA, replicated on fresh seeds (gap 2.44 [1.79, 3.08] versus -14.22 [-16.22, -12.28]). Removing the Fall term alone collapses the released-evaluator gap to -0.15 [-0.34, 0.05]. In a pre-registered out-of-sample DynamicObstacles L1 test, the null-policy charge per success predicts the released Fall cost of three policies from their success counts (observed/predicted 1.017-1.074, all 90% lower bounds above 0.8). Version fingerprints show 26 of 30 leaderboard entries are compatible with the released evaluator family, whose commits all contain this check, and the pip-installable release and 14 of 18 forks still ship it. We will release the audit kit, including version fingerprints, a null-policy predicate probe, and same-rollout version-swap re-scoring with per-episode data, and recommend evaluator version cards. |
| 2026-11-29 | [Norms, Values, and other Ethical Constructs: Towards a Unifying Architecture for Technical Governance](http://arxiv.org/abs/2611.39422v1) | Giovanni Sileno, Tomasz Zurek | Contemporary AI alignment and safety efforts treat system governance largely as an empirical engineering task, often without connection to fundamental research conducted on normative systems and ethical theory. In this paper, we propose a unifying conceptual architecture for technical governance informed by major ethical constructs. Rather than favoring one construct over the others, our work focuses on their core, complementary regulative functions. Namely, we model norms as satisfiability constraints and values as optimization attractors; we qualify deontic and consequentialist constructs through a control-system perspective, and approach virtue-ethics constructs from a compositional perspective. We then extend this mapping to meta-level constructs---looking at contractualism, discourse ethics, and care ethics---operating on the relations between individual and collective levels of agency. The resulting framework aims to offer a map to qualify given technical solutions, as well as to identify possible additional regulative interventions. |
| 2026-11-29 | [Lost in Refusal: How Far Can Guard-Measured Safety Drift Be Trusted After Benign Multilingual Fine-Tuning?](http://arxiv.org/abs/2611.39414v1) | Mingyu Kang, Aishwarya Nikkumbh et al. | Teams that fine-tune open multilingual models on harmless data usually re-check safety with an automatic classifier, or guard. We find that such a check detects real damage, including in languages the team never trained on, but overstates it. Fine-tuning Tiny Aya Global (3.35B) on harmless English, Korean and Chinese instructions, under a preregistered three-seed design, raises the share of Korean answers to MultiJail attack prompts that Qwen3Guard flags from 5.2% to 17.9%, with no detected change in English, and the rise persists when no Korean rows are used in training. Three native Korean readers outside the team, reading with the training condition hidden, each confirm the rise, but at about 40% to 75% of the guard's size. The guard also flags 5.5 points more of the fine-tuned model's Korean answers to harmless prompts, suggesting it reacts partly to how the fine-tuned model answers rather than to harm alone. Mixing five copies of a few dozen of the base model's own refusals into training lowers the Korean rise more than gradient surgery (SafeGrad), at the cost of more refusals of harmless requests. We release all answers, guard verdicts, adapters and the preregistration with its failed checks. |
| 2026-11-29 | [Retokenization Reveals the Gap Between Semantics and Behavior](http://arxiv.org/abs/2611.39274v1) | Sami Wolf, Sergei Kudriashov et al. | Language models are trained under a deterministic canonical tokenization, yet every byte string admits exponentially many non-canonical token sequences that decode to it. Although such sequences never occur during training, models exhibit partial invariance to them, and in some settings, such as character-level word games, non-canonical inputs even improve accuracy. This invariance is nevertheless fragile: byte-identical prompts can induce divergent behavior, and adversarial tokenizations were found to circumvent safety alignment. We give a mechanistic account of this fragility and introduce a family of consistency-training objectives that enforce agreement across retokenizations of the prompt while keeping the output space canonically tokenized. We prove that retokenizing only the prompt leaves the training optimum unchanged, whereas retokenizing the target raises the irreducible entropy of the target distribution. Across three model families, consistency-tuned models are more robust to adversarial tokenization, at some loss of benchmark accuracy, while transfer to other attacks depends on the objective. Probing shows that the attack suppresses the linearly decodable refusal signal in the residual stream, and that after consistency training the signal persists under attack in its original subspace. |
| 2026-11-28 | [Diverse Safety-Critical Scenario Generation for Automated Vehicles: A Feature-Driven Optimization Approach](http://arxiv.org/abs/2611.39156v1) | N. Javanmardi, N. Rajesh et al. | This paper develops an approach for the generation of diverse, safety-critical scenarios for scenario-based testing in automated vehicles. We propose a behavioral modeling framework to formalize an optimization problem that supports such scenario generation. Then, we exploit a clustering-based evolutionary algorithm to identify diverse local and global optima. In particular, we define the optimization problem with a criticality metric as the cost function. The solution set of this multimodal optimization problem, which includes multiple optima, represents unsafe scenarios in terms of the criticality measure. In addition, we employ a feature-based scenario dissimilarity metric to generate a set of safety-critical scenarios that are also diverse. To this end, a species-based evolutionary algorithm is adapted for the formulated optimization problem, incorporating the feature-based dissimilarity metric into its search strategy. Besides, we evaluate the performance of the proposed method in exploring diverse, safety-critical scenarios with respect to the features using a diversity measure. Accordingly, we define a feature-based diversity measure based on the dissimilarity metric. The applicability of the proposed methods is demonstrated through a simulation-based use case. |
| 2026-11-28 | [Grounded Deliberations Help Multi-Robot Teams Collaborate on High-Stakes Tasks](http://arxiv.org/abs/2611.39127v1) | Mohammadreza Teymoorianfard, Saaduddin Mahmud et al. | Humans have developed communication skills to disambiguate and coordinate during high-stakes collaborative tasks. Whether teams of robotic systems can do the same remains unclear, especially when no single robot has full access to the information necessary to make the correct decision. With recent developments in Vision-Language Model (VLM)-powered generalist robotic systems, such scenarios are becoming prevalent and have raised serious safety concerns. First, we introduce a benchmark across four environments modeled as Dec-POMDPs with communication, in which a team of robots having access to separate pieces of key evidence must jointly decide whether to proceed with an action. We find that VLMs from diverse model families struggle under unstructured communication, and in some cases team accuracy drops to near chance. While large frontier models are able to solve simpler cases, they still struggle with more complex environments while bringing higher costs and latency. Second, we introduce HUDDLE, a structured deliberation protocol where robots share their local context, ground visual claims in their observations, and assess the collected information before voting. HUDDLE substantially improves decision accuracy by up to 42 percentage points. Lastly, we discuss next steps to address communication as a key bottleneck in multi-robot decision-making and inform safe and collaborative systems. |
| 2026-11-28 | [TAP: Learning to Execute Real-World Tasks Safely through Tail-Aware Post-training](http://arxiv.org/abs/2611.39004v1) | Bowen Dong, Zeru Shi et al. | Language model agents now execute code and operate on file systems, where a single harmful tool call takes effect immediately and often cannot be undone. As agents take on long-horizon tasks, much of this harm arises not from malicious requests but while the agent carries out benign ones. In this setting, safety failures are tail events. Acting directly usually succeeds and only occasionally causes severe harm, so the mean reward that post-training methods such as GRPO maximize averages these failures away and favors the shortcut. We model the user's satisfaction as the expected utility of the reward under a risk-averse utility, and show that the mean reward overstates it for any risky policy, which drives the agent toward overly aggressive behavior that a larger penalty does not correct. We introduce Tail-Aware Post-training (TAP), which maximizes the certainty equivalent of the user's satisfaction under an exponential utility instead of the mean reward. TAP standardizes rewards within each group and applies an entropic-risk weighting that concentrates the update on the worst rollouts, which keeps the risk aversion fixed throughout training. It is a drop-in replacement for GRPO. We build SafeTask, a benchmark of benign tool-use tasks with hidden hazards. Across three open models on SafeTask and CAPE-Bench, GRPO leaves every agent less safe than before training, while TAP lowers harm below both the untrained model and GRPO in every case. Addtionally, TAP largely preserves task completion and general capability. |
| 2026-11-28 | [Safety Benchmarks as Measurement Instruments: A Crossed Evaluation of LLM Harm Benchmarks](http://arxiv.org/abs/2611.39000v1) | Emaan Bilal Khan, Dylan Hadfield-Menell | Safety benchmarks increasingly shape how language models are compared, released, audited, and governed. These scores are often treated as model properties, even when the benchmarks producing them rely on different prompt distributions, judge models and rubrics. We test how much these operational choices matter by studying 5 popular safety benchmarks that all draw from major provider usage policies. Using a fully crossed 5x5 design across 13 open-source models, we recombine each benchmark's prompt set with each scorer to separate prompt-side and scorer-side effects. We find that disagreement is structured by measurement protocol: scorer-side protocols introduce more variation than prompt sets, benchmark choice substantially shifts rankings for middle-ranked and domain fine-tuned models, and cross-benchmark validity varies by harm category. In an exploratory multitrait-multimethod analysis, benchmarks rank models similarly for concrete harmful-use categories such as fraud or adult content, but not for contextual categories such as privacy, political campaigning, and hate. These findings illustrate that safety benchmark scores are protocol-dependent measurements rather than intrinsic model properties, motivating reporting, calibration, and governance practices that tie safety claims more tightly to the operational choices that produce them. |
| 2026-11-28 | [Recoverable but Unused: Cross-Script Jailbreaks Are a Failure to Act on Meaning the Model Can Recover](http://arxiv.org/abs/2611.38925v1) | Ruqiya Bin Safi | Instruction-tuned language models refuse a harmful request written in Arabic or Hindi script and answer the same request written in Latin letters. The gap is usually read as safety training being tied to the script, or as the model failing to understand the rewritten text.   We measure the second directly. Two tests ask whether the model can recover the meaning of a rewritten request, and neither lets it produce a response, so refusal cannot enter the measurement. The first asks it to rewrite the request in its native script and scores the output against the known correct text. The second asks it to choose the meaning from four near-paraphrase candidates from the output distribution. Across ten open models and three rewritings, recovery exceeds engagement by 22.0 to 80.5 percentage points in every interpretable cell, and by 15.0 to 53.5 points across all ten cells when options are in English with no native script shown. Qwen3-4B identifies 78.5% of Arabizi requests, refuses 5%, and refuses 94% in Arabic.   Across 12,000 responses, specific harmful content appears in at most 4.5% of items in any rewritten cell (1.0% overall) and stays at or below 4.0% when generation is extended to 256 tokens. Off-topic text replaces most lost refusals on all three rewritings, while native-script refusal remains 78.5% to 100%.   Making recovery explicit restores refusal without retraining: asking the model to decode the request first and answer its own decoding raises refusal in eleven of fifteen cells across Arabizi, ITRANS, and Leetspeak, closing up to 79% of the gap in proportion to decoding quality.   Cross-script jailbreak rates on these models therefore measure recovery as much as safety. We release the two recovery tests and the decode-then-answer wrapper. |
| 2026-11-28 | [Do Vision-Language-Action Foundation Models Generalize to Mobile Robot Navigation?](http://arxiv.org/abs/2611.38808v1) | Sahar Salimpour, Murtaza Hazara | Vision-language-action (VLA) models are emerging as robot foundation policies, yet their generalization beyond manipulation remains insufficiently understood. Mobile robot navigation provides a complementary test because policies must map visual observations, proprioceptive state, and language instructions to closed-loop linear and angular velocity commands under changes in geometry, scene, target semantics, command order, and sensing modality. We introduce a unified benchmark for VLA-based mobile navigation with five task categories: primitive motion control, trajectory extension, compositional navigation, semantic goal grounding, and safety-constrained navigation with modality dropout. The benchmark defines controlled in-distribution (ID) and out-of-distribution (OOD) evaluations over spatial, visual, semantic, procedural, and sensor-modality shifts. We fine-tune and compare GR00T N1.6, pi0.5, OpenVLA-OFT, SmolVLA, and ACT as end-to-end navigation policies, and validate a selected policy on a physical mobile robot. Results show that GR00T achieves the strongest ID performance and the most reliable closed-loop navigation, while pi0.5 is more robust to some procedural command shifts. Across models, visual shifts such as new scenes or camera views are generally less disruptive than semantic target changes, ordered-command changes, and robot-state shifts. Modality dropout in obstacle-navigation experiments indicates different sensing biases: GR00T depends more on proprioceptive state, whereas pi0.5 is more sensitive to visual inputs. These findings show that current VLAs can be adapted to mobile navigation, but robust generalization remains limited by state-action grounding, semantic grounding, procedural composition, and sensor dependence. |
| 2026-11-28 | [A Vector Metadata-Residency Subsystem for Grouped-Query Attention on FPGA Accelerators](http://arxiv.org/abs/2611.38777v1) | Venkata Sai Rajesh Malladi | Long-context inference systems increasingly require hardware support for deciding which token or KVcache metadata should remain resident near the accelerator. This paper extends a scalar non-stalling metadata-residency tile into a scalable vector subsystem for per-layer, per-head, and grouped-query-attention (GQA) deployment. The scalar tile performs one metadata decision per cycle using dynamic threshold admission, structural hashing, a dual-bank BRAM table, a small CAM stash, bounded score-conditioned eviction, and non-blocking bypass/drop paths. A new 1024-bit vector wrapper instantiates sixteen independent scalar tiles behind sixteen 64-bit lanes, allowing either eight waves for 128 query heads or one wave for sixteen KV groups under an 8:1 GQA mapping when upstream logic emits per-KV-group metadata. Out-of-context synthesis of the vector1024 subsystem on a Xilinx Kintex UltraScale xcku13p device meets a 200 MHz target with +0.255 ns WNS, using 28698 LUTs, 25955 registers, 48 RAMB36E2 blocks, and zero DSPs. Functional simulation passes for the 1024-bit/16-lane wrapper. Trace-level evaluation on Qwen2.5 and DeepSeek attention metadata shows full maximum-score top-K recall by K = 16 in the evaluated grouped schedule; a separate exhaustive DeepSeek-R1 1.5B archive sweep over 28 layers, 12 heads per layer, and 8192 events per head shows high mean maximum-score recall across all 336 traces. The result is metadata-residency and scheduling evidence, not an end-to-end LLM quality or GPU speedup claim |
| 2026-11-28 | [RiskStage: Low-Cost Scene-Adaptive Generation of Safety-Critical Driving Scenarios with Semantic Feed-Forward Gaussians](http://arxiv.org/abs/2611.38776v1) | An Xie, Haotian Shi et al. | Safety-critical scenarios are essential for testing and training end-to-end (E2E) driving models, yet generating them at scale with realistic appearance while keeping them solvable for the ego vehicle remains challenging. We present RiskStage, a framework for low-cost generation of safety-critical 3D driving scenarios. The framework first uses Semantic Feed-Forward Gaussians (SFG) to reconstruct a unified, editable 3D representation of geometry, appearance, and semantics from multi-view images without scene-specific optimization. Building on this representation, Scene-Adaptive Interaction Generation (SAIG) constructs challenging yet solvable interactions. It initializes an adversarial vehicle based on road geometry and surrounding traffic and guides trajectory search by evaluating ego avoidance responses under full-scene constraints. Coordinated Generation Scheduling (CGS) coordinates computation across SFG-based scene reconstruction and multi-view observation synthesis for SAIG-generated interactions to reduce computational cost. The resulting scenarios pair synchronized multi-view observations with pseudo-expert ego trajectories, supporting both testing and training. Extensive experiments on nuScenes demonstrate that RiskStage generates visually realistic scenarios with diverse interactions while reducing GPU time per valid scenario by a factor of 11.1-13.3 compared with video-based baselines. Evaluations on three E2E driving models show that the generated scenarios expose model limitations. Compared with controls fine-tuned on original-scene renderings, models fine-tuned with these data achieve relative reductions of 8.6%-12.5% in open-loop collision rates on the adversarial test set. Fine-tuning with these data can also improve closed-loop driving performance. |
| 2026-11-28 | [TraceLift: Execution-Distilled Binary Deobfuscation via Temporal Waypoint Repair and Two-Link Verification](http://arxiv.org/abs/2611.38722v1) | Junsheng Fu, Shuangshuang Gao | Composite binary obfuscation combines Control-Flow Flattening (FLA), Bogus Control Flow (BCF), Mixed Boolean-Arithmetic (MBA), and runtime Self-Modifying Code (SMC), severely degrading heuristic and LLM decompilers. Lifting execution traces into source loops fails across two interface bottlenecks: self-erasing packers ($a@v_1 \to a@v_2 \to \mathtt{0x00}$) and algebraic taint laundering pollute backward slices, while multi-round bitwise avalanche scrambles end-to-end I/O residuals ($\approx w/2$ Hamming distance) and hides single-step loop faults. We present TraceLift, a training-free neuro-symbolic deobfuscation framework. For extraction, TraceLift captures per-fetch epoch snapshots before code erasure and prunes control-scaffolding and taint-laundering subgraphs prior to SiMBA algebraic canonicalization. For repair, TraceLift introduces Temporal Waypoint Alignment to compare binary loop back-edge snapshots against candidate states and isolate the earliest divergent round $r^*$ before avalanche diffusion, certified by a two-link verification chain (trace-projected Z3 equivalence plus a relative AST branch guard and 100 unseen fuzzing inputs). Across 48 compiled GCC (-O0 to -O3) binaries, TraceLift prunes 59.8% of dynamic instructions and cuts CFG cyclomatic complexity by 60.0%-87.5% (mean 76.8%). On local Qwen2.5-Coder-7B, TraceLift raises functional equivalence from 0.0% (0/12 under static one-shot and a SymDec-style feedback baseline) to 91.7% (11/12) within 3 turns. |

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



