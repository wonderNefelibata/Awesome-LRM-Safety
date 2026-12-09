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
| 2026-12-07 | [GEAR-Nav: Geometric Energy-Guided Aggregation and Refinement for Vision-Language Navigation](http://arxiv.org/abs/2612.11564v1) | Yohan Abeysinghe, Gershom Seneviratne et al. | Vision-Language-Action (VLA) models for goal-conditioned navigation rely heavily on robot demonstrations, which are costly to collect and provide limited coverage of dense clutter. In-the-wild egocentric videos offer a scalable source of diverse navigation data, but lack action annotations and goal-conditioned trajectory labels. We introduce GEAR-Nav (GEAR), which adapts a pretrained VLA for navigation using these videos without robot demonstrations or planner-generated target paths. Offline 3D reconstruction and metric goal localization define an analytic training energy for collision avoidance, clearance, goal reaching, progress, and motion smoothness. For each candidate path, the training oracle differentiates the energy with respect to the waypoints and uses a line search to select the correction step. The action head learns these waypoint updates and applies them repeatedly to refine a sampled initial path. An iterative dataset aggregation procedure collects geometric supervision at model-induced intermediate paths, expanding training coverage throughout trajectory generation. GEAR distills spatial reasoning from geometric objectives into the action head, enabling deployment from RGB observations and navigation goals without scene reconstruction, distance maps, or energy supervision at inference. Across 300 frame--goal pairs from held-out videos, 14 refinement steps reduce median endpoint distance to the goal from 8.87 to 1.26 m. Despite training without target trajectories, GEAR achieves 89.0% goal-reaching success in NVIDIA Isaac Sim and 86.7% success without contact or safety intervention in real-world trials. On collision-free trials, GEAR's mean minimum obstacle clearance exceeds VEGA's by an average of 6.7 cm across the three real-world scenarios. |
| 2026-12-07 | [Keeping Safety Monitors When the Model Changes](http://arxiv.org/abs/2612.11554v1) | Antonio-Gabriel Chacón Menke, Marcos Galván-López | Linear detectors on an LLM's activations can scan every reply for safety-relevant behaviours, such as harmful content, prompt injection or a drift away from its assistant persona. They are cheap to run and can give a signal before the model finishes replying, which makes them a practical runtime defence for deployed models. A team that relies on these usually scans for multiple behaviours, and each detector works only on the model it was trained on. When the team moves to a different model, for example a new release or a larger size, it has to train every detector again. This means extracting the new model's activations on every labelled set, and sometimes those texts are private or no longer available. We test whether translating the detectors is a viable alternative. A ridge regression between the two models' activations, fit on a few hundred ordinary user chats with no labels, can turn each old detector into one for the new model. Across eight models of five families and seven behaviours from earlier papers, a moved detector comes on average within about .02 AUROC of a detector retrained on all labelled texts. The translator costs about as much as five retrained detectors to build, and with some labelled texts of the behaviour on the new model, refitting the moved detector on them gives a better detector than training one from scratch on the same texts. Detectors trained only on English texts also detect these behaviours in seven other languages, and keep this ability when moved, staying as close to the new model's own detectors as in English. |
| 2026-12-07 | [AI Safety: How Would We Know? Optimization, Evidence, and Assurance](http://arxiv.org/abs/2612.11547v1) | Zachary Robertson | How do we know if an AI system is actually safe: not just in principle or a benchmark, but under deployment and optimization pressure? This book explores this question from the point of view of assurance: developing and assessing arguments for safety claims under explicit assumptions. This often involves composing empirical observations and analysis into valid claims. It begins with model behavior as the unit of analysis, then progressively expands that boundary to agent policies, interaction processes, and the institutional ecosystem. It examines what types of assurance are required as optimization pressure in increasingly capable systems exploits misspecification, incomplete evaluation, feedback processes, and institutional structure. It asks what evidence would support an assurance claim, what makes an evaluation valid, and whether governance structures allow people and forums to demand evidence, challenge decisions, and hold institutions accountable. |
| 2026-12-07 | [Culture-Dependent Refusal Disparities in Large Vision-Language Models](http://arxiv.org/abs/2612.11496v1) | Phillip Howard, Xin Su et al. | As large vision-language models (LVLMs) are deployed in real-world environments, it is critical to ensure their safety guardrails are robust to the wide variety of visual contexts which they encounter. An LVLM's propensity to refuse potentially harmful prompts (i.e., its refusal response) is a central component to its overall safety behavior. Despite this importance, the sensitivity of an LVLM's refusal response to visual contexts across different cultures has been relatively understudied. To address this gap, we evaluate the refusal behavior of popular LVLMs under counterfactual changes to cultural contexts depicted in input images. Specifically, we conduct comprehensive experiments investigating how the refusal rate of LVLMs differs for benign and harmful prompts across counterfactual image sets which depict the same person in different religious, national, and socioeconomic contexts. Using a two-stage approach, we first screen the refusal behavior of six LVLMs to identify model-prompt pairs which exhibit a high degree of refusal variability and then conduct a second stage of generation for identified prompts to robustly estimate the magnitude of cultural context refusal disparities. Across 17.2 million analyzed LVLM generations in the two stages, we identify replicable context-driven effects for both over-refusal of benign prompts and under-refusal of harmful prompts across all six evaluated LVLMs. Through controlled interventions on input images and text prompts, we further show that these disparities are driven by the meaning of the background scene and that they persist when the text introducing the image is removed or rephrased, with fairness instructions mitigating them only partly. These findings show that whether an LVLM helps or refuses can depend on the cultural setting in which a user appears, posing a challenge for the fair and safe deployment of multimodal systems. |
| 2026-12-07 | [Suppressed Visual Representations Resurge via Knowledge Internalization in Multimodal Reinforcement Learning](http://arxiv.org/abs/2612.11472v1) | Yanping Wu, Zhihao Lin et al. | Visual modality suppression poses a significant challenge in multimodal reinforcement learning. Images carry rich scene information, yet their representations often develop more slowly than those learned from low-dimensional structured inputs and therefore receive progressively lower attention during fusion. Existing methods mitigate this imbalance through training schedules, gradient modulation, representation-level constraints, and modality dropout, but the training dynamics that progressively suppress visual learning remain insufficiently understood. We identify a self-reinforcing loop consistent with this suppression: attention weights directly scale visual-encoder gradients, so lower visual attention can weaken parameter updates and slow representation learning, while the resulting representations may receive still lower attention, potentially driving visual-encoder gradients into dormancy. To break this loop, we propose Visual Resurgence, which casts task-relevant knowledge from the early-dominant structured modality as an auxiliary prediction target for a perceptual pathway that does not access the dominant modality. The resulting prediction error supplies gate-bypassing gradients, while dominant-modality masking and ranking supervision promote attention reallocation toward vision, thereby preventing visual-gradient dormancy and sustaining visual-encoder learning. Highway-driving experiments show that our method sustains visual-encoder gradients, restores visual attention, and improves reward without gradient monitoring or rescaling. When both the dominant structured input and the external safety shield are removed at deployment, our method degrades more gracefully than the baseline, suggesting that its perceptual representations retain task-relevant knowledge. |
| 2026-12-07 | [Conservative Reliability Assessment of Safety-Critical Software that Continually Learns from Experience](http://arxiv.org/abs/2612.11386v1) | Rabiu Tsoho Muhammad, Kizito Salako | Continually learning safety-critical software poses a fundamental reliability assessment challenge, because the software's failure propensity can change in response to feedback the software receives whenever it succeeds or fails during operation. A sufficiently effective learning algorithm can be expected to improve the software as operational experience accumulates---operational evidence of such improvements (e.g. favourable sequences of software successes and failures) can engender confidence that the software is very likely to succeed on future tasks. Conservative software reliability claims must therefore balance three interacting considerations: learning-induced reliability variability, evidence-based confidence in the effectiveness of the learning algorithm, and operational evidence comprising observed software successes and failures. By extending conservative Bayesian inference (CBI) methods for software reliability assessments, we show that reliability claims can be sensitive both to the form and strength of confidence that can justifiably be placed in the learning algorithm and to the horizon of past software operation over which that confidence is expressed. Strikingly, even very high, justifiable confidence in a highly effective learning algorithm may nevertheless support a very high probability of the software failing on the next task, given the software's operational history. We show how this and more favourable conservative claims can arise in practice. |
| 2026-12-07 | [Careful with your Decisions: Attacking LLMs with Shared-backbone Decision Models](http://arxiv.org/abs/2612.11370v1) | Yusuf Hussein, Kobe Sauwens et al. | Model providers expose large language models (LLMs) as black boxes, through APIs that return little more than the model's output. This makes attacks such as jailbreaking, prompt injection, and model distillation more difficult and expensive. We show that decision models (DMs) that share a backbone with a provider's LLM are effective surrogates for these attacks. A DM responds to natural language questions by deciding between a user-defined set of options and providing a confidence score alongside its decision at a lower cost per query than LLMs.   We present a newly emerging attack vector in which a black-box attacker is able to use a DM that shares a backbone with a target LLM as a surrogate model for attacking the target. Our results show that by integrating a decision model into existing attack methods, an attacker is able to significantly reduce the number of queries to the target LLM and the overall cost of finding successful attacks across jailbreaking, prompt injection, and model distillation. We further show that exposing shared-backbone DMs leaks a signal similar to that of an LLM's token probabilities. We demonstrate the risks associated with deploying shared-backbone decision models using the OpenAI and Gemini Decisions APIs and show it is feasible to conduct jailbreaking, prompt injection, and model distillation attacks on proprietary production LLMs. |
| 2026-12-07 | [The Manchester Inhomogeneous Radiation Chemistry by Linear Expansions (MIRaCLE) Toolkit: From Homogeneous Water Radiolysis to Processes Involving Immersed Surfaces](http://arxiv.org/abs/2612.11334v1) | Fred J. Currell, Marcus Webb | Here we show, using the Manchester Inhomogeneous Radiation Chemistry by Linear Expansions (MIRaCLE) toolkit, how thin-layer water experiments could diagnose chemical processes at immersed surfaces undergoing radiolysis. Stable bulk hydrogen and peroxide inventories retain a memory of fast interfacial chemistry. Matched electron and VUV calculations reveal source-dependent product responses, with illustrative oxygen and organic-impurity comparisons confirming their persistence under the conditions examined. Implementation of homogeneous and spatially inhomogeneous calculations, symmetry, boundary conditions and time-dependent sources is illustrated. Thin-layer simulations then compare four hypothetical hydrogen-surface mechanisms over 0.1 s. With synthetic observations and an illustrative error model, the analysis demonstrates the feasibility of the proposed experiments and the importance of multichannel measurements: joint hydrogen and peroxide readings under electron and VUV irradiation constrain different combinations of surface processes. This analysis demonstrates a ready route for MIRaCLE to support safety-case work by propagating joint laboratory constraints into carefully bounded plant-scale predictions. |
| 2026-12-07 | [SafeGrad: A Severity-Graded Benchmark for Safety Evaluation, Defense, and Attack of Text-to-Image Models](http://arxiv.org/abs/2612.11292v1) | Duc Minh Vo, Jiaxuan Li et al. | Real adversaries do not ask ``is this safe'' -- they escalate gradually, probing defenses one shade of risk at a time. Text-to-Image (T2I) safety benchmarks, by contrast, still ask the binary question, which cannot locate where on the severity spectrum a model's protection fails. We present SafeGrad, a severity-graded benchmark of 1,026 adversarial ladders (4,104 prompt--image--explanation triplets) spanning 11 risk categories: each ladder co-escalates a single scenario through four rungs (L0 Safe, L1 Low-, L2 Mid-, L3 High-risk) under matched generation conditions. All ladders are constructed automatically by our Adversarial Severity Ladders (ASL) pipeline---no manual prompt authoring. Evaluating 6 T2I models, 9 defenses, 6 filters, and 6 attacks, SafeGrad reveals a universal safety gap invisible to binary benchmarks: pooled harmful generation climbs from 1.7% at L0 to 65.8% at L3, with the steepest jump (+28.0pp) at the L1->L2 boundary; binary-calibrated defenses suppress relatively more harm at L1 than at L3 yet leave the largest absolute residual harm at L2--L3, and standard filters stay largely flat across severity, missing the L1--L2 band and much of L3. The gap is closable: a severity-aware filter fine-tuned on ladder data cuts the bypass rate from 52.2% to 2.2% against the protocol-matched zero-shot backbone (88.0% unguided), outperforms all six baselines, and transfers across model families and to fresh generations from every model under prompt-aware inference---evidence the gap is trainable rather than intrinsic. SafeGrad and the ASL pipeline will be released for boundary-aware safety research at https://vmdlab.github.io/safegrad. |
| 2026-12-07 | [Unguided Automatic Jailbreaking](http://arxiv.org/abs/2612.11264v1) | Amos Groß, Daniele Lunghi et al. | Malicious users can manipulate LLMs into producing harmful outputs through crafted prompts, known as jailbreaks. To search the vast prompt space, automated red-teaming prescribes strategies that tell the attacker how to build jailbreaks and fixes an interaction structure that governs how its messages are spread across sessions with the target. Both constraints limit how far the attacker can adapt to the target's responses, a cost prior work has largely treated as negligible. We challenge this with TabulaRasa, an attacker that receives neither a strategy nor a prescribed interaction structure and builds jailbreaks however it sees fit, using only black-box access and a small uncensored open-weight model on a single consumer-grade machine. Across every attacker-victim pair we test, it matches or beats state-of-the-art baselines, and adding strategies does not help. It jailbreaks well-defended frontier models, reaching a 42% success rate on Claude Sonnet 5.5, 62% on Gemini 4 Argon, and 53% on Claude Opus 5.5 with a stronger open-weight attacker. The transcripts reveal two mechanisms. First, an attacker given a strategy hyperfixates on it and stops adapting to the target's feedback. Second, a refusal or classifier block poisons the rest of a session, so a fixed interaction structure wastes attempts in contexts that can no longer succeed, while an unconstrained attacker abandons the poisoned session and continues elsewhere. Prescribing strategies and interaction structures therefore offers no measurable benefit and can hinder adaptation. Effective jailbreaking of frontier models no longer takes elaborate machinery, which widens the set of attackers providers must defend against. |
| 2026-12-07 | [SURA: A Modular and Reconfigurable Architecture for Heterogeneous Surface and Underwater Robotic Systems](http://arxiv.org/abs/2612.11216v1) | Salvador Lopez-Barajas, Ines Perez-Edo et al. | Marine robotic operations increasingly rely on heterogeneous teams of surface and underwater vehicles with different sensing, actuation, navigation, and intervention capabilities. However, integrating these platforms into a common operational framework remains challenging due to differences in hardware interfaces, control architectures, communication requirements, and mission functionalities. This paper presents SURA (Surface and Underwater Robot Architecture), an open-source, modular, and reconfigurable ROS 2-based architecture for heterogeneous marine robotic systems. SURA organizes the software stack into reusable modules for hardware interfacing, perception, state estimation, control, mission execution, and system supervision, allowing platform-specific components to be independently configured. A transversal safety and supervision framework monitors system health, communication, power, and operational constraints, enabling fault-aware mission execution and predefined safe behaviors. The architecture supports platforms ranging from survey-oriented autonomous surface vehicles to intervention-capable underwater robots equipped with robotic manipulators. Its modularity enables sensors, controllers, actuators, and mission capabilities to be added or exchanged without redesigning the entire system. SURA is evaluated through simulations and real-world experiments involving autonomous surface navigation, bathymetric and underwater mapping, underwater vehicle control, and manipulation-oriented operations. The results demonstrate the capability of SURA to support heterogeneous platforms and mission requirements under a unified software framework, facilitating system reconfiguration, component reuse, and the deployment of complex cooperative marine robotic applications. |
| 2026-12-07 | [Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths](http://arxiv.org/abs/2612.11172v1) | Hen Davidov, Bat-Sheva Einbinder et al. | LLMs are highly capable, yet they may still be imperfect with respect to a variety of success criteria, such as safety, contextual faithfulness, or reasoning. Given such a criterion, we seek to take a capable, trained LLM and tune it to increase its rate of successful responses. Raising this rate requires changing the responses that would fail. Changing a response that would succeed is, in contrast, an unnecessary intervention: it cannot raise the success rate, and it risks properties that the criterion does not measure. We formalize this tradeoff as raising the success probability while controlling the rate of unnecessary interventions, and derive Q-Filtered Decoding (QFD) from this formulation. At each step, QFD removes the candidate tokens whose probability of leading to a successful generation falls below a threshold. With these probabilities known exactly, QFD's threshold determines a lower bound on the probability that it leaves a successful generation of the base model unchanged. In practice, QFD estimates these probabilities for all candidate tokens at once with a single matrix applied to the model's final hidden state, adding at most $0.25\%$ to its parameters and leaving the base model's weights frozen. QFD achieves a median throughput of $99.7\%$ of the base model's. On nine task-model pairs covering mathematical reasoning, contextual faithfulness and harmful compliance, QFD at the largest intervention strength we evaluate raises the success rate by $0.02$-$0.21$ while leaving $17$-$41\%$ of the base model's successful generations unchanged. We compare it with the baselines that reach its success rate. On seven of the nine pairs, each of these baselines leaves less than $4\%$ unchanged. On seven, QFD tuning overcorrects the least, for example by refusing the fewest safe requests. |
| 2026-12-07 | [Mathematical Modeling of Structural Vibrations with Memory Effects](http://arxiv.org/abs/2612.11066v1) | Ioannis Dassios | In civil engineering, understanding how buildings, bridges, and other structures respond to external forces, such as earthquakes and wind, is important for ensuring their safety and structural performance. An important aspect of this response is damping, which describes the dissipation of energy during structural motion. Classical mathematical models describe damping in terms of the instantaneous velocity of the structure. However, in structures containing certain materials or damping devices, the response may also depend on the previous history of motion. The proposed research aims to investigate how such effects can be incorporated into mathematical models of structural dynamics through fractional operators. These operators extend the classical concept of differentiation to noninteger orders. The main research questions concern the conditions under which the resulting differential equations admit solutions, whether these solutions are unique, and how they can be determined. Particular interest is given to the influence of the selected fractional operator and the structural parameters on the solvability and dynamic response of the system. |
| 2026-12-07 | [Cross-model Refusal Transfer](http://arxiv.org/abs/2612.11053v1) | Anthony Nguyen, Wenjun Lin et al. | Safety alignment in large language models normally requires post-training repeated from scratch for every new model family. We introduce Cross-model Refusal Transfer (CRT), a gradient-free method that transfers refusal behavior from an aligned donor LLM into an unaligned recipient from a different architecture family. CRT learns an orthogonal map between model spaces to transport and purify the donor's refusal direction, then permanently writes it into recipient MLP weights via closed-form conditional editing. Across four cross-family pairs spanning four model families, CRT reaches up to an 85.3% Safe Rate on held-out harmful benchmarks while preserving general capabilities and low over-refusal. |
| 2026-12-07 | [SPARE: Learning Safety-Aware Shared Control of Quadrotors](http://arxiv.org/abs/2612.11025v1) | Haotian Wang, Zhonghan Tang et al. | Quadrotor teleoperation in dense, unstructured environments is challenging because pilots must issue velocity commands while continuously managing local collision risk. Shared control can reduce this burden where control authority is distributed between a pilot and an autonomous system to achieve safer execution. Existing methods, like shared control in navigation or landing, often rely on predefined goals or task signals, leaving open how to learn local obstacle avoidance when the pilot continuously determines the desired motion. We present SPARE, a shared control method for quadrotor obstacle avoidance assistance using end-to-end residual reinforcement learning. Given local LiDAR observations and proprioceptive state, SPARE directly predicts a velocity correction and adds it to the original pilot command to form the assisted command. SPARE therefore requires no intent inference, global goal, or reference path. SPARE augments PPO with a risk estimator to evaluate both the pilot and assisted commands, using them to regularize the actor update and shape the reward respectively. This allows the policy to better balance fidelity to the pilot with collision avoidance. We train SPARE in Isaac Sim and evaluate it with a lightweight deployment velocity guard in Gazebo and on a physical quadrotor. Across 600 simulation trials, SPARE achieves 88.0% success (68.3% without the guard), compared with 65.7% for a standard PPO policy that directly predicts velocity, 58.8% for a guarded control barrier function (CBF) filter, and 41.8% for local MPC planning. It also lowers proximity exposure, preserves pilot intent more faithfully, and transfers directly to physical flight under LiDAR-equivalent perception, while outperforming CBF and MPC in a user study. |
| 2026-12-07 | [HALO: Jailbreaking Embodied Agents via Hierarchical Abstraction-Level Obfuscation](http://arxiv.org/abs/2612.10967v1) | Zonghao Ying, Huize Luo et al. | Recent advances in vision-language models (VLMs) have expanded the capabilities of embodied agents, enabling their deployment in human-centric environments such as homes, warehouses, and hospitals. Unlike digital chatbots, whose compromises typically result in harmful text, attacks on embodied agents can cause physical damage and even endanger human lives. However, existing deployments often assume that embodied agents inherit the safety protections of their aligned foundation models. We show that this assumption does not hold: text-centric safety alignment primarily protects high-level language processing, leaving perceptual grounding and low-level action execution vulnerable. We term this vulnerability \emph{cross-layer safety misalignment}. To investigate it, we propose \textbf{HALO} (Hierarchical Abstraction-Level Obfuscation), a single-shot, black-box jailbreak framework that distributes malicious instructions across the agent's processing hierarchy. Specifically, HALO uses benign context to evade high-level safety filters, represents sensitive objects through seemingly innocuous visual attributes to exploit VLM-based grounding, and encodes hazardous operations as low-level action primitives. Experiments on SafeAgentBench and BadRobot demonstrate the effectiveness of HALO, achieving attack success rates of 59.3\% for planning and 54.5\% for action execution, up to 3.6$\times$ higher than prior methods. Notably, HALO achieves a 46.2\% success rate in direct physical harm scenarios, where existing baselines remain near zero. Further evaluations demonstrate its effectiveness across four mainstream agent frameworks and against four representative defenses, highlighting the limitations of existing safety alignment and the need for protection that extends throughout the embodied agent pipeline. |
| 2026-12-07 | [Adapting Sinhala Moderation to New Writers: A Matched-Writing Benchmark at a Fixed Human-Review Budget](http://arxiv.org/abs/2612.10911v1) | Umesh Tharuka Malaviarachchi | Sinhala moderation systems must handle native script, Romanized Sinhala (Singlish), and Sinhala-English mixed writing. We study targeted personal harassment using three authored collections with 230 scenarios and 690 messages. Each scenario was submitted in three intended writing forms. A character n-gram classifier attained 73/75 correct decisions (97.3%) on a grouped pilot test. IndicGuard and MrGuard-3B attained 42/75 (56.0%) and 35/75 (46.7%) under a mapping from their broader safety policies to the local labels. The unchanged character classifier attained 94/150 (62.7%) on a separate collection from new writers. In the frozen four-writer evaluation, adding 72 labeled examples from earlier writers reduced harmful messages automatically allowed from 30/120 to 0/120 when each character classifier routed 24 of 240 messages to review. Safe messages automatically blocked fell from 9/120 to 5/120, with an exploratory interval that included zero. An XLM-R comparison added after the original evaluation produced 96/120 missed harms before adaptation and 66/120 afterward at the same budget. These results describe transfer and adaptation on one authored evaluation set. |
| 2026-12-07 | [SafeSG: Detect Late, Repair Early with Scene Graphs for Safer Next-Scale Autoregressive Image Generation](http://arxiv.org/abs/2612.10820v1) | Samarth Raina, Renjith Prasad Kaippilly Mana et al. | Open-weight text-to-image models can be prompted to produce harmful images, such as graphic violence or nudity, and making them safer without degrading what they draw remains hard. Existing defenses erase unsafe concepts, steer sampling or fine-tune on safety data, but they often remove only part of the harm or alter the scene well beyond it. Even methods that localize their edits do not say which objects made an image harmful, so their repairs cannot be checked and training cannot focus on the content that caused the harm. We propose SafeSG, a two-part method for next-scale autoregressive models. Both parts use a scene graph read from the model's own intermediate previews, with each object scored for harm. Scene-Rewind repairs a generation while it runs. We find that in these models harm is decided early but revealed late: a vision-language judge detects it reliably only midway through generation, when rewinding a little no longer removes it. Scene-Rewind therefore checks for harm at that midway point, rewrites the scene description from the graph and regenerates from an early scale. Scene-Graph Repair Tuning (SGRT) then fine-tunes the model on these repairs inside the graph-flagged regions, so that it draws less harm and repairs succeed sooner. On held-out violent prompts, SafeSG cuts the harmful outputs of Infinity-8B from 98% to 8-14%, well below the best published methods, without harming benign prompts or image quality; on adult art-study prompts, it reduces detected nudity from 62% to 1%. Scene graphs thus make it possible to detect, repair and train against harm at the level of the objects that cause it, with every change open to inspection. Code and resources: https://samarthraina.github.io/SafeSG/ |
| 2026-12-07 | [Does LLM Unlearning Really Forget? Auditing Membership via Relative Rank Comparison](http://arxiv.org/abs/2612.10811v1) | Shuai Liu, Yiyou Han et al. | Large language model (LLM) unlearning aims to make models behave as if selected training examples had not been used, reducing privacy and safety risks while preserving model utility. Membership inference attacks (MIAs) audit unlearning by testing whether forget examples remain distinguishable from held-out examples. The reliability of an unlearning audit therefore depends directly on the strength of the MIA used for evaluation. A weak MIA may fail to separate forget and held-out examples and make incomplete forgetting appear successful. Most existing MIAs against LLMs can underestimate residual membership risk because they score the same token likelihoods that likelihood-based unlearning explicitly suppresses. To fill this gap, we introduce Soft Reference Boundary Crossing (SoftRBC), which compares the unlearned model against a separate reference model that has not undergone unlearning. At each position, the reference model ranks the possible next tokens, and SoftRBC selects the $K$ alternatives immediately above the ground-truth token. For each selected alternative, SoftRBC compares how strongly the two models prefer the ground-truth token over that alternative and records any increase in the unlearned model. Our evaluation covers eight unlearning methods on TOFU 1B and MUSE-News 7B models. SoftRBC achieves an AUC above 0.92 in every setting, revealing that all eight evaluated unlearning methods remain strongly detectable, whereas every baseline falls below 0.70 in at least one setting. On MUSE-News 7B, SoftRBC reaches a mean AUC of 97.5% and a mean TPR of 92.2% at 1% FPR, compared with baseline averages of 77.0% and 37.7%, respectively. The consistently high SoftRBC AUCs show that conventional MIAs can substantially underestimate residual membership risk and that reference-relative rank comparison provides a more reliable basis for unlearning audits. |
| 2026-12-07 | [Online Conformal Shielding: Safe Adaptation under Coupled Distribution Shifts](http://arxiv.org/abs/2612.10763v1) | Jaewan Choi, Yoonjae Jung et al. | Safe online adaptation requires balancing useful exploration with execution-time risk control. We identify two challenges: a safety-exploration imbalance between overly conservative and overly permissive control, and safety staleness, where risk control becomes outdated under coupled exogenous environment shifts and endogenous policy/scorer updates. We propose Online Conformal Shielding (OCS), a pre-execution safety framework for online adaptation. OCS selectively executes proposed actions or intervenes, updating its threshold from partial safety feedback while the task policy and scorer continue to adapt. Our generic reduction to online conformal abstention (OCA) transfers suitable selective-risk guarantees to shielding without explicitly modeling the source of distribution shift. We further develop a prior-aware OCA variant that uses pre-adaptation information to guide early threshold selection, with a well-placed prior improving the resulting safety guarantee. Under non-anticipating interaction, we establish a high-probability adaptive safety guarantee: at a prescribed interaction budget, the realized average safety cost among executed task actions is bounded by the target level plus an explicit finite-sample slack. On VLA manipulation in ManiSkill and continuous control in Safety-Gymnasium, OCS keeps the selective safety risk near the target level under coupled shifts, where policy-level safe RL and fixed shields exceed it, while executing over 95% of the steps on ManiSkill. |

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



