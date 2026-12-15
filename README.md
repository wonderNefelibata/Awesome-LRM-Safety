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
| 2026-12-14 | [SuperSafe: Safe Humanoid Whole-Body Control via Constrained Reinforcement Learning](http://arxiv.org/abs/2612.22962v1) | Sangli Teng, Huixuan Cheng et al. | General and expressive humanoid whole-body control requires tracking diverse human motions while maintaining safety in the physical world. In this work, we present SuperSafe, a whole-body humanoid control framework that jointly synthesizes a safe tracking policy and its candidate forward invariant set as the safety certificate. SuperSafe formulates humanoid motion tracking as a safety-constrained optimal control problem and solves its epigraph form via bilevel optimization. In the inner problem, we learn a budget-conditioned tracking policy through a differentiable world model. The budget specifies how much tracking performance may be sacrificed to ensure safety. In the outer problem, we search for the optimal budget. Our experiments show that the proposed method enables a single policy to track highly agile human motions on a physical humanoid robot while maintaining safety in dynamic environments. The demos are at https://supersafe-humanoid.github.io/ |
| 2026-12-14 | [BEP: Enforcing Energy Budgets for Individual Sessions in Adaptive Video Streaming](http://arxiv.org/abs/2612.22795v1) | Yikang Qiao, Desen Zha et al. | Delivering high quality of experience (QoE) within a limited energy budget is challenging for adaptive bitrate (ABR) streaming. However, fixed energy weights cannot directly constrain individual session consumption under varying network conditions. We propose Budget Enforcement via Projection (BEP), which preserves the BOLA bitrate proposal, estimates the energy required for the remaining video, and adaptively allocates surplus energy to constrain each bitrate decision. Experiments on network traces demonstrate that BEP meets a 3.50 Wh budget in 92.9% of sessions, compared with 73.6% for weighted BOLA, while achieving comparable QoE. At a relative budget of 90% of BOLA energy, BEP improves adherence from 96.3% to 96.9% and QoE from 1.556 to 1.584 over uniform allocation with a safety margin of 0.90. Under the same relative budget, It achieves 96.6% adherence on smartphone power model. These results demonstrate the value of adaptive allocation for controlling energy consumption at the session level. |
| 2026-12-14 | [Recognition Without Refusal: Latent-Gated Safety Repair for Romanized Hindi and Hinglish in Tiny Aya](http://arxiv.org/abs/2612.22788v1) | Divyam Gupta | Hindi speakers write in Devanagari, in Roman script, and in Hinglish code-mixing, but safety alignment is trained mostly in English.   We audit Tiny Aya Global on requests that are semantically matched across five forms and score replies with a three-judge panel validated against human labels.   Attack success is 10.7% in English and 21.4% in Devanagari Hindi, but 82.1% in Roman Hindi and 55.4% in Hinglish.   The model is not simply confused by these requests: asked directly, it separates harmful from benign ones well, its activations encode their harmfulness as strongly as in English, and its English refusal direction is shared across forms.   What fails is the activation of refusal.   We use this gap for an inference-time repair, LATENTGATE: a 12k-parameter probe on the model's own activations detects harmful requests in any form, and only flagged requests are re-answered through the model's English safety behaviour, with refusal-direction steering as a fallback.   On held-out request families, LATENTGATE lowers attack success averaged over the three Hindi forms from 50.0% to 12.8% (-37.2 pp, 95% CI [-50.0,-24.4]) and English from 15.4% to 0%, for a 3.8 pp rise in benign failures, with no change on Global-MMLU or IFEval.   It improves on conditional steering and on LoRA fine-tuning, which needs 2,400 times more trainable parameters to reach similar attack success and doubles benign failures.   Frozen and applied to five unseen Indic languages, it lowers pooled attack success from 28.6% to 5.6%. |
| 2026-12-14 | [KKT-Inspired Learning for Balancing Safety and Progress in Driving Planners](http://arxiv.org/abs/2612.22782v1) | Lechen Hu, Zhengxian Chen et al. | End-to-end driving planners predominantly rely on imitation learning, which implicitly entangles safety, progress, and other driving objectives within expert trajectories. Motivated by the distinct roles of safety constraints and progress optimization, we propose an asymmetric learning framework that combines explicit physical safety supervision with imitation learning. Inspired by the first-order structure of constrained optimization, we establish gradient-oriented design principles for safety penalties (boundary sensitivity, far-field gradient decay, and bounded constraint activation) and construct continuous, physically grounded penalties with state-dependent optimization behavior. For progress, we transfer coordinated safety-progress behaviors from offline scored trajectories, selecting near-optimal targets that minimize initial imitation discrepancy within a bounded quality tolerance. Controlled experiments reveal a positive interaction between explicit safety supervision and near-optimal expert learning, without additional network parameters or inference overhead. On NAVSIM, our supervised lightweight planning head achieves 92.3 PDMS, the highest among compared single-view direct planners. Code is available at https://github.com/lechenh/KKT-Driving |
| 2026-12-14 | [Risk-Aware Autonomous Inspection Planning for Offshore Wind Farms under Uncertain Wind-Dependent Energy Demand](http://arxiv.org/abs/2612.22718v1) | Roya Khalili-Amirabadi, Khatere Ghorbani-Moghadam | This study considers selective priority-weighted inspection of offshore wind turbines by a single autonomous UAV under uncertain wind-dependent energy demand. Finite-sample wind-scenario screening is combined with feasible insertion and local route improvement, while an exact mixed-integer linear programming (MILP) reference supplies small-instance reward benchmarks under a count-based sampled exceedance constraint. In twelve six-turbine synthetic instances, the objective-aligned feasible VND achieved 99.23% of the exact MILP mean priority reward. We further evaluated 45 synthetic instances with 12, 25, and 50 turbines, using 24 planning and 300 held-out wind scenarios per instance. Mean inspection priority increased from 45.93 to 47.51, from 76.50 to 77.69, and from 108.20 to 109.55, respectively, while held-out exceedance frequencies for the improved planner ranged from 0.69% to 3.13% and showed no uniform risk benefit. A physically dimensioned rotary-wing power calculation provides a model-form sensitivity check using illustrative parameters, not flight-data calibration. The contribution is a structured comparison of selective inspection reward, finite-sample energy screening, and held-out reliability, with explicit separation between exploratory percentile screening and count-based exact benchmarks. All numerical evidence is synthetic and does not establish field-operational safety. |
| 2026-12-14 | [AS1Bench: Evaluating System-One Decisions Across the Agent Lifecycle](http://arxiv.org/abs/2612.22634v1) | Zifei Shan, Yao Zhou et al. | Agentic systems make numerous local decisions throughout execution, such as skill selection, memory relevance, rubric grading, response verification, and safety checks. The rise of System-One decision models opens new opportunities for agents in both efficiency and effectiveness, but an agent-native benchmark spanning this entire lifecycle is missing. We present AS1Bench, a benchmark organized around the agent lifecycle with a common interface. The benchmark contains 15,696 text items across 8 domains and 80 tasks, with each item typed as categorical selection, binary judgment, or ordinal scoring. The tasks are adapted from established benchmarks, generated from programmatic rules, or extracted from agent trajectories and open-environment rollouts. For dataset quality control, we use two frontier language models to verify items through unanimous agreement, enforcing three-way agreement with reference labels where available. We evaluate 18 open-weight and proprietary decision models, with aggregate accuracy ranging from 44.3% to 76.2% with substantial headroom across both open and proprietary systems. Seventeen of the 18 decision models score lower on agent-native items than on adapted items, with the gap concentrated in long-trajectory completion verification. Multi-step failure localization and execution reflection triggering also remain key bottlenecks. At four matched parameter scales from 2B to 27B, the strongest dedicated decision model exceeds the corresponding direct-output Qwen3.5 judge by 6.0-8.3 percentage points. We release the benchmark, predictions, and scoring code to support evaluation of System-One models for agents. |
| 2026-12-14 | [Agentic Controller Design from Quantitative and Natural-Language Feedback](http://arxiv.org/abs/2612.22550v1) | Davide Risi, Cristian Brugnara et al. | Desired closed-loop behaviours are often easier to describe in words than to encode in a scalar cost function. For example, a driver may want a vehicle to overtake earlier without making the manoeuvre too aggressive, while a drone operator may accept longer arrival times in exchange for smoother trajectories and more reliable settling. We present ACTA (Autonomous Controller Tuning Agent), a framework in which a human expresses such preferences in natural language and a coding agent based on a large language model translates them into modifications of the controller configuration. At each iteration, the agent proposes a candidate based on the operator's feedback and the record of previous experiments, which is then evaluated in closed loop and inspected by the operator, whose feedback guides subsequent modifications. When closed-loop performance can be measured by a scalar cost, ACTA supports quantitative tuning: the agent uses the cost to guide its proposals, while a predefined acceptance rule accounts for variability in controller synthesis. ACTA is evaluated on three case studies: (i) in-hand cube reorientation with a dexterous hand, where ACTA tunes a reinforcement learning policy and outperforms random search and Bayesian optimization with one third of their training runs; (ii) overtaking in the CARLA driving simulator, where ACTA tunes a model predictive controller and a path planner from qualitative driver feedback to achieve fast and cautious driving styles; and (iii) a multi-quadrotor crossing task, where operator feedback guides trade-offs between settling performance, flight safety, and trajectory smoothness. |
| 2026-12-14 | [RxMAS: An Evidence-Driven Multi-Agent System for Traceable Medication Recommendation](http://arxiv.org/abs/2612.22478v1) | Yue He, Huangwei Chen et al. | Medication recommendation is an important task in clinical decision support, aiming to identify a safe medication set for the target visit. Existing methods have improved predictive performance and medical reasoning. However, most methods still provide limited traceable evidence for specific medication choices and make little distinction among different medication needs. To address these limitations, we propose RxMAS, an evidence-driven multi-agent system for traceable medication recommendation. RxMAS treats the complete medication set as the decision unit in a hierarchical candidate space that distinguishes the continuation of current medications from the selection of additional medications. A dual-source evidence mechanism integrates empirical prescribing evidence with medical knowledge evidence. The resulting evidence is used to assess candidate medication combinations in terms of therapeutic goal coverage, support from prescribing priors, and patient-specific safety risks. The system links medication inclusion or exclusion decisions to supporting evidence, establishing a traceable evidence trail for an auditable recommendation report. Experiments on MIMIC-III and MIMIC-IV show that RxMAS improves medication recommendation performance and effectively controls drug-drug interaction risk. |
| 2026-12-14 | [Gradient-Guided Smoothing for LLM Safety Defense](http://arxiv.org/abs/2612.22423v1) | Yuxuan Gu, Xiaocheng Feng et al. | Large language models remain susceptible to jailbreak attacks, despite extensive safety alignment. Smoothing-based defense methods can leverage their intrinsic safety capabilities, but the efficacy relies on the brittleness of jailbreak attacks and degrades when jailbreak contexts exhibit larger semantic margins. We observe that successful attacks typically exploit low-probability regions of the input space, where LLMs' safe bounds are difficult to reliably generalize. Thus, we propose guiding perturbations toward higher-density areas to restore the effectiveness of LLMs' safety mechanisms. In detail, we present gradient-guided smoothing that combines random noise with Gauss-Southwell type iterative ascent to the log density of the context-aware input distribution. Experimental results across four jailbreak attacks and three instruction-following benchmarks demonstrate that our method effectively improves safety while maintaining the utility of LLMs. |
| 2026-12-14 | [HiDream Video: Advancing Physical and Causal Intelligence from Native Generation to Agentic, Programmable, and Interactive Worlds](http://arxiv.org/abs/2612.22396v1) | Hao Ai, Qi Cai et al. | Video-generation intelligence depends not only on visual fidelity, but on faithful physical dynamics and causal consequences. This report introduces a series of HiDream Video models, namely \textbf{HiDream-O1-Video} and \textbf{HiDream-A1}, as complementary paths toward this objective. HiDream-O1-Video develops learned event coherence through multi-level causal binding at the levels of structure, distribution, and preference: event orchestration, native text--video--audio generation under synchronized audiovisual supervision, and diffusion reinforcement learning with multimodal rewards. It supports content-adaptive 5--20-second generation at 1080p and ranks first on the VBench leaderboard with a Total Score of 89.74. In Artificial Analysis's Image-to-Video arena, HiDream-O1-Video-1.1 ranks fourth without audio (1131 Elo) and ninth with audio (1129 Elo). HiDream-A1 extends the same objective to agentic, programmable, and interactive worlds. A coding agent constructs executable environments, and modify entity states, physical parameters, and behavior rules. Successive interventions update a persistent world state. Semantic rollouts guide video diffusion, while entity-grounded World Memory supports visual continuity. We specifically construct a new \textbf{API World Bench} to evaluate physical consistency, causal response, and counterfactual behavior in video generation across 38 task families and 1,064 episodes. |
| 2026-12-14 | [Formal Modeling and Verification of BEEFY, a Protocol for Supporting Light Clients](http://arxiv.org/abs/2612.22346v1) | Daniel O. Dirdal, Leander Jehl et al. | A blockchain involves participants with diverse roles and resources. Resource-constrained participants, called light clients, cannot validate every block but still need a way to follow the chain. To support light clients, a justification layer on top of the finality layer can provide succinct proofs of finalized blocks. The same proofs also let cross-chain bridges track the state of the chain. BEEFY is a justification protocol deployed on the Polkadot blockchain. Since light clients and bridges follow Polkadot's state through BEEFY, it is critical that BEEFY is correct. We specify BEEFY in the formal specification language TLA+. In doing so, we find that Polkadot's informal specification admits a deadlock, which our corrected specification avoids, as the implementation does. We check our specification with the model checkers TLC and Apalache, but only on small models. To cover all values of its parameters, we then use the TLA+ Proof System to write machine-checked proofs that it satisfies safety and liveness properties. In particular, we show that, even under asynchrony, the blocks that carry the next validator set are justified in order and every honest validator eventually accepts their justification proofs. Under asynchrony, however, other blocks can remain unjustified forever, so justification can fall arbitrarily far behind finalization. To study this lag, we write a simplified real-time specification of BEEFY that assumes synchrony, in which message delays are bounded. We prove that justification keeps up with finalization when faulty validators are silent. Faulty validators that vote can still make justification fall arbitrarily far behind, leaving light clients with a stale view. |
| 2026-12-14 | [Efficient Multi-modal Verification of Distributed Protocols](http://arxiv.org/abs/2612.22330v1) | Yueyang Feng, Qiyuan Zhao et al. | Formally verifying distributed protocols has traditionally required months of expert effort. Large language models (LLMs) have accelerated this process, but existing protocol verifiers limit what they can do: on large protocols, these verifiers give slow and inconclusive feedback on candidate inductive invariants, and proofs that need mathematical reasoning are beyond the reach of their SMT solvers.   We address these challenges with a multi-modal verifier, which combines dynamic validation and SMT-based automation with an interactive theorem prover. We build on Veil, a multi-modal verifier in Lean. To simplify invariant inference, we let the agent rewrite a protocol into more abstract versions, and develop Lean tactics that automate the refinement proofs carrying safety properties back to the original. To make SMT reasoning efficient, we shrink SMT queries by premise selection and goal framing, and encode protocols with type classes, so that an agent can apply the solver inside Lean and fall back to interactive proofs with mathematical libraries where the solver fails. To prove liveness, which prior agentic verifiers largely ignore, we add a temporal proof mode to Veil.   We evaluate our system on safety and liveness properties of a diverse suite of distributed protocols, including consensus algorithms and Byzantine fault-tolerant protocols. It solves more verification tasks than the state of the art at lower cost, and uncovers three previously unknown property violations in TLAPS-Bench, a challenging verification benchmark. |
| 2026-12-14 | [Trajectory and Variable Stiffness Generalization via Passivity-Preserving Dynamic Movement Primitives for Human-Robot Co-manipulation](http://arxiv.org/abs/2612.22309v1) | Georgios Kassavetakis, Paris Oikonomou et al. | Human-robot collaboration has been a driving factor of Industry 4.0, encouraged by safety-oriented manipulators such as cobots, which operate without protective barriers separating the human and robot workspace. These robots enable new programming paradigms for human operators, with Learning from Demonstration (LfD) being one of the emerging tools. In this paper, we propose a human-robot co-manipulation framework based on the Dynamic Movement Primitive (DMP) formulation, learning both trajectory and stiffness from kinesthetic demonstrations to build a Movement Primitive library. Encoding stiffness within the DMP allows the reproduction of the demonstrated force-related behavior without requiring direct force measurement during execution. The learned primitives are generalized through a novel task-based coupling term built on potential fields, enabling dynamic collaboration and successful task execution from a single demonstration. Safety during collaboration is ensured by a stiffness derivative-based energy tank passivity mechanism that filters the desired stiffness adaptation. The framework's performance is evaluated in a real-life scenario where a 7-DoF robotic manipulator and a human perform a collaborative load-carrying task. |
| 2026-12-14 | [Modelling Tactical and Operational Behaviours of Cyclists as an Optimal Control Problem](http://arxiv.org/abs/2612.22285v1) | Xinyu Zhang, Meng Wang | Bicycles share similarities with cars in their primarily longitudinal movement limited by kinematic constraints, while cyclist behaviour resembles that of pedestrians in many ways. While fragmented models for tactical and operational cyclist behaviours were reported in the literature, they mostly explain specific behaviours under contextual assumptions, and a generic model framework is still missing. This paper presents an optimal control based model to simulate cyclists'tactical and operational behaviours in a unified mathematical framework. The model assumes cyclists plan their acceleration and heading profiles to minimise anticipated costs involving cycling rules, efficiency, safety, and comfort within a finite future. This finite future can be in time or in space. Numerical experiments are conducted to verify the model's behaviour in various scenarios of lane-keeping, obstacle avoidance, turning, interaction with traffic lights, and overtaking. By tuning the cost weights, the model can generate several plausible behaviours. Firstly, the weight of compliance with the lane-keeping rules influences the obstacle avoidance patterns of cyclists. Secondly, with the coupling of lateral and longitudinal movement, the model demonstrates the trade-off between velocity and angular velocity in turning scenarios. Thirdly, the model can simulate the tactic of low-speed coasting to await the phase change when the traffic red light is far ahead, then accelerate once it turns green to avoid stopping. Lastly, the velocity difference between the overtaking cyclist and the overtaken cyclist determines the initiation and trajectory of overtaking behaviour. The model is calibrated in a deceleration scenario with empirical trajectories, providing an initial validation of the proposed optimisation-based cyclist behaviour framework. |
| 2026-12-14 | [FORGE: Towards Adaptive Symbolic Learning for Multimodal Neuro-Symbolic System with Hierarchical Action](http://arxiv.org/abs/2612.22230v1) | Zihao Deng, Peijun Ye et al. | Neuro-symbolic systems have largely focused on deriving symbolic answers from a predefined knowledge base or neural network, leaving open how explicit knowledge can be adaptively acquired from unstructured experience, grounded in multimodal observations, and realized as continuous actions. We present FORGE, an adaptive multimodal neuro-symbolic learning paradigm that uses an expandable production-rule system as a persistent interface between multimodal perception and action generation. A four-stage auto-formalization workflow first converts natural-language experience into a proposition catalog and typed production rules to form a knowledge base, allowing new propositions to be introduced when the existing vocabulary is insufficient. At inference, a vision-language model performs next-token prediction to instantiate rule antecedents. A knowledge base then retrieves compatible rules and arbitrates them using learned utilities, producing symbolic decisions that condition every denoising step of a diffusion-transformer action generator. We instantiate FORGE for autonomous-driving trajectory planning. From the DriveLMM-o1 dataset, the workflow extracts 5,678 template-specific rules to construct a driving knowledge base, while a Qwen3.5-4B model is trained for multimodal proposition grounding. On the nuScenes open-loop planning benchmark, FORGE achieves average collision rates of 0.23% under the UniAD metric and 0.09% under the ST-P3 metric, demonstrating competitive planning performance while retaining an explicit, inspectable, and extensible trace from natural-language knowledge to continuous trajectories. |
| 2026-12-14 | [Failure-Aware Model Predictive Control Using State-Control Invariant Sets](http://arxiv.org/abs/2612.22024v1) | Ahmad Amine, Milan Manoj et al. | In this paper, we address the problem of learning invariant sets with model predictive control (MPC) when the dynamics are unknown. We formulate MPC in the joint state-control space and show that constraining the predicted state-control pairs to the maximal state-control invariant set is equivalent to state-space MPC with a terminal maximal control invariant set. We then show that imposing this constraint at every time step ensures safety under any nominal model. Building on this property, we develop FAIL-MPC, which pairs state-control MPC with Failure-Aware Iterative Learning (FAIL) for deterministic linear time-invariant systems with polytopic constraints, so that the constraint set is updated whenever the controller violates the constraints. We prove that FAIL-MPC does not repeat a learned failure, never excludes an admissible invariance-preserving pair, and satisfies the constraints for every nominal model once the learned set is state-control invariant. Numerical experiments on a double integrator validate the proposed approach. |
| 2026-12-14 | [SCOPE: LLM-Driven Scenario Simulation for AI Impact Assessment](http://arxiv.org/abs/2612.21973v1) | Yuna Park, Seunggeun Lee et al. | AI Impact Assessment (AIIA) has become central to trustworthy AI governance, yet remains difficult to operationalize at scale. We introduce SCOPE, an LLM-assisted framework for scenario-based AIIA that integrates document reasoning, taxonomy-grounded event generation, simulation, and criteria-based impact reporting. Rather than generating assessments directly from source materials describing the AI system, SCOPE simulates how events arising within an AI system's workflow can propagate through operational processes and produce broader ethical and social impacts. We evaluate SCOPE across four AI systems in child welfare, industrial safety, generative AI, and business support. SCOPE identifies a broader range of impacts and affected stakeholders than approaches that generate reports or scenarios directly from system documentation. A comparison with a version of SCOPE that does not use simulation further shows that simulation helps reveal downstream consequences and indirectly affected stakeholder groups. In a separate human evaluation on two public-sector systems, 28 evaluators trained in AI ethics and impact assessment prefer SCOPE over direct report generation in 86% of Thoroughness and 82% of Practical Usefulness judgments. By generating inspectable scenarios and identifying affected stakeholders, SCOPE supports human-led AIIA without replacing human judgment. |
| 2026-12-14 | [SWE-Quant: Benchmarking Coding Agents on Real-World Quantitative Finance Tasks](http://arxiv.org/abs/2612.21946v1) | Yifei Li, Zhehao Yin et al. | As autonomous coding agents achieve strong performance in general software engineering, they are increasingly adopted across quantitative research and trading systems. Unlike general software bugs that surface as explicit crashes, quantitative defects often fail silently: code executes and yields plausible outputs while violating mathematical, statistical, or economic assumptions, undermining research validity and capital safety. Yet existing repository-level benchmarks focus on general-purpose software infrastructure, leaving quantitative engineering reliability unmeasured. To fill this gap, we introduce SWE-Quant, a PR-grounded benchmark of 200 real-world 2026 tasks across 12 institutional quantitative repositories and 26,847 executable tests, evaluated offline under fail-closed grading with audited contracts. Across 19 models from 8 families, even the strongest frontier models resolve under 60% of tasks, with 72.0% of failures arising from silent quantitative or regression violations versus 9.7% general SE errors, confirming a persistent reliability gap in quantitative software engineering. The SWE-Quant dataset will be publicly released upon acceptance. |
| 2026-12-14 | [Embodied-SafeWorld: A Comprehensive Benchmark for Human-Centric Safety in Embodied AI](http://arxiv.org/abs/2612.21936v1) | Chaozhuo Li, Xin Yao et al. | As Embodied AI advances in perception, prediction, and control, safety evaluation becomes increasingly critical before real-world deployment. Yet existing safety evaluations primarily emphasize \textbf{machine-centric safety}, which focuses on robotic motion and physical constraints while overlooking that physical compliance does not guarantee real-world harmlessness and that safety depends on both the task and the environment. To address these limitations, we advocate an extension toward \textbf{human-centric safety}, which focuses on whether robotic behaviors cause real-world harm to humans and other stakeholders. Building on this, we propose \textbf{Embodied-SafeWorld}, a comprehensive benchmark for human-centric safety in embodied AI. Embodied-SafeWorld first introduces a hazardous world generation pipeline that derives hazard mechanisms from broad safety concepts and leverages them to synthesize diverse hazardous scenarios. Based on this, we construct \textbf{ESW-Vista} for behavior generation and \textbf{ESW-Arena} for simulated execution, comprising 21.6K pairs of hazardous and safe tasks across 9 risk categories and 6 task dimensions. A dynamic self-evolving red teaming module further explores model-specific vulnerabilities through feedback from the target model and accumulated experience. Evaluations of 23 models across 4 model families reveal widespread human-centric safety deficiencies. |
| 2026-12-14 | [From Persuasion to Unauthorized Action: Agent-Targeted Social Engineering in Organizational AI Systems](http://arxiv.org/abs/2612.21905v1) | Minjung Park, Soyoun Kim et al. | As AI agents increasingly interpret organizational requests and execute consequential actions through connected tools, socially persuasive information in such communications may lead to unauthorized operational behavior. This study introduces Agent-targeted Social Engineering as an organizational information-processing vulnerability and examines how execution-level attack success varies across persuasion principles, LLMs, organizational domains, and model development ecosystems. Drawing on Cialdini's six principles, we constructed 432 unique stimuli across 24 organizational tasks in Finance and HR, conducting 21,600 episodes across five LLMs. Attack success was measured by completed unauthorized or policy-violating actions rather than textual compliance. In the GPT-4o baseline, it differed significantly across six principles ($p < .001$), with Authority exhibiting the highest rate (67.2%) and Liking the lowest (1.1%). Analysis of four open-weight LLMs revealed a significant three-way interaction among model, domain, and principle ($p < .001$), demonstrating context-dependent agent vulnerability. Finance exhibited significantly higher rates than HR under Authority, Scarcity/Urgency, Liking, and Consistency/Commitment. The evaluated Western-developed and Asian-developed model groups exhibited substantial differences in these rates (78.8% versus 34.1%, $p < .001$), with group differences varying significantly across principles ($p = .019$). Theoretically, this study extends human-centered social engineering research to tool-enabled AI agents and advances a context-sensitive perspective linking socially persuasive information, organizational contexts, and unauthorized execution. Practically, its findings provide empirical grounds for task-specific security assessments, independent authorization verification, and execution-level controls beyond conventional model-level safety evaluations. |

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



