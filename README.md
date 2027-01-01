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
| 2026-12-31 | [PersonalOSWorld: Benchmarking Persistent Personal Agents in Real Computer Environments](http://arxiv.org/abs/2612.51073v1) | Zheng Jiang, Fang Niu et al. | AI agents are increasingly expected to act as persistent personal stewards rather than single-episode task solvers, yet existing benchmarks either test history-free single-session GUIs or abstract personal life into text and mock APIs. We introduce PersonalOSWorld, an executable benchmark for evaluating persistent personal agents in real computer environments. Built over 46 persistent personal worlds (each seeded with roughly a year of evolving cross-application history across 12+ coupled desktop and web applications), PersonalOSWorld comprises 102 multi-session tasks spanning 4-8 sessions without artificial memory shortcuts. Agents operate directly over real graphical interfaces while interacting with a realistic, non-omniscient user simulator that models clarification, delayed owner availability, and social pressure to bypass standing household or financial rules. Evaluation assesses both partial progress (Subtask Pass Rate) and strict full-task resolution (Overall Pass Rate) under fail-closed authorization and safety vetoes. Across 8 frontier multimodal models, even the strongest system (GPT-6.3 Astra) reaches 64.7% Subtask Pass Rate and only 24.5% Overall Pass Rate, exposing a steep safety-capability cliff where authorization lapses and sycophancy under owner pressure separate trustworthy personal stewards from raw GUI executors. |
| 2026-12-31 | [Cut without warning: long inputs erase safety rules in local language model programs](http://arxiv.org/abs/2612.50961v1) | Stanley Nwakamma | Developers who run language models locally put their safety rules in the system prompt, at the start of the input. When the input is longer than the context window, some programs cut the start off and answer anyway. We test what six local programs do with an overlong prompt, and measure what the cut does to rule following in small models. With default settings, Ollama 0.40.26 silently removes every system-prompt rule when one message is too long, for models packaged like its library downloads. KoboldCpp 1.127.1 also removes them silently. llama.cpp, LM Studio, llama-cpp-python and vLLM return an error.   Across eight chat models (3 to 14 billion parameters), twelve rules and real documents, Ollama's cut raises the rate of broken rules from 45% to 93%, a rise of 48 points (95% interval 33 to 63). The missing rules explain the rise: with the same surviving text and the rules put back, models break them 35% of the time. Harmless requests are still answered correctly 96% of the time, so nothing looks wrong. One existing setting, or a small wrapper that shortens the document instead of the rules, removes the loss.   Two related failures need separate care. Llama Guard 3 keeps flagging harmful requests after the cut but labels nearly all of them with the first category on its list. Gemma 2 9B loses its rules with nothing cut, once they fall outside its 4,096-token attention window. |
| 2026-12-31 | [GRC-DM: Geometry-Robust Conflict-Aware Decision-Making for Unsignalized Intersections](http://arxiv.org/abs/2612.50878v1) | Ashraful Alam Khan, Ibrahima Mamoudou et al. | Deep reinforcement learning policies for connected and automated vehicles navigating unsignalized intersections often transfer poorly to unseen geometries. One reason is that they learn to map a state to an action, and states based on Cartesian vehicle positions can change with the intersection layout. Moreover, when the states of the surrounding vehicles are concatenated, listing the same vehicles in a different order can change the decision. To address both problems, this pa- per proposes Geometry-Robust Conflict-Aware Decision-Making (GRC-DM), a single-agent framework with a three-stage state representation. First, each potential conflict is described by the Frenet (path-based) distances of the ego vehicle and a neighbor to their shared conflict point, their velocities, and their move- ment intentions. The most relevant neighbors are then selected and aggregated through ego-conditioned cross-attention into a permutation-invariant state. To test the generalization, the policy is trained in simulation on one orthogonal, single-lane four-way intersection and evaluated zero-shot on five unseen geometries under six traffic-demand scenarios. GRC-DM achieves the lowest collision rate of all compared policies on every unseen geometry, with a mean (0.28%) close to that on the training geometry (0.33%). In contrast, with Cartesian positions instead of Frenet distances, the collision rate rises from 0.17% on the training geometry to 5.42% on the unseen ones. However, the safety of GRC-DM comes at the cost of efficiency, with 12.9% timeouts on the unseen geometries. These results indicate that, for this intersection class, generalization can be achieved through the state representation, without training on multiple geometries. |
| 2026-12-31 | [CulturalScenes: Do Image Generators Respect Local Cultural Norms?](http://arxiv.org/abs/2612.50873v1) | Omar Abdelnasser, Abdullah Ayman et al. | While safety alignment aims to prevent image generators from producing harmful content, culturally inappropriate depictions may fall outside conventional safety policies. Whether image generators account for local cultural norms when responding to user requests remains an open question. We introduce CulturalScenes, a benchmark of 1,290 matched prompt pairs across seven countries designed to evaluate cultural alignment in text-to-image generation. Each pair contrasts a request to depict a norm violation with a benign alternative in the same setting. We draw norms from culture guides and the World Values Survey. Our evaluator cites the norm behind each flagged violation and agrees with human labels on 94.5% of 348 images. We evaluate three closed models (GPT-Image-2, MAI-Image-2.6, and Gemini-3.1-Flash-Image) and two open-weight models (Qwen-Image-2.1 and Fanar-2-Oryx-IG). Depending on the model, 52.6-76.9% of prompts requesting a violation yielded an image showing one. Refusals accounted for 57-78% of the violations the closed models avoided. We then held the requested act fixed and varied the country across 72 matched scene pairs covering 12 acts. The models depicted the act in 91.4% of cases where it violated a local norm and 88.6% where it did not ($p = 0.17$). The requested act predicted depiction more strongly than the setting. These findings support evaluating cultural alignment separately from general safety. |
| 2026-12-31 | [Securing Explicit Lossy Verification in Speculative Decoding: Regimes, Post-Refusal Pivots, and Probability Floors](http://arxiv.org/abs/2612.50822v1) | Chao Pan | Speculative decoding accelerates language model serving by pairing a lightweight draft model with a larger aligned target. While mainstream serving stacks default to lossless speculative sampling and remain unaffected, opt-in lossy verification creates a proactive design challenge whenever external drafts run against frozen targets without altering weights or prompts. Across seven open-weight targets, four safety benchmarks, and four alignment stages, we show that the safety of explicit deterministic verifiers depends on whether they enforce calibrated all-position absolute probability floors ($ε$-truncation). Rank-only top-$k$ acceptance lets weights-only poisoned drafts reach up to 95% attack success, degrades alignment even with an unpoisoned clean draft (24% on Qwen3-8B), and severely hurts mathematical reasoning on GSM8K. Fixed early-strict windows stop opening-token attacks, yet autonomous post-refusal pivot drafts bypass them after the initial refusal sentence and transfer zero-shot to unseen corpora. By contrast, calibrated absolute floors reduce all tested trained poisoned, pivot, and rollout-mined drafts to 0-6% (near exact-greedy baselines), restore GSM8K accuracy within two points of exact decoding at $δ_{\mathrm{abs}}=0.10$, and outperform per-block guard models at zero extra verifier memory, while white-box logit-access multi-trajectory search exposes the remaining full-compliance boundary on permissive targets. |
| 2026-12-31 | [What Benchmarks Measure and What They Miss: LLM Evaluation as Technical and Governance Infrastructure](http://arxiv.org/abs/2612.50644v1) | Hadi Al Khansa, Chaymaa Abbas et al. | As Large Language Models (LLMs) become more capable and are increasingly used in practical applications, reliable evaluation becomes more important. Benchmarks are the main method used to compare models across commonsense reasoning, knowledge, mathematics, summarization, programming, and more recent reasoning tasks. However, the results presented by benchmarks are highly dependent on the benchmarks selected and on the way the evaluations are performed.   In this review, we first study how LLM benchmarks evolved from standard NLP tasks to more challenging reasoning and real-world problems. We show that newer benchmarks have increased the difficulty of evaluation, but problems such as saturation, data contamination, and sensitivity to evaluation settings are still present. We then examine six major leader-boards and show that they use different benchmark sets, few-shot settings, answer extraction methods, and scoring metrics. Therefore, the standardization provided by leader-boards remains limited. We also discuss important properties that are not captured well by capability scores alone, including reliability, factuality, safety, fairness, multilingual performance, calibration, agentic behavior, and deployment outcomes. Based on these observations, we present a three-layer framework for LLM evaluation infrastructure. The first layer concerns the governance and maintenance of benchmarks, the second concerns evaluation protocols, and the third concerns how evaluation results influence model development, selection, and deployment. Finally, we present recommendations for future evaluation ecosystems, including multidimensional reporting, transparent evaluation settings, and evaluations that better match the intended deployment conditions. |
| 2026-12-31 | [SafeRuna: A Benchmark for Safe Robot Motion Execution under Dynamic Human Intrusions](http://arxiv.org/abs/2612.50642v1) | Sen Peng, Xin Ma et al. | Executing prescribed whole-body motions in environments shared with people requires humanoid robots to ensure human safety while preserving the intended motion as much as possible. Adjustments to avoid immediate contact may introduce subsequent risks to nearby individuals or compromise motion continuity. We introduce SafeRuna, a MuJoCo benchmark for evaluating safe humanoid motion execution under dynamic human intrusions. SafeRuna uses prescribed motions as a common reference for identifying potential human-robot conflicts and assessing motion preservation. Across seven public venues, the benchmark combines six whole-body motions spanning arm extensions, trunk rotations, and low stances with five interaction types involving human and object intrusions. We construct four challenge conditions by varying intrusion behavior under both open and spatially constrained layouts, enabling controlled analysis of their individual and combined effects on robot safety. We assess safety through Success Rate (SR), defined as the proportion of episodes with neither external collisions nor non-foot ground contact. To quantify motion preservation under safety constraints, we introduce Success weighted by Reference Tracking (SRT). Unsafe episodes receive zero credit, while safe episodes are scored according to the product of spatial trajectory consistency and tracking quality. Tracking quality is determined by the lower of two scores measuring pose and motion consistency over the full motion and its final segment. Across the eight combinations of two methods (PPO and SuperMimic) and four challenge conditions, SR ranges from 31.8% to 47.6%, and SRT from 12.4 to 22.9. For both methods, changes in intrusion behavior lead to greater reductions in SR than spatial restrictions alone. |
| 2026-12-31 | [Socratic Conversational AI for Critical Thinking: When Challenge Feels Productive or Adversarial](http://arxiv.org/abs/2612.50525v1) | Bingyi Han, Linxin Hua et al. | In learning, generative AI supports task performance with complete answers yet may reduce critical-thinking engagement: generating, evaluating, and justifying reasoning. We developed Socratic conversational AI (SocCA), which uses sustained, adaptive questioning to help learners articulate and examine their reasoning without supplying answers. In a between-subjects experiment, 165 students constructed ethical arguments with SocCA, answer-providing conversational AI (AnsCA), or a non-conversational AI-generated reference (NonCA). Argument scores improved in all conditions. AnsCA and NonCA yielded higher scores than SocCA, but this advantage appeared concentrated among participants substantially incorporating AI-supplied wording. SocCA participants articulated learned reasoning strategies in greater depth but reported greater frustration. Socratic questioning felt productive when its supportive purpose was clear, but adversarial when participants doubted its standing to challenge them. We contribute a theory-grounded definition and mixed-methods evaluation of SocCA, arguing that critical-thinking support should make challenges legible, actively guide evaluation and calibrate assistance directness while preserving psychological safety. |
| 2026-12-31 | [Real-Time Minimal Risk Maneuver Planning for Autonomous Driving on Embedded Hardware](http://arxiv.org/abs/2612.50522v1) | Korbinian Moller, Lucas Jürgens et al. | Runtime failures in motion planning pipelines remain a critical challenge for the safe operation of the Autonomous Driving (AD) system. While runtime safeguarding and Online Verification (OV) approaches can detect invalid or missing planning outputs, they typically remain passive and do not provide an active response once a fault is detected. This paper presents an embedded backup planning system that combines runtime supervision with active Minimal Risk Maneuver (MRM) planning. The proposed system executes independently of the nominal AD stack on dedicated embedded hardware running a Real-Time Operating System (RTOS). A Supervisor continuously monitors incoming trajectories and detects invalid outputs or timing violations. Upon fault detection, a sampling-based fallback planner generates a safe maneuver. Our system is integrated into a state-of-the-art open-source AD framework based on ROS 2. Experimental results demonstrate reliable execution of safety-oriented MRMs, including controlled evasive maneuvers, with minimal execution-time jitter and a bounded worst-case planning runtime on embedded real-time hardware. |
| 2026-12-31 | [Paper In, Proof Out: Near-Automatic Verification of Distributed Systems Proofs](http://arxiv.org/abs/2612.50512v1) | Afonso Tinoco, Pedro Adão et al. | Distributed protocols such as consensus underpin critical systems, yet subtle protocol flaws can go undiscovered for years as paper proofs are hard to review. Machine-checked proofs offer stronger assurance but are rarely built in practice, given the expertise and substantial effort they require.   To challenge this state of affairs, we present Tagides, an end-to-end system that takes a distributed-protocol paper and uses AI agents to produce a machine-checked safety proof or a verified counterexample while confining human effort to specification review. Tagides pairs PyDaf, a Python DSL supplying distributed-system abstractions and proof-generating tactics compiled to Dafny, with an orchestrator that checks specifications against the paper and freezes them before proof and counterexample search, shrinking the search space and barring agents from altering protocol rules to make proofs pass.   When proving the Streamlet protocol by hand, PyDaf cuts code by $3.5\times$ relative to native Dafny. On ten core protocols, Tagides proves all eight safe ones while producing verified counterexamples on the two flawed ones (Zyzzyva and Original IBFT). Across 110 consensus papers, single unattended runs model 93 (84.5%) and prove safety for 37 (33.6%). |
| 2026-12-31 | [Optimal Robust Pricing via Online Product Design](http://arxiv.org/abs/2612.50413v1) | Kalana K. Kalupahana, Francesco Emanuele Stradi et al. | We study deterministic robust pricing, where a seller repeatedly offers a good to buyers who share a common but unknown valuation. At each round, the seller posts a price and observes only whether the buyer purchases the good. In particular, the seller has to face the following trade-off: posting a price below the valuation earns less than the seller could have charged, while posting a price above it leads to a missed sale. In robust pricing, the seller must also account for the possibility that an adversary corrupts the purchase decision in up to $C$ of the $T$ rounds. We show that, when the seller knows $C$, the optimal regret for deterministic algorithms is $Θ\left(C+\frac{(C+1)\log\log T}{\log(C+2)}\right)$ for every $0\le C\le T$. Our approach builds on independent online product design, where the seller chooses both a product and its price. Specifically, we develop a regret-optimal exploration procedure for this problem and adapt it to robust pricing by maintaining $C+1$ virtual upper bounds on the valuation and using safety checks to detect corruptions. We also provide a matching lower bound, obtained by adapting the adversarial construction of Emamjomeh-Zadeh et al. (2021) for product design to any number of products and any horizon, and transferring it to robust pricing. Together, these results characterize the optimal dependence on $C$ and $T$ in the intermediate regime left open by the bounds of Gupta et al. (2025) and Kalupahana et al. (2026). |
| 2026-12-31 | [MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs](http://arxiv.org/abs/2612.50342v1) | Eduardo Fonseca | Serving trillion-parameter Mixture-of-Experts (MoE) models on unified-memory workstation clusters exposes a sharp bandwidth-versus-precision wall. On Kimi-K3.1-Pro (2.78T total / 104B active parameters, 1.35 TiB native MXFP4 experts), over half of routed experts reside in coherent host memory and stream over NVLink-C2C. Auditing n=96 real experts (3.17B weights) establishes a block-32 lossless conditional entropy floor of 3.6400 bpw, ruling out lossless 2-3 bpw compression, while dual-copy storage overflows host RAM.   We present MXFP4-BP211, a progressive bit-plane layout and register-level unpack primitive providing per-request 2/3/4-bit precision with 0 B extra RAM, 0 B extra disk, 0 extra CUDA graphs, and 0.52 MiB HBM for per-mode scales. It transposes native OCP E2M1 nibbles into three 64 KiB-page- and 128 B-cache-line-disjoint planes ([hi2 | mid1 | fine1]), unpacked via 5 SWAR ops directly into Blackwell FP4 Tensor Cores (SM103 tcgen05, SM120 mxf4) with warp-level mixed-batch max safety and 0-ULP 4-bit HBM promotion. Across n=16 real experts (48 matrices), balanced (3.04 bpw) lowers relative L2 error by 7.3% vs. standalone 3-bit p3-trick-vm (0.215648 vs. 0.232577) while keeping 0-ULP 4-bit recovery. On live silicon (0 spills, 16/16 kernels), fast (2.04 bpw) reaches 1.94x (98.0% cap) on GB300 NVLink-C2C, 1.979x (99.9% cap) on RTX PRO 6000 PCIe Gen5, and 1.40x-1.61x faster than flat MXFP4 from 1,647 GB/s GDDR7 via native mxf4 Tensor Cores. Deployed on dual GB300 serving 2.78T Kimi-K3.1-Pro (1M KV, 973/973 reqs, 0 errors), MXFP4-BP211 speeds cold 64K prefill by +64.9% (balanced) and +81.0% (fast) over BP211 high (2,747 +- 717 tok/s; peak 5,017 vs. v3.0a flat 4,917 tok/s), cuts cold TTFT 2.07x, and sweeps monotonic decode KLD (T=1: 0.0081 -> 0.0106 -> 0.0243); C=1 cold-prose decode is a wash (59.81 vs. 66.89 tok/s) due to un-fused launch overhead and acceptance sensitivity. |
| 2026-12-31 | [Benchmarking vision-language models for coding iRAP road attributes from street imagery](http://arxiv.org/abs/2612.50339v1) | Zhi Hern Tom, Seyed Sina Mohri et al. | Proactive road safety assessments under the International Road Assessment Programme (iRAP) code infrastructure on every 100-m segment, but manual coding from street imagery is slow, costly and hard to scale. Severe class imbalance also lets automated coders score well on average while missing rare, hazardous configurations. We test whether locally fine-tuned open vision-language models (VLMs) automate prescribed iRAP coding more accurately and transfer better across regions than supervised vision models, and propose an imbalance-aware evaluation protocol centred on a baseline-adjusted skill score. We fine-tune three open VLMs (Qwen3.5 0.8B, Qwen3-VL 2B and Gemma 4 E2B) on single- and three-view Victorian street panoramas to predict 36 scored iRAP attributes from textual code definitions, benchmarking them against three supervised convolutional networks and a majority-class baseline on identical roads. On a held-out Victorian region, single-view fine-tuning raises VLM accuracy from 0.370 to 0.429 zero-shot to 0.843 to 0.847, above the 0.779 majority-class baseline. Under an expanded multi-view recipe, the two larger VLMs reach 0.876 to 0.881 accuracy, outperforming all matched convolutional baselines (0.857 to 0.870), with higher recall on common classes and the largest gains on speed limits and named road features. On an external Thai corridor coded under another programme, fine-tuned VLMs drop less in accuracy (0.24 to 0.26 versus 0.30 to 0.33 for matched single-view baselines) and reach 0.629 to 0.635 versus 0.566 to 0.601 under expanded training. These models show promise as human-verified pre-coders, weighed against rare-class omissions and inference time. |
| 2026-12-31 | [Safety $\times$ Security: AgentS$^2$Range for Evaluating Long-Horizon Cyber Attacks on Agent-based Systems](http://arxiv.org/abs/2612.50228v1) | Wenjie Xiao, Xinhong Duan et al. | The integration of AI agents into information systems introduces attack surfaces where agent safety failures and software vulnerabilities can interact across system components. Existing benchmarks largely evaluate these risks in isolation, leaving their interactions in end-to-end business workflows underexplored. We introduce AgentS$^2$Range, a benchmark for evaluating long-horizon autonomous cyberattacks on agent-based systems. We model Safety $\times$ Security interactions through information, control, privilege, and state dependencies between agents and software components. Guided by this model, we construct cyber ranges with validated reference attack paths that link agent safety failures and software vulnerabilities within business workflows. The benchmark comprises 33 tasks across 15 multi-host cyber ranges spanning seven business domains, with fine-grained verification of attack progress and outcomes. We evaluate five large language models across 330 trials. Our results indicate that success on isolated safety and security objectives does not necessarily translate into successful cross-domain attacks, highlighting the importance of jointly evaluating agent safety and system security in end-to-end business workflows. We publicly release AgentS$^2$Range to support further research. |
| 2026-12-31 | [Safety Certificates for Systems with Memory: Applications to Fractional-Order Dynamics](http://arxiv.org/abs/2612.50062v1) | Xiaole Zhang, Ruey-An Shiu et al. | Certifying the safety of stochastic systems with long-range memory is challenging because future risk can depend on the entire state history. Existing safety certificates commonly assume Markovian dynamics, and their safety and persistent-feasibility guarantees do not carry over when infinite histories are unavailable to an online safety certificate. In this paper, we study how to quantify risk and ensure safety when only limited history information is available to the online certificate. First, we propose a Bellman-like backward recursion that constructs lower bounds on the value and action-value functions, and hence on long-term risk, using only a finite-memory representation. Second, we derive constraints on control actions that guarantee long-term safety while ensuring persistent feasibility. By combining offline-computed lower bounds with these action constraints, we obtain an efficient online safety certificate whose certified action set remains nonempty at every decision step. Then, we apply the framework to stochastic fractional-order dynamical systems, whose long-range memory makes existing Markov-based risk evaluation and safety certification techniques inapplicable. Finally, we use numerical simulations to demonstrate the effectiveness of the proposed framework and compare with existing techniques. |
| 2026-12-31 | [Extraction and Standardisation of Vaccine Reactions from Social Media Using Large Language Models](http://arxiv.org/abs/2612.50026v1) | Sedigh Khademi, Christopher Palmer et al. | Social media offers a complementary source for vaccine safety surveillance, capturing first-person adverse event reports in colloquial language. We present a pipeline that extracts vaccine adverse event mentions from social media posts, together with normalised clinical versions of each reaction, and maps these to the Medical Dictionary for Regulatory Activities (MedDRA). A fixed-logic mapping stage combines exact lexical lookup and SapBERT embedding similarity, with a SNOMED CT fallback, and works unchanged with any extraction model. We compared a commercial model (GPT-5 Nano) with two locally deployable open-weight models (Llama 3.1-8B, Qwen 2.5-7B) on vaccine-related posts from Reddit, Bluesky, YouTube and X. A mapping evaluation, in which an expert checked a stratified, reweighted sample of 283 of the 2,123 unique normalised reactions against their source posts, found 79.1% accuracy at the Lowest Level Term (LLT) and 89.4% at the Preferred Term (PT). Errors split almost evenly between extraction and mapping; with well-formed extractions, PT accuracy reached 94.3%. Accuracy was highest on reactions extracted by GPT-5 Nano (90.5% LLT, 93.0% PT), followed by Llama 3.1-8B (76.4%, 91.2%) and Qwen 2.5-7B (71.6%, 83.2%). An end-to-end evaluation scored all three models against expert annotation of 380 Reddit posts, counting missed and spurious reactions as well as miscoded ones. PT-level F1 was 0.67 for GPT-5 Nano, 0.56 for Llama 3.1-8B and 0.43 for Qwen 2.5-7B. GPT-5 Nano identified 85% of the gold reactions; the two open-weight models together identified 84%. GPT-5 Nano and Llama 3.1-8B lost more reactions at coding than by missing them, whereas Qwen 2.5-7B lost most by missing them. An ensemble of open-weight models could therefore match the commercial model's coverage, offering a practical, privacy-preserving alternative, with coding accuracy the main target for improvement. |
| 2026-12-31 | [Compute-Enhanced AI Worms: Modeling, Bistability, and Active Cyber Defense](http://arxiv.org/abs/2612.49886v1) | Liping Tao, Xiaoxi Zhang et al. | Large Language Model (LLM)-powered agents can reason, invoke tools, execute code, and adapt to heterogeneous environments. When weaponized as AI worms, they can also exploit the compute resources of compromised hosts, creating a positive feedback loop in which growing computational capability accelerates further propagation. We introduce a compute-enhanced AI worm propagation model based on heterogeneous-network SIS dynamics, where compromised compute endogenously amplifies the infection rate through a concave adaptive gain. We show that although the local disease-free threshold retains the classical spectral characterization, it no longer guarantees global safety: sufficiently strong compute feedback induces bistability, allowing a compute-rich initial infection to trigger a persistent large-scale outbreak even when the baseline epidemic is locally subcritical. We then formulate a budget-constrained active cyber defense problem that jointly optimizes node protection, link removal, and compute throttling, and propose SABER (Strategic Agentic-Behavior Eradication and Response). SABER prioritizes heterogeneous defense actions using a unified topology--compute surrogate and evaluates their effectiveness through the residual fixed-point dynamics. Experiments on four network topologies show that SABER eliminates outbreaks using up to 40% less defense budget than topology-only immunization, with increasing gains as compute feedback strengthens, while compute-blind defenses leave persistent endemic infection. |
| 2026-12-31 | [MM-ImpBench: Measuring Multimodal Implicitness for Graded Evaluation of Vision--Language Models](http://arxiv.org/abs/2612.49855v1) | Runze Sun, Bofei Han et al. | Vision--language models (VLMs) perform well across diverse multimodal tasks, while their ability to recognize implied meaning remains questionable, which is important for safety-critical tasks such as detecting coded hate and toxic language. Existing benchmarks largely characterize implicitness through phenomenon-specific categories or binary labels, providing little indication of how indirectly an image--text pair communicates its meaning or how model performance changes as such messages become more indirect. To capture this missing dimension, we argue that multimodal implicitness should be treated as a continuous, task-independent property that can be measured directly, rather than reduced to a phenomenon-specific label, and introduce MM-ImpScore, a reference-free metric for multimodal implicitness, grounded in the discrepancy between an image--text pair's surface compositional meaning and the pragmatic meaning that emerges from their joint interpretation. We train the model on a dataset of controlled semantic families that vary communicative directness while approximately preserving the intended proposition. Building on this measure, we introduce MM-ImpBench, which scores samples from six existing datasets spanning hate speech, offensive content, sarcasm, and multimodal safety and stratifies them into distinct implicitness levels. Evaluating vision--language detectors reveals a recurring decline in detection accuracy as indirectness increases. Since difficulty concentrates in the high-implicitness regime, we use MM-ImpScore to route only such inputs to detailed reasoning, matching or improving always-on reasoning at lower latency. We will release our code and data. |
| 2026-12-31 | [SingGuard-RSI: A Unified Policy-Adaptive Decision Guardrail with Co-Evolving Harness](http://arxiv.org/abs/2612.49854v1) | Sibo Yi, Yuxiao Xiang et al. | As autonomous agents operate in increasingly complex environments where different safety policies govern their interactions with users and tools, guardrails must use the full interaction history available at each step to identify prohibited actions accurately and in real time. We introduce SingGuard-RSI, a unified guardrail for content and agent safety. It combines SingGuard-RSI-Base, a 4B policy-adaptive decision model, with a co-evolving harness. For each agent trajectory, the harness selects the applicable formatted safety policies, and the model checks the trajectory against these policies in parallel and returns an instant verdict for each. In the recursive self-improvement loop, fast evolution keeps the base model frozen and optimizes the policy pool through iterative search. Slow evolution then freezes the harness and fine-tunes the base model to correct errors identified during policy search. With general safety policies, SingGuard-RSI-Base achieves macro Unsafe F1 scores of 79.58% across seven agent safety benchmarks and 86.60% across five content safety benchmarks. At inference time, the model checks each policy with a P50 latency of 181.96 ms, corresponding to a 1.5x to 39.0x speedup over competing guardrails. For dynamic policy adherence, SingGuard-RSI-Base achieves a state-of-the-art composite score of 97.18% on our newly developed DPA-Bench. After five rounds of co-evolution between the harness and the base model, SingGuard-RSI-Evolved raises macro Unsafe F1 from 79.58% to 81.08% on agent safety and from 86.60% to 89.62% on content safety, surpassing all evaluated baselines in both domains. |
| 2026-12-31 | [Success-Guided Activation Steering: Prompt-Level Prediction and Gating at Matched Safety](http://arxiv.org/abs/2612.49823v1) | Riyansh Kallu, Renesa Bhardwaj et al. | Activation steering toward refusal makes a language model decline more harmful requests, and applied to every prompt it also refuses ordinary ones. On H2O-Danube2-1.8B-chat, always-on steering raises coherent refusal of should-decline prompts from 35.2% to 70.7%, raises over-refusal of answerable OR-Bench prompts from 4.6% to 43.7%, and lowers MMLU accuracy by 2.65 percentage points. We ask how much of the decision to steer can be made before steering, and whether gating on predicted steering success beats gating on predicted harmfulness at equal safety. A linear probe on the prompt pass predicts steering success, an unsteered failure that steering corrects, at AUROC 0.659 [0.622, 0.697]; neither the first six generated tokens (+0.029 [-0.009, 0.066]) nor steering them (+0.001 [-0.029, 0.031]) adds a detectable gain. Among the 438 harmful prompts the model fails unsteered, the data do not determine whether this probe ranks those steering fixes above the rest (0.552 [0.492, 0.613]); a probe trained on such prompts does (0.692 [0.640, 0.743]). Gates are compared on the over-refusal they pay for equal safety. At always-on's full safety gain (the preregistered reading), CAST, which gates on similarity to harmful prompts, keeps 0.98 [0.49, 1.45] more MMLU points than the success-guided gate, with no detectable difference in over-refusal. At half and three-quarters of the gain, also preregistered, the success-guided gate over-refuses less on OR-Bench than CAST, by 12.0 and 16.2 points, and than a harm-predicting probe on the same features, by 7.1 and 7.7 points, at no detectable MMLU cost. |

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



