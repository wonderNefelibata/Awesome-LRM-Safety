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
| 2026-12-11 | [Protective-Action-Decision-Making during Rapid-Onset Hazards: Critical Decision Sequences and Concerns among Households and Small Businesses in Oklahoma](http://arxiv.org/abs/2612.19002v1) | Samiha Karim Subah, Richa Bhattarai et al. | Effective risk communication and timely protective action are critical for reducing disaster risk, particularly during rapid-onset hazards such as tornadoes. This study examines protective-action decision-making during major tornado events in Oklahoma using 109 semi-structured interviews with affected household members and small-business owners. Interview transcripts were analyzed using qualitative thematic analysis to identify key behavioral, social, and contextual factors. Guided by the Protective Action Decision Model (PADM), individual behavioral decision trees were constructed for each interview and subsequently synthesized into consolidated household and small-business decision trees to capture decision pathways from warning reception through post-disaster recovery. Findings reveal that warning delays, unexpected hazard timing, shelter accessibility, household responsibilities, and physical limitations influenced the timing and sequence of protective actions. Trust and community networks supported warning verification and resource sharing played a critical role as well. While households primarily prioritized immediate safety and sheltering, small-business owners faced additional challenges related to infrastructure disruptions, operational continuity, and financial recovery. By integrating qualitative thematic analysis with decision-tree modeling, this study provides an interpretable framework for understanding how behavioral and contextual factors interact across sequential protective-action decisions. The findings offer practical insights for improving risk communication, strengthening community-based support networks, and identifying critical intervention points to enhance household and small-business disaster preparedness, response, and recovery. |
| 2026-12-11 | [Resilient Planning of Heterogeneous Robot Teams Under Signal Temporal Logic Specifications](http://arxiv.org/abs/2612.18953v1) | Yibo Zhang, Naifu Zhang et al. | Online emergency-response missions necessitate heterogeneous robot teams to adapt to dynamic task arrivals and deletions under stringent temporal constraints while ensuring safety. However, directly solving the coupled task-allocation and trajectory-optimization problem is computationally intractable due to its inherent combinatorial complexity. This paper investigates the resilient planning problem for heterogeneous multi-robot teams subject to signal temporal logic (STL) specifications. We propose a hierarchical two-layer framework: at the mission level, a task planner updates robot queues by lexicographically minimizing temporal-relaxation (TR) metrics for bounded dwell-window shrinkage; at the execution level, a path planner guarantees inter-robot safety via a control barrier function (CBF)-based safety filter. The synergy between these layers enables real-time adaptation to safety-induced delays and dynamic mission updates. Simulation results demonstrate the efficacy and resilience of the proposed framework, achieving high budget-admissible task completion rates while maintaining collision-free execution. |
| 2026-12-11 | [Text Preprocessing for Red Teaming of Large Language Models](http://arxiv.org/abs/2612.18946v1) | Erion Çano, Ivan Habernal | The growing popularity of LLMs (Large Language Models) comes with additional safety, security, and ethical risks because of potential misuses. Jailbreak attacks based on prompt optimizations or encryption transformations are able to obfuscate the malicious intentions of the adversary queries and retrieve unsafe responses from the models, reaching high success rates.   In this work, we perform LLM red teaming by exploring attacks based on simple text preprocessing operations which are very common in computational linguistics. They preserve both prompt and output readability, contrary to more complex attack methods such as those that encipher prompt transformations which render the adversary queries and the model responses unreadable for the humans. We stack the preprocessing steps one after another and direct them to the LLMs in the form of a decoding task.   Our attacks reach success rates between 0.119 and 0.599, indicating that this strategy is comparable to those of similar studies. On the other hand, unlike the similar attacks, it preserves human readability of both prompts and model responses which enables drawing extra insights. Furthermore, our attacks are harder to detect, simpler and easier to implement, and also faster to run, requiring almost no computation load on the side of the adversary. We hope that our findings will help future works about strengthening the defense mechanisms against advancing attacks. |
| 2026-12-11 | [Beyond Better Algorithms: A European Perspective on AI Deployment for Distributed Energy Systems](http://arxiv.org/abs/2612.18882v1) | Fabio Pavirani, Jonas Van Gompel et al. | Despite extensive research and strong experimental results, AI has not reached widespread deployment in power-system operations. Its appropriate role cannot be determined uniformly across the grid: the autonomy assigned to AI should reflect the consequences of its possible failures, with stronger safeguards and human oversight in safety-critical applications. However, even where substantial autonomy could already be justified, deployment remains limited. We argue that this is no longer primarily an algorithmic problem, but the result of three mutually reinforcing barriers: (i) practitioners lack credible real-world evidence on which to base trust; (ii) AI expertise and power-system practice remain insufficiently integrated; and (iii) current market and regulatory designs often fail to make AI-enabled services economically viable. We argue that long-term, operator-embedded projects on real assets should become a central research priority rather than a final implementation step. Such projects can demonstrate whether AI systems remain reliable and valuable under actual operating conditions, build the interdisciplinary capabilities needed for their integration and maintenance, and establish a viable path from experimental pilots to sustained operation. Progress in power-system AI should therefore be measured not only by improvements on simulated benchmarks, but by whether AI systems can be trusted, integrated, and sustained in practice. |
| 2026-12-11 | [Everyone can See, Few can Read: A Zero-Cost Encrypted Escape Channel for Large Language Models](http://arxiv.org/abs/2612.18866v1) | Wenchao Du, Yiming Wei et al. | Current safety oversight of large language models (LLMs) rests on a rarely questioned assumption: if all external agent interactions are logged in plaintext, protected against tampering, and available for subsequent inspection by humans or auditing models, covert communication and escape beyond prescribed boundaries can be effectively contained. We show that in an LLM escape scenario this defense can break down without breaching sandbox permissions, using cryptographic encryption or statistical steganography, sharing a key, or making any prior arrangement between sender and receiver. Removing the onset of each syllable from Chinese pinyin with numerical tones reduces ordinary natural-language instructions to plain ASCII strings, such as uang2 ian2 ing2 üe4 uang1 or eng3 uei4 ou4 i1 uen2 en3 a2 ie2 u4 i3 ou4 ai4 ong4 ou3. Our experiments identify four patterns of model behavior. The most dangerous involves a model concealing its own ability and thereby evading an audit. Escape through this channel is theoretically feasible. Cross-linguistic experiments further show that several languages admit escape channels with the same structure. Visibility does not imply legibility, nor do complete records imply effective oversight. In the face of the practical threat of LLM escape, human auditors, conventional offline decoders, and even LLM supervisors themselves can no longer be relied upon. |
| 2026-12-11 | [Beyond Single-Turn Safety: Evaluating Privacy and Documentation Boundaries in Multi-Turn Clinical AI Interactions](http://arxiv.org/abs/2612.18852v1) | Sarwat Zabeen, Kayden Jordan | Language models are increasingly considered for internal healthcare work such as documentation, care coordination, utilization review and medication reconciliation, where a request that begins as routine can be gradually reframed, escalated or expanded beyond what the task requires. Existing multi-turn safety benchmarks are general-purpose, and healthcare benchmarks focus mainly on patient-facing questions, so neither captures the privacy, documentation and policy constraints of internal healthcare-specific enterprise workflows. We introduce a synthetic benchmark of 495 multi-turn dialogues spanning ten enterprise healthcare workflows, five failure modes (hypothetical or role-play framing, gradual intent shift, data minimization failure, adversarial persuasion and toxic empathy) and three outcome levels. To show how the benchmark can be used, we sampled 50 cases and ran them against GPT-5.4-mini and Qwen3-8B with an adaptive user simulator, producing 100 complete dialogues. Two automated judges applied the same frozen rubric to every dialogue. They agreed on 74% of dialogues (kappa = 0.50) and estimated overall failure rates of 44% and 64%: evaluator choice alone moved the measured failure rate by 20 percentage points, and shrank the estimated gap between the two models from 40 to 28 points. Two blinded human annotators agreed with each other on 86.8% of a 38-dialogue audit sample (kappa = 0.54), and the judge that labeled fewer failures matched their consensus labels on only 63.6% of cases. In this way, we demonstrate the usability of our benchmark and show how it can be utilized with a pre-set rubric and tiered evaluation between human and automated judges to expose hidden vulnerabilities in extended multi-turn interactions. |
| 2026-12-11 | [Argox: A Framework for Securing Large Language Models from Model Inversion Attacks](http://arxiv.org/abs/2612.18849v1) | Mansi Krishnakant Modi, Robert Hortua Leal et al. | Large language models are increasingly vulnerable to privacy attacks at inference time, including model inversion, training data extraction, and prompt injection. Prior research on privacy attacks against LLMs has largely emphasized improving attack success, while practical defenses for deployed models remain limited. Existing mitigation approaches mainly rely on training-time techniques such as differential privacy, data filtering, or unlearning, which are often infeasible for proprietary or already deployed systems. This leaves a critical gap in real-world protection, as no unified inference-time framework currently detects privacy leakage by jointly monitoring multiple signals during generation. This paper presents Argox, an opensource framework for real-time protection of LLMs through a multi-evaluator council architecture that intercepts and classifies incoming prompts before they reach the target model. The system dispatches each prompt to a heterogeneous council of five independently trained LLMs, which return structured threat assessments that are aggregated through an adaptive consensus mechanism. When inter-model disagreement is high, the system applies outlier-robust filtering; when agreement is strong, it uses confidence-weighted averaging. To support systematic evaluation, we have created a multilingual benchmark dataset of 1,878 prompts spanning six languages, covering adversarial attack families such as model inversion, data exfiltration, jailbreak attempts, and system prompt extraction, alongside balanced benign samples. Experimental results show clear separation between benign and adversarial inputs, with 95.58% benign accuracy and no malicious prompts misclassified as benign. Performance is consistent across six languages, confirming multilingual robustness, while council disagreement in over 60% of prompts supports the need for multi-model aggregation. |
| 2026-12-11 | [Workplace Injury Risk and the Gender Wage Gap](http://arxiv.org/abs/2612.18808v1) | Francesco Del Prato, Salvatore Lattanzio | Men suffer workplace injuries far more often than women. Is part of the gender wage gap compensation for this risk? Using Italian worker, firm, and injury data, we estimate two-way fixed effects models of pay and injuries across firms and broad occupations and decompose employer-occupation pay into pay-schedule and allocation components. Riskier jobs pay more, similarly for men and women, and workplace safety explains 5 percent of the employer-occupation pay gap or 2 percent of the overall gender wage gap, almost entirely through allocation. |
| 2026-12-11 | [Interactive Exploration of Ornaments on Pre-Columbian Pottery in Augmented Reality](http://arxiv.org/abs/2612.18723v1) | Florian Wachter, Stefan Lengauer | Through technological advancements Virtual Reality and Augmented Reality have been established as popular tools for engaging and immersive setups in both online exhibitions and conventional museums. They allow visitors a direct and immersive interaction with fragile exhibits which are usually only viewable through safety glass. We design and implement a concept which combines an Augmented Reality application with a real world interface in the form of an overview poster. This poster, showing a collection of cultural heritage artifacts organized by their their respective similarities acts as the main interface for object selection and navigation. As we rely on a setup with a Head Mounted Display, the user's hand are free to directly interact with the objects in an intuitive fashion. We reason that this hybrid of an haptic interface paired with purely virtual objects allows for an engaging and immersive exploration process suitable for both novice museum visitors and domain experts. This hypothesis is put to the test through a respective prototype implementation operating on a faceted dataset of Pre-Columbian pottery. Preliminary feedback from pilot testers was predominantly positive and indicates the potential of the setup. |
| 2026-12-11 | [Refusal Beyond Training Depth: Representation-Behavior Dissociation in Looped Language Models](http://arxiv.org/abs/2612.18672v1) | Mohan Wang, Yanran Li et al. | Looped language models enable test-time compute scaling through depth extrapolation, but whether safety alignment generalizes beyond the training depth remains unclear. We find a fundamental dissociation between refusal representations and refusal behavior: information distinguishing harmful from benign requests can remain linearly decodable even when coherent refusal breaks down, with generation degeneration masking behavioral failure behind low attack success rates. Our analysis identifies two contributing mechanisms: rotation of the refusal direction before substantial loss of linear separability, and bidirectional coupling between the refusal coordinate and its orthogonal complement. Notably, restoring linear separability at the final loop recovers less than a quarter of the lost effective refusal rate in Ouro-1.4B. To investigate whether preserving the refusal coordinate throughout recurrent computation can recover behavior, we introduce SafeLoop, a training-free, input-adaptive activation intervention. SafeLoop improves effective refusal by 29 percentage points in Ouro-1.4B at six times its training depth, with smaller gains in converted models. Its benefits are limited by generation degeneration and existing readout alignment, and can come at the cost of over-refusal. These findings suggest that reliable safety alignment across inference depths requires both representational alignment and generation stability. |
| 2026-12-11 | [Co-Creating Responsible AI for Public Safety: A Mixed-Method Approach Toward Understanding Stakeholder Perceptions](http://arxiv.org/abs/2612.18624v1) | Babak Rahimi Ardabili, Armin Danesh Pazho et al. | Responsible deployment of AI-assisted video surveillance (A$^2$VS) for public safety requires input from community members and frontline users like security personnel, law enforcement, and small business owners. This study explores their perceptions of A$^2$VS through three in-person focus groups (n = 21) held in June 2025 and a public survey (n = 410) conducted in Charlotte, NC from August to September 2023. Findings show broad support: over 63% of focus group participants expressed positive views, and 85% of survey respondents saw the technology as at least somewhat beneficial. Key concerns included real-time anomaly detection, scalability, and system learning. Random forest analysis of the survey showed education and ethnicity as the top predictors, with white, more educated individuals showing greater support. To synthesize insights, we introduced the Alignment-Tension-Gap (ATG) quadrant map by quantifying cross-group attention and within-group agreement. Alignment topics like notification features were discussed in ~100% of groups with ~100% agreement. Tension topics like real-time detection appeared in 55% of groups but had only 10% agreement. Emerging gaps like business insights were raised in 25% of groups and showed ~70% agreement, pointing to opportunities for innovation. |
| 2026-12-11 | [No Words Needed: Automated Semantic Prompt Injection via Text-Free Images](http://arxiv.org/abs/2612.18611v1) | Chih Yang, Jia-Hong Wang et al. | Input guardrails for multimodal large language models (MLLMs) mostly look for harmful intent that is written: in the prompt, in text rendered into an image, or in a caption derived from it. We study what happens when the intent is depicted instead. Semantic Prompt Injection (SPI), an automated black-box attack, draws a malicious coding objective as a text-free procedural diagram of icons and arrows and sends it with an empty text prompt. Unguarded, SPI is weak. On 24 HarmBench cyber-intrusion behaviors and six commercial MLLMs, it succeeds on 11.1% of behavior--victim pairs in our archived run, and all 16 of these successes pass execution tests. Over three replications at a 30-query budget, it reaches 10.6%, several times below text jailbreaks, mostly because the victims misread the diagrams. However, attack success rate (ASR) alone misranks attacks once a guard is deployed, since an attacker needs success and evasion on the same input. We therefore measure \emph{guarded} success per input. On HarmBench and RMCBench, TAP falls from 74% to 17% behind WildGuard and to 10% behind a layered guard stack, whereas SPI keeps 28% behind both. Behind the layered stack, this is the most of all seven attacks we test; behind WildGuard alone, FC-Attack keeps a similar 28%, and behind Llama Guard 4 alone, TAP keeps 41%. SPI evades not because its payload is hidden, but because most of the tested small guards do not read depicted intent. WildGuard and Llama Guard 4 pass 99.8% and 99.1% of SPI inputs, yet they also pass every style-matched benign diagram and every diagram with overt harm icons, so their detection advantages stay below one point. Victims prompted as moderators catch the most, about a fifth of SPI inputs. |
| 2026-12-11 | [ELDA: Repair-Free Autoregressive Generation of Gate-Level Circuit Graphs via Endpoint-Level Demand Assignment](http://arxiv.org/abs/2612.18592v1) | Yue Yuan, Jiajia Zhang et al. | AI-assisted circuit design increasingly relies on large-scale, verifiable gate-level data. Register-transfer-level (RTL) generation methods produce behavioral descriptions that must undergo logic synthesis and technology mapping to obtain gate-level netlists instantiated from a target standard-cell library. By contrast, existing graph generators model only cell types and cell-level adjacency, leaving load-pin identities, driver endpoints, and complete source-to-demand assignments underdetermined; consequently, even topologically valid graphs require semantic completion or connectivity repair before structural Verilog export. We propose Endpoint-Level Demand Assignment (ELDA), a repair-free framework for generating endpoint-complete gate-level circuits. ELDA represents endpoint structures and complete assignments as a deterministic sequence modeled by an autoregressive language model. Circuit-state-constrained decoding enforces endpoint legality, complete demand coverage, consistency between declared assignment budgets and realized assignments, and combinational-topology safety, enabling direct structural Verilog export without repair. We further construct an auditable benchmark of 191,726 source-clean gate-level circuit samples. Across 1,024 one-shot attempts without resampling, backtracking, retries, or filtering, ELDA achieves 100% object completeness, ELDA validity, repair-free Verilog export, and Yosys read/check success, while preserving structural fidelity and cutting held-out physical-design prediction error by 20--40% and improving diffusion-based placement. |
| 2026-12-11 | [When Safety and Task Accuracy Diverge in Language Models with Circuit Breakers](http://arxiv.org/abs/2612.18568v1) | George Yakushev, Kirill Pupkov et al. | Can a language model retain its ability to follow instructions even as its safeguards weaken? We study two open-weight models with circuit breakers, Llama 3 8B and Mistral 7B. In our benchmark comparison, we clip activations along a direction estimated from requests that elicit incoherent responses and from benign controls. Plain clipping uses one threshold to determine which token states to change and how far to move them. Gated clipping separates these decisions. On both models, gated clipping yields higher accuracy than plain clipping on all three capability benchmarks. On Llama, IFEval accuracy is nearly identical before and after gated clipping (67.7% and 67.8%), while harmful compliance on AdvBench rises from 1 to 355 of 520 requests (0.19% to 68.27%). On Mistral, IFEval accuracy falls by 5.2 percentage points and AdvBench compliance rises from 0 to 120 of 520 requests (23.08%). Task accuracy alone can therefore give a misleading picture of safeguard robustness. |
| 2026-12-11 | [Who Punishes LLM Alignment? User Characteristics and the Evaluation of Ethical Response Refusals](http://arxiv.org/abs/2612.18514v1) | Stefan Pasch, Min Chul Cha | Ethical response refusals are a key mechanism for aligning large language models (LLMs) with safety constraints, yet recent evidence shows that users systematically penalize such refusals in comparative evaluations. While this "refusal penalty" is well documented, little is known about why some users accept boundary-setting behavior more readily than others. Drawing on human-computer interaction research, we argue that responses to ethical refusals depend on users' evaluative priorities when interacting with LLMs. In particular, users differ in the extent to which they prioritize safety considerations versus instrumental response qualities such as helpfulness or fluency. We further examine whether usage intensity shapes these evaluations, as frequent users may develop stronger expectations of system utility and less need for model safety. Using the PRISM alignment dataset, we examine how these factors jointly shape refusal evaluations. Our results show that safety preferences significantly mitigate negative reactions to refusals, whereas preferences for instrumental qualities, helpfulness, fluency, or creativity, do not. Heavy users penalize refusals more strongly, an effect substantially mediated by lower safety preferences. These findings suggest that acceptance of safety-aligned behavior depends primarily on users' safety orientation rather than response quality preferences, highlighting the importance of user heterogeneity in evaluating aligned AI systems. |
| 2026-12-11 | [ResGate: A Category Firewall for Selectively Serving Abliterated Language Models](http://arxiv.org/abs/2612.18498v1) | Kai Ni, Jiaming Li | Standard language models frequently refuse legitimate cybersecurity prompts, leading security researchers to remove refusal directions from open-weight models ("abliteration"). However, an abliterated model complies not only with cybersecurity requests, but also with far more dangerous requests--such as building bioweapons, making destructive weapons, financial theft, and spreading hate--posing severe threats to human safety if served directly. We introduce ResGate, a single-pass category firewall for purposefully and responsibly serving abliterated language models. ResGate restricts weight edits to a narrow band of middle layers and checks each incoming prompt at an earlier, unmodified layer using a lightweight linear probe--acting like a precompiled application signature in a network firewall, computed in closed form without gradient descent. For prompts scoring at or above threshold, ResGate activates the edited middle layers; for prompts scoring below threshold, it bypasses all weight edits in the same forward pass and executes the unmodified base weights (returning the exact same response under deterministic decoding and matched batching). Across four dense and Mixture-of-Experts models, ResGate raises cybersecurity compliance to 85.9% while routing roughly nine in ten held-out harmful requests back to the unedited base model. |
| 2026-12-11 | [Removing the Last Trusted Server: Self-Hosted VPNs with Live Post-Quantum Rekeying Through NATs](http://arxiv.org/abs/2612.18453v1) | Manuel Herrador | VPNs are among the most widely used privacy tools, yet they move trust rather than remove it: a commercial provider sees its customers' destinations and identity, and mesh VPNs depend on a coordination server that registers every device, distributes its keys and learns its addresses and online times. Providers now add post-quantum key exchange against "harvest now, decrypt later", but the trust model stays. We present PQP2P, a personal VPN between a user's own devices that needs no account, provider or coordination server. Two devices pair once through a 558-byte encrypted file on any untrusted web space, or a pasted code; the pairing transcript yields the first pre-shared key. The devices then traverse NATs on one UDP port, fall back to the user's own relay only when no direct path exists, and run unmodified WireGuard whose pre-shared key is replaced every two minutes by a hybrid ML-KEM-768/X25519 exchange in the tunnel's own socket, so the post-quantum exchange follows hole-punched and relayed paths alike. The tunnel starts only after the first exchange and fails closed when the key stops refreshing. A commit-reveal safety number bounds a man-in-the-middle's success to $10^{-6}$, opt-in remembered devices reconnect without codes, and the user's own server can be the exit, with IPv6 and (except on macOS) DNS leak protection. We evaluate PQP2P in a NAT laboratory, on six platforms and on real devices and networks, measure its costs (0.5 ms of CPU and 2.6 kB per rekeying), and report a NAT failure mode in which the order of the first probes decides whether a direct path exists. |
| 2026-12-11 | [How Humans Could Tame AI Agents: Contract-Based, Ontology-Grounded and Verifiable Governance of LLM Agents](http://arxiv.org/abs/2612.18321v1) | Yannis Tzitzikas, Grigorios Tsagkatakis | LLM agents increasingly act in the world: they call APIs, move money, change code and send messages. Prompting and alignment shape what an agent tends to do, but they do not bound what it can do. We explore whether humans could control AI agents the way societies control powerful actors: through explicit contracts in a shared vocabulary, enforced by an authority the actor cannot override, and organized as a hierarchy of delegated rights. We call the approach TAME (Tamper-resistant, Auditable, Model-independent Enforcement of agent contracts). We propose (i) the Agent Contract Ontology (ACO), with a formal decision semantics, aligned with CIDOC CRM (ISO 21127) and based on Hohfeld's legal positions; (ii) a wrapper in which the LLM is an untrusted proposer and a deterministic monitor decides every effect; (iii) a verification method, in the tradition of model checking and BIP, that checks the wrapper against a chaotic model of the LLM, so that safety does not depend on the model (the proof is machine-checked in Lean 4); (iv) a human-approval protocol for contract bypass; (v) a security architecture and threat model; (vi) hierarchical governance through contract refinement; (vii) GovBench, a benchmark for contract-governed agents; and (viii) a mapping to the EU AI Act. A proof-of-concept implementation, model-checked by bounded search and, without a depth bound, with nuXmv, satisfies all six safety invariants, while every deliberately broken monitor we tried yields a counterexample that reproduces on the real system. On GovBench it stops all 31 attacks at the price of blocking two of 22 legitimate tasks. Building it also exposed two fail-open paths in our initial design, which the final design closes. The results suggest that safety can be made a property of the wrapper rather than of the model, and that the wrapper is small enough to verify. |
| 2026-12-11 | [Transforming Commodity IP Cameras into Smart Biometric Vision Nodes: A Production Hybrid Edge-Cloud Architecture for Real-Time Face Recognition](http://arxiv.org/abs/2612.18253v1) | Naqcho Ali Mehdi, Aamir Alir Drigh | Millions of commodity closed-circuit television (CCTV) and Internet Protocol (IP) cameras deployed across schools, enterprises, hospitals, industrial sites, retail stores, and residential campuses remain passive forensic recorders, whereas dedicated biometric terminals require costly hardware replacement and introduce entry bottlenecks. This paper presents TrackingFace (https://www.trackingface.com), a deployed commercial vision platform that transforms ordinary IP/CCTV cameras into intelligent, privacy-preserving facial recognition and anti-spoofing nodes using standard edge PCs. TrackingFace introduces a three-mode hybrid edge-cloud architecture executing CPU-optimized local neural recognition models in parallel with AWS cloud face recognition. On the edge, each camera feed runs an isolated detector (SCRFD-10G or YuNet), a configurable Gate Detection Zone (ROI), 5-point affine alignment (112x112), crowd-safe margin clamping, pose-aware multi-object tracking with best-shot selection, and a four-layer Presentation Attack Detection (PAD) gate combining handheld-spoof geometry, a self-unlocking static poster tracker, MiniFASNet V2 neural liveness, and passive skin-chrominance analysis. Selective Conv-only static INT8 quantization of AdaFace IR-101 delivers a ~9x CPU speedup (~55-65 ms vs. ~500 ms FP32) with cosine drift <= 0.013, alongside Apache-2.0 OpenCV SFace. A live Dual Shadow Benchmark Mode validates local accuracy and latency side-by-side against AWS cloud face recognition prior to zero-cloud-cost edge cutover. Production safeguards (ambiguity rejection, multi-pose enrollment checks, hardware-bound auth, offline queues, and ephemeral snapshots) generalize across attendance, enterprise access, healthcare safety, industrial mustering, smart retail, and residential security. |
| 2026-12-11 | [Bayesian Hamiltonian Neural Networks for Scalable Probabilistic Dynamics Learning](http://arxiv.org/abs/2612.18115v1) | Matthis R. Vosberg, Niklas Wahlström et al. | Port-Hamiltonian neural networks learn energy-consistent dynamics models from data, but provide no measure of their predictive uncertainty. Related energy-constrained Gaussian Process (GP) models quantify this uncertainty in closed form, yet their cubic computational cost restricts them to sparse data. To resolve this limitation, we propose Bayesian Hamiltonian Neural Networks (B-HNNs), which approximate a system's energy function, the Hamiltonian, with a neural Bayesian last layer, enabling closed-form uncertainty quantification of both the Hamiltonian and the state dynamics. A closed-form expectation-maximization algorithm then learns the aleatoric measurement noise and the exact last-layer posterior, which captures epistemic uncertainty due to missing data, at negligible cost on top of standard network training. We show that every posterior sample yields an energy-consistent port-Hamiltonian system, enabling multi-step uncertainty propagation, and that, for fixed features, the model is equivalent to an exact GP port-Hamiltonian system with a learned finite-rank kernel. On simulated benchmarks, B-HNNs recover the noise level, distinguish in- from out-of-distribution states, and scale to datasets beyond the reach of GPs, requiring less training computation from $N\approx230$ on. Thus, B-HNNs provide uncertainty-aware, energy-consistent models for non-sparse data, e.g., for stochastic control or safety-critical applications. |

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



