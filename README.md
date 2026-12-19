# Awesome LLM Evaluation
## Evaluation of LLM and LLM based Systems
## Compendium of LLM Evaluation methods
---
### Introduction
The aim of this compendium is to assist academics and industry professionals in creating effective evaluation suites tailored to their specific needs. It does so by reviewing the top industry practices for assessing large language models (LLMs) and their applications. This work goes beyond merely cataloging benchmarks and evaluation studies; it encompasses a comprehensive overview of all effective and practical evaluation techniques, including those embedded within papers that primarily introduce new LLM methodologies and tasks. I plan to periodically update this survey with any noteworthy and shareable evaluation methods that I come across.
I aim to create a resource that will enable anyone with queries—whether it's about evaluating a large language model (LLM) or an LLM application for specific tasks, determining the best methods to assess LLM effectiveness, or understanding how well an LLM performs in a particular domain—to easily find all the relevant information needed for these tasks. Additionally, I want to highlight various methods for evaluating the evaluation tasks themselves, to ensure that these evaluations align effectively with business or academic objectives.

My view on LLM Evaluation: [Deck 24](LLMEvaluation.pdf), and [SF Big Analytics and AICamp 24](https://www.youtube.com/watch?v=dW89BHjLA4M) [video Analytics Vidhya](https://community.analyticsvidhya.com/c/datahour/evaluating-llms-and-llm-systems-pragmatic-approach) ([Data Phoenix Mar 5 24](https://www.youtube.com/watch?v=spgVnMgvLSw)) (by [Andrei Lopatenko](https://www.linkedin.com/in/lopatenko/))

## Adjacent compendium on [LLM, Search and Recommender engines](https://github.com/alopatenko/LLMSearchRecommender)
## [The github repository](https://github.com/alopatenko/LLMEvaluation) 


![Evals are surprisingly often all you need](greg.png)

# Table of contents
## 📚 Foundations
- [Reviews and Surveys](#reviews-and-surveys) — survey papers on LLM evaluation methods
- [Leaderboards and Arenas](#leaderboards-and-arenas) — live rankings comparing model performance
- [Evaluation Software](#evaluation-software) — tools and frameworks for running evals
- [LLM Evaluation Articles](#llm-evaluation-articles) — industry blog posts and commentary
- [Other Collections](#other-collections) — related awesome-lists and resources
- [Citation](#citation) — how to cite this compendium

## 🧭 Benchmarks & Meta-Evaluation
- [Frontier Models](#frontier-models) — benchmarks testing cutting-edge model capabilities
- [Large Benchmarks](#large-benchmarks) — big multitask suites like MMLU
- [Evaluation of Evaluation](#evaluation-of-evaluation-evaluation-theory-evaluation-methods-analysis-of-evaluation) — critiques of benchmark validity and design
- [Long Comprehensive Studies](#long-comprehensive-studies) — deep, multi-dimensional model assessments
- [HITL](#hitl-human-in-the-loop) — human reviewers auditing model outputs
- [LLM as Judge](#llm-as-judge) — using LLMs to grade responses

## 🧠 Core LLM Evaluation
- [Embeddings](#embeddings) — benchmarking text and image embedding quality
- [In Context Learning](#in-context-learning) — few-shot sentence completion tasks
- [Hallucinations](#hallucinations) — measuring factual accuracy and fabrication
- [Question Answering](#question-answering) — QA datasets across many domains
- [Multi Turn](#multi-turn) — evaluating multi-turn dialogue coherence
- [Reasoning](#reasoning) — math, logic, and inference benchmarks
- [Multi-Lingual](#multi-lingual) — evaluation across non-English languages
  - [Audio Models](#audio-models) — benchmarks for audio and speech understanding
- [Instruction Following](#instruction-following) — how well models obey constraints
- [World Models](#world-models) — video, driving, and simulation benchmarks

## ⚖️ Trust, Safety & Alignment
- [Ethical AI](#ethical-ai) — benchmarks on values and honesty
- [Biases](#biases) — detecting demographic and social bias
- [Safe AI](#safe-ai) — red-teaming, jailbreaks, and refusal behavior
- [Cybersecurity](#cybersecurity) — evaluating security risks in model outputs

## 🤖 Agentic AI
- [Agent LLM Architectures](#agent-llm-architectures) — benchmarking autonomous multi-step agent behavior
- [Agentic Systems](#agentic-systems) — evaluating real-world agent task completion
- [Evaluation Agentic Search](#evaluation-agentic-search) — grading agents that search and retrieve

## 🧬 AGI Evaluation
- [AGI Evaluation](#agi-evaluation) — testing general, human-like intelligence

## 💻 Task-Specific Capabilities
- [Code Generating LLMs](#code-generating-llms) — benchmarks for coding and software tasks
- [Analytics Agents](#analytics-agents-text-to-sql-bi-and-data-analysis) — text-to-SQL and data analysis agents
- [Summarization](#summarization) — evaluating faithfulness of generated summaries
- [LLM Quality](#llm--quality-generic-methods-overfitting-redundant-layers-etc) — analyzing overfitting and model internals
- [Inference Performance](#inference-performance) — measuring speed and hardware efficiency
- [Long Text Generation](#long-text-generation) — evaluating quality of long outputs
- [Document Understanding](#document-understanding) — parsing and reasoning over documents
- [Graph Understanding](#graph-understanding) — testing reasoning over graph-structured data
- [Reward Models](#reward-models) — benchmarking models that score responses
- [Various Unclassified Tasks](#various-unclassified-tasks) — miscellaneous specialized evaluation tasks

## 🧩 LLM Systems
- [RAG Evaluation](#rag-evaluation) — assessing retrieval-augmented generation accuracy
- [Evaluation Deep Research](#evaluation-deep-research) — grading multi-step research agent outputs
- [Evaluation Reasoning and RAG](#evaluation-reasoning-and-rag) — combined reasoning plus retrieval evaluation
- [Conversational Systems](#conversational-systems) — evaluating chatbot and dialogue quality
- [Copilots](#copilots) — assessing coding and productivity assistants
- [Search and Recommendation Engines](#search-and-recommendation-engines) — evaluating search and recommender relevance
- [Task Utility](#task-utility) — measuring real-world helpfulness of outputs

## 🏢 Verticals
- [Healthcare and Medicine](#healthcare-and-medicine) — clinical and medical QA benchmarks
- [Law](#law) — legal reasoning and document evaluation
- [Science](#science) — scientific knowledge and reasoning benchmarks
- [Financial](#financial) — evaluating financial reasoning and analysis
---
### Reviews and Surveys
- Evaluating and regulating agentic AI: A study of benchmarks, metrics, and regulation, [Information Fusion for Dec 2026](https://www.sciencedirect.com/science/article/pii/S1566253526003246)
- Benchmark Radar: A Living Database and Search Engine for AI Benchmarks and Evaluation, Sep 2026, [arxiv](https://arxiv.org/abs/2609.11115)
- LLM Agents: A Survey, Aug 2026 (see the evaluation chapter) [Preprints.org](https://www.preprints.org/manuscript/202608.0265/v1)
- The Agent Loop: A Survey of Control Strategies, Skills, and Harnesses for LLM Agents, Aug 2026 (see the evaluation chapter) [SSRN](https://ssrn.com/abstract=7186738)
- A Survey on Evaluation of LLM-based Agents, ACL 2026, July 2026 [ACL](https://aclanthology.org/2026.findings-acl.1330)
- Agentic Tool Use in Large Language Models, Apr 2026 ( see the evaluation chapter) [arxiv](https://arxiv.org/abs/2604.00835?)
- From benchmarks to deployment: a comprehensive review of agentic AI evaluation, Artificial Intelligence Review, Apr 2026, [Springer](https://link.springer.com/article/10.1007/s10462-026-11571-0?)
- General Agent Evaluation, Feb 2026, [arxiv](https://arxiv.org/abs/2602.22953)
- AI Agent Systems: Architectures, Applications, and Evaluation, Jan 2026, [arxiv](https://arxiv.org/abs/2601.01743?)
- Order in the Evaluation Court: A Critical Analysis of NLG Evaluation Trends, Jan 2026, [arxiv](https://arxiv.org/abs/2601.07648)
- Benchmark^2: Systematic Evaluation of LLM Benchmarks, Jan 2026, [arxiv](https://arxiv.org/abs/2601.03986)
- Toward an evaluation science for generative AI systems, Mar 2025, [arxiv](https://arxiv.org/abs/2503.05336)
- Benchmark Evaluations, Applications, and Challenges of Large Vision Language Models: A Survey, UMD,  Jan 2025, [arxiv](https://www.arxiv.org/abs/2501.02189)
- AI Benchmarks and Datasets for LLM Evaluation, Dec 2024, [arxiv](https://arxiv.org/abs/2412.01020), a survey of many LLM benchmarks
- LLMs-as-Judges: A Comprehensive Survey on LLM-based Evaluation Methods, Dec 2024, [arxiv](https://arxiv.org/abs/2412.05579)
- A Systematic Survey and Critical Review on Evaluating Large Language Models: Challenges, Limitations, and Recommendations, EMNLP 2024, [ACLAnthology](https://aclanthology.org/2024.emnlp-main.764/)
- A Survey on Evaluation of Multimodal Large Language Models, aug 2024, [arxiv](https://arxiv.org/abs/2408.15769)
- A Survey of Useful LLM Evaluation, Jun 2024, [arxiv](https://arxiv.org/abs/2406.00936)
- Evaluating Large Language Models: A Comprehensive Survey , Oct 2023 [arxiv:](https://arxiv.org/abs/2310.19736)
- A Survey on Evaluation of Large Language Models Jul 2023 [arxiv:](https://arxiv.org/abs/2307.03109)
- Through the Lens of Core Competency: Survey on Evaluation of Large Language Models, Aug 2023 , [arxiv:](https://arxiv.org/abs/2308.07902)
- for industry-specific surveys of evaluation methods for industries such as medical, see in respective parts of this compendium

---
### Leaderboards and Arenas
-  New Hard Leaderboard by HuggingFace [leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard) [description, blog post](https://huggingface.co/spaces/open-llm-leaderboard/blog)
-  [MathArena](https://matharena.ai/)  Evaluating LLMs on Uncontaminated Math Competitions [Evaluation code](https://github.com/eth-sri/matharena)  
- ViDoRe Benchmark V2: Raising the Bar for Visual Retrieval, The Visual Document Retrieval Benchmark,  Mar 2025, [HuggingSpace](https://huggingface.co/blog/manu/vidore-v2) See leaderboard in the document
- The FACTS Grounding Leaderboard: Benchmarking LLMs' Ability to Ground Responses to Long-Form Input, DeepMind, Jan 2025, [arxiv](https://arxiv.org/abs/2501.03200) [Leaderboard](https://www.kaggle.com/facts-leaderboard)
- [LMSys Arena]( https://chat.lmsys.org/?leaderboard) ([explanation:]( https://lmsys.org/blog/2023-05-03-arena/))
- [StudyArena](https://studyarena.com) ranks AI models for student work using votes on blind comparisons of answers to the same question, with filters for subject and education level.
- Aider Polyglot, code edit benchmark, [Aider Polyglot](https://aider.chat/docs/leaderboards/)
- Salesforce's Contextual Bench leaderboard [hugging face](https://huggingface.co/spaces/Salesforce/ContextualBench-Leaderboard)  an overview of how different LLMs perform across a variety of contextual tasks,
- [GAIA leaderboard](https://huggingface.co/spaces/gaia-benchmark/leaderboard), GAIA is a benchmark developed by Meta, HuggingFace to measure AGI Assistants, see [GAIA: a benchmark for General AI Assistants](https://arxiv.org/abs/2311.12983)
- WebQA - Multimodal and Multihop QA, by WebQA [WebQA leaderboard](https://eval.ai/web/challenges/challenge-page/1255/leaderboard/3168)
- [ArenaHard Leaderboard](https://github.com/lmarena/arena-hard-auto?tab=readme-ov-file#leaderboard) Paper: From Crowdsourced Data to High-Quality Benchmarks: Arena-Hard and BenchBuilder Pipeline, UC Berkeley, Jun 2024, [arxiv](https://arxiv.org/abs/2406.11939) [github repo](https://github.com/lmarena/arena-hard-auto)   ArenaHard benchmark
- OpenGPT-X Multi- Lingual European LLM Leaderboard, [evaluation of LLMs for many European languages - on HuggingFace](https://huggingface.co/spaces/openGPT-X/european-llm-leaderboard)
- [AllenAI's ZeroEval LeaderBoard](https://huggingface.co/spaces/allenai/ZeroEval)  benchmark: [ZeroEval from AllenAI](https://github.com/WildEval/ZeroEval)  unified framework for evaluating (large) language models on various reasoning tasks  
- [OpenLLM Leaderboard](https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard)
- [MTEB ](https://huggingface.co/spaces/mteb/leaderboard)
- [SWE Bench ](https://www.swebench.com/)
- [The Aggregate](https://theaggregate.ai/), an aggregate LLM leaderboard that fits a robust IRT model across public benchmark leaderboards, rates every model on one Elo scale with a standard error, and links each score to its source leaderboard, [methodology](https://theaggregate.ai/how-it-works)
- [Models Rank](https://modelsrank.org/en/), compiles public third-party model evaluations into one table comparing intelligence, cost and speed, with sourced per-model pages, updated weekly. Default ranking uses Artificial Analysis; Arena human-preference scores are listed separately and not merged into the composite, [source code](https://github.com/Samuel-Shek/modelsrank)
- [Benchouse](https://benchouse.ai/benchmark), independent leaderboard of analytics agent products (Snowflake Cortex, Databricks Genie, Hex, nao, Lightdash, Supersimple) answering the same 300 questions over a warehouse with withheld ground truth, scored on accuracy, completeness and restraint
- [Personal Agent Bench](https://personalagentbench.com/), independent benchmark of consumer personal AI agent products (Meta Muse, Instinct, Pine, Town and others): runtime teardowns plus a repeatable task exam, completion rates reported with 95% intervals and sample sizes, no combined score or ranking, [dataset](https://huggingface.co/datasets/personalagentbench/personal-agent-bench)
- [AlpacaEval leaderboard](https://tatsu-lab.github.io/alpaca_eval/) Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators, Apr 2024, [arxiv](https://arxiv.org/abs/2404.04475)  [code](https://github.com/tatsu-lab/alpaca_eval)
- [Open Medical LLM Leaderboard from HF](https://huggingface.co/blog/leaderboard-medicalllm) [Explanation](https://huggingface.co/blog/leaderboard-medicalllm)
- [Gorilla, Berkeley function calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) [Explanation ](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html)
- [WildBench WildBench: Benchmarking LLMs with Challenging Tasks from Real Users in the Wild ](https://huggingface.co/spaces/allenai/WildBench)
- [Enterprise Scenarios, Patronus ](https://huggingface.co/blog/leaderboard-patronus)
- [Vectara Hallucination Leaderboard ]( https://github.com/vectara/hallucination-leaderboard)
- [Ray/Anyscale's LLM Performance Leaderboard]( https://github.com/ray-project/llmperf-leaderboard) ([explanation:]( https://www.anyscale.com/blog/comparing-llm-performance-introducing-the-open-source-leaderboard-for-llm))
- Hugging Face LLM Performance [hugging face leaderboard](https://huggingface.co/spaces/ArtificialAnalysis/LLM-Performance-Leaderboard)
- [Multi-task Language Understanding on MMLU](https://paperswithcode.com/sota/multi-task-language-understanding-on-mmlu)
  
---
### Evaluation Software
- ALE Claw is the in-tree reference harness for running a general computer-use agent on Agents' Last Exam.  [ALE Claw](https://github.com/rdi-berkeley/agents-last-exam/tree/main/ale_run/agents/ale_claw)
- [EleutherAI LLM Evaluation Harness ](https://github.com/EleutherAI/lm-evaluation-harness)
- Eureka, Microsoft, A framework for standardizing evaluations of large foundation models, beyond single-score reporting and rankings. [github](https://github.com/microsoft/eureka-ml-insights) Sep 2024 [arxiv](https://arxiv.org/abs/2409.10566)
- [Rhesis](https://github.com/rhesis-ai/rhesis) Open-source testing platform & SDK for LLM and agentic applications. Define requirements in plain language, generates hundreds of test scenarios including adversarial cases, supports both single-turn and multi-turn testing. Built for cross-functional teams with UI for non-technical users and SDK/API for engineers. [website](https://www.rhesis.ai/)
- [OpenAI Evals]( https://github.com/openai/evals)
- Visualizations of embedding space, [Atlas from Apple](https://apple.github.io/embedding-atlas/)
- [github: LLM Comparator from PAIR Google](https://github.com/PAIR-code/llm-comparator), a side by side evaluation tool, [LLM Comparator: A tool for human-driven LLM evaluation](https://medium.com/people-ai-research/llm-comparator-a-tool-for-human-driven-llm-evaluation-81292c17f521)
- [OpenEvals from LangChain](https://github.com/langchain-ai/openevals) [indtroductory blog post from langchain](https://blog.langchain.dev/evaluating-llms-with-openevals/)
- YourBench: A Dynamic Benchmark Generation Framework, [github](https://github.com/huggingface/yourbench/tree/main) "YourBench is an open-source framework for generating domain-specific benchmarks in a zero-shot manner. It aims to keep your large language models on their toes—even as new data sources, domains, and knowledge demands evolve."
- [Score from Nvidia, a link to the github is inside the article, the code should be available soon](https://arxiv.org/abs/2503.00137v1)
- [AutoGenBench -- A Tool for Measuring and Evaluating AutoGen Agents from Microsoft](https://microsoft.github.io/autogen/0.2/blog/2024/01/25/AutoGenBench/) see an example how it's used in the evaluation of [Magentic-One: A Generalist Multi-Agent System for Solving Complex Tasks
](https://arxiv.org/abs/2411.04468v1)
- [coPilot Arena: github repo](https://github.com/lmarena/copilot-arena), article: Copilot Arena: A Platform for Code LLM Evaluation in the Wild, Feb 2025, [arxiv](https://arxiv.org/abs/2502.09328)
- [Phoenix Arize AI LLM observability and evaluation platform](https://github.com/Arize-ai/phoenix)
- [MTEB](https://huggingface.co/spaces/mteb/leaderboard)
- [OpenICL Framework ](https://arxiv.org/abs/2303.02913)
- [RAGAS]( https://docs.ragas.io/en/stable/)
- [Confident-AI DeepEval The LLM Evaluation Framework](https://github.com/confident-ai/deepeval) (unittest alike evaluation of LLM outputs)
- [ML Flow Evaluate ](https://mlflow.org/docs/latest/llms/llm-evaluate/index.html)
- [MosaicML Composer ](https://github.com/mosaicml/composer)
- [Microsoft Prompty](https://github.com/microsoft/prompty) 
- [NVidia Garac evaluation of LLMs vulnerabilities](https://github.com/NVIDIA/garak) Generative AI Red-teaming & Assessment Kit
- [Toolkit from Mozilla AI for LLM as judge evaluation](https://blog.mozilla.ai/local-llm-as-judge-evaluation-with-lm-buddy-prometheus-and-llamafile/) tool: [lm-buddy eval tool](https://github.com/mozilla-ai/lm-buddy?ref=blog.mozilla.ai) model: [Prometheus](https://kaistai.github.io/prometheus/)
- [ZeroEval from AllenAI](https://github.com/WildEval/ZeroEval)  unified framework for evaluating (large) language models on various reasoning tasks  [LeaderBoard](https://huggingface.co/spaces/allenai/ZeroEval)
- [TruLens ](https://github.com/truera/trulens/)
- [Promptfoo](https://www.promptfoo.dev/)
- [BigCode Evaluation Harness ](https://github.com/bigcode-project/bigcode-evaluation-harness)
- [LangFuse LLM Engineering platform with observability and evaluation tools ](https://langfuse.com/)
- [LLMeBench]( https://github.com/qcri/LLMeBench/) see [LLMeBench: A Flexible Framework for Accelerating LLMs Benchmarking](https://arxiv.org/abs/2308.04945)
- [ChainForge](https://chainforge.ai/)
- [Ironclad Rivet](https://rivet.ironcladapp.com/)
- LM-PUB-QUIZ: A Comprehensive Framework for Zero-Shot Evaluation of Relational Knowledge in Language Models, [arxiv pdf](https://arxiv.org/abs/2408.15729) [github repository](https://lm-pub-quiz.github.io/)
- [OrcaReplay](https://github.com/Continuum-AI-Corp/OrcaReplay) records the HTTP traffic between an eval harness and its model server, then serves it back, so a published eval result can be re-derived with no endpoint reachable, no key and no spend. Re-running an EvalScope eval against the recording with the model server killed reproduced every metric byte-for-byte; only latency differed. Apache-2.0.
- [YYLO Benchmark](https://github.com/yylo-dev/yylo-benchmark) Benchmark harness for coding agents: user-supplied task suites, explicit scoring protocol, transcript-verified per-attempt results. MIT.
- [EvalShift](https://github.com/evalshift/evalshift-cli) Regression testing for model changes: runs the same test cases, or agent runs recorded in production, on the current and a candidate model and reports per-case output and tool-call regressions with paired statistics. Apache-2.0.
- [ShardEval](https://github.com/aniketatgithub/shardeval) Shards your existing eval tasks into multi-turn conversations and runs FULL vs CONCAT vs SHARDED with the same scorer, reporting the accuracy drop and premature-commit rate, with a CI gate. Tool form of Laban et al., LLMs Get Lost In Multi-Turn Conversation, May 2025 [arxiv](https://arxiv.org/abs/2505.06120)
- [conformal-gate](https://github.com/aniketatgithub/conformal-gate) Emit/abstain gate for LLM answers and judge verdicts, calibrated by split conformal prediction at a chosen alpha; reports coverage and selective vs marginal error, with a distribution-shift warning. Stdlib-only Python CLI with CI exit codes. MIT.
- [noveum-trace](https://github.com/Noveum/noveum-trace) Open-source Python tracing SDK for LLM and agent apps, with adapters for LangChain, LangGraph, CrewAI, LiveKit and Pipecat. Traces become datasets that the hosted Noveum platform scores with 112 published scorers, 36 of them for voice and audio, plus voice agent test calls over phone or LiveKit ([guide to AI agent evaluation](https://noveum.ai/en/blog/ai-agent-evaluation)). SDK is Apache-2.0; the platform has a free plan.

﻿---
### LLM Evaluation articles
in tech media and blog posts and podcasts from companies
- Vals Index, 2025, [vals.ai](https://vals.ai/benchmarks/vals_index)
- Vals Finance Agent v2, 2026, [vals.ai](https://www.vals.ai/benchmarks/fabv2)
- Harvey's Legal Agent Benchmark, May 2026, [blog](https://www.harvey.ai/blog/introducing-harveys-legal-agent-benchmark)
- DeepSWE v1.1, Jun 2026, [blog](https://deepswe.datacurve.ai/blog/deepswe-v1-1)
- FrontierSWE, 2026, [blog](https://www.frontierswe.com/blog)
- Vibe Code Bench, Nov 2025, [vals.ai](https://www.vals.ai/benchmarks/vibe-code)
- Terminal-Bench 4.0, 2026, [blog](https://www.tbench.ai/news/terminal-bench-4-0)
- Terminal-Bench-Science 0.1, 2026, [blog](https://www.tbench.ai/news/tb-science-announcement)
- GraphWalks, 2025, [Hugging Face](https://huggingface.co/datasets/openai/graphwalks)
- CWE-bench v1, 2026, [blog](https://blog.collinear.ai/p/cwe-bench)
- Measuring tactical intelligence targeting and conventional weapons capabilities of AI models, Sep 2026, [Anthropic Research](https://www.anthropic.com/research/intelligence-targeting-conventional-weapons-capabilities)
- Who Grades the Graders? Rethinking Verifier Design for Computer Use Agents, Sep 2026, [arxiv](https://labs.scale.com/blog/verifier-design-for-cua)
- Piloting the world's first double-blind AI evaluations, Aug 2026, [Google DeepMind blog](https://deepmind.google/blog/piloting-the-worlds-first-double-blind-ai-evaluations/)
- Separating signal from noise in coding evaluations, Jul 2026, [openAI blog](https://openai.com/index/separating-signal-from-noise-coding-evaluations)
- Does the Harness Matter? Lessons from ALE-Claw on Agents’ Last Exam, Jun 2026, [blog](https://agents-last-exam.org/blogs/harness-matters)
- Agents’ Last Exam, Jun 2026, [blog](https://agents-last-exam.org/blogs/job-ready-agents)
- Demystifying evals for AI agents, Anthropic, Jan 2026, [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- Product Evals in Three Simple Steps, Eugene Yan, Nov 2025, [blog post](https://eugeneyan.com/writing/product-evals/)
- Measuring political bias in Claude, Nov 2025, [Anthropic](https://www.anthropic.com/news/political-even-handedness)
- Understanding the 4 Main Approaches to LLM Evaluation (From Scratch), Oct 2025, Sebastian Raschka [blog](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches)
- About Evalus by Andrew Ng , April 2025, [the batch](https://www.deeplearning.ai/the-batch/issue-297/)
-  Mastering LLM Techniques: Evaluation, by Nvidia, Jan 2025, [nvidia blog](https://developer.nvidia.com/blog/mastering-llm-techniques-evaluation/)
- AI Search Has A Citation Problem, "A study of eight AI search engines found they provided incorrect citations of news articles in 60%+ of queries; Grok 3 answered 94% of the queries incorrectly", Mar 2025, [Columbia Journalism Review](https://www.cjr.org/tow_center/we-compared-eight-ai-search-engines-theyre-all-bad-at-citing-news.php)
- On GPT-4.5 by Zvi Mowshowitz, [a good writeup about several topics including evaluation at Zvi Mowschowitz's substack](https://thezvi.substack.com/p/on-gpt-45)
- Mastering LLM Techniques: Evaluation, Jan 2025, Nvidia, [nvidia blog](https://developer.nvidia.com/blog/mastering-llm-techniques-evaluation/)
- Andrej Karpathy on evaluation [X](https://twitter.com/karpathy/status/1795873666481402010)
- Apoorva Joshi on LLM Application Evaluation and Performance Improvements, InfoQ,Frb 2005, [infoq](https://www.infoq.com/podcasts/llm-application-evaluation-performance-improvements/)
- From Meta on evaluation of Llama 3 models [github](https://github.com/meta-llama/llama3/blob/main/eval_details.md)
- A Framework for Building Micro Metrics for LLM System Evaluation, Jan 2025, [InfoQ](https://www.infoq.com/articles/micro-metrics-llm-evaluation/)
- Evaluate LLMs using Evaluation Harness and Hugging Face TGI/vLLM, Sep 2024, [blog](https://www.philschmid.de/evaluate-llms-with-lm-eval-and-tgi-vllm)
- The LLM Evaluation guidebook ⚖️ from HuggingFace, Oct 2024,  [Hugging Face Evaluation guidebook](https://github.com/huggingface/evaluation-guidebook)
- Let's talk about LLM Evaluation, HuggingFace, [article](https://huggingface.co/blog/clefourrier/llm-evaluation)
- Using LLMs for Evaluation LLM-as-a-Judge and other scalable additions to human quality ratings. Aug 2024, [Deep Learning Focus](https://cameronrwolfe.substack.com/p/llm-as-a-judge)
- Examining the robustness of LLM evaluation to the distributional assumptions of benchmarks, Microsoft, Aug 2024, [ACL 2024](https://aclanthology.org/2024.acl-long.560.pdf)
- Introducing SimpleQA, OpenAI, Oct 2024 [OpenAI](https://openai.com/index/introducing-simpleqa/)
- Catch me if you can! How to beat GPT-4 with a 13B model, [LM sys org](https://lmsys.org/blog/2023-11-14-llm-decontaminator/)
-  [Why it’s impossible to review AIs, and why TechCrunch is doing it anyway Techcrun mat 2024](https://techcrunch-com.cdn.ampproject.org/c/s/techcrunch.com/2024/03/23/why-its-impossible-to-review-ais-and-why-techcrunch-is-doing-it-anyway/amp/)
- [A.I. has a measurement problem, NY Times, Apr 2024](https://www.nytimes.com/2024/04/15/technology/ai-models-measurement.html)
- [Beyond Accuracy: The Changing Landscape Of AI Evaluation, Forbes, Mar 2024](https://www.forbes.com/sites/sylvainduranton/2024/03/14/beyond-accuracy-the-changing-landscape-of-ai-evaluation/?sh=34576ff61e3d)
- [Mozilla AI Exploring LLM Evaluation at scale](https://blog.mozilla.ai/exploring-llm-evaluation-at-scale-with-the-neurips-large-language-model-efficiency-challenge/)
- Evaluation part of [How to Maximize LLM Performance](https://humanloop.com/blog/optimizing-llms)
- Mozilla AI blog published multiple good articles in [Mozilla AI blog](https://blog.mozilla.ai/)
- DeepMind AI Safety evaluation June 24 [deepmind blog, Introducing Frontier Safety Framework](https://deepmind.google/discover/blog/introducing-the-frontier-safety-framework/)
- AI Snake Oil, June 2024, [AI leaderboards are no longer useful. It's time to switch to Pareto curves.](https://www.aisnakeoil.com/p/ai-leaderboards-are-no-longer-useful)
- Hamel Dev March 2024, [Your AI Product Needs Eval. How to construct domain-specific LLM evaluation systems](https://hamel.dev/blog/posts/evals/)
---
### Frontier models
- SMB Bench: Measuring AI's ability to learn from delayed consequences, Nov 2026, [report and leaderboard](https://oroagents.com/benchmarks/smb-bench) [dataset](https://huggingface.co/datasets/oro-agents/smb-bench)
- Chartography: A Benchmark for Professional Chart Understanding, Aug 2026, [arxiv](https://arxiv.org/abs/2608.10677)
- OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks, Jun 2026, [arxiv](https://arxiv.org/abs/2606.29537)
- Agents' Last Exam, Jun 2026, [arxiv](https://arxiv.org/abs/2606.05405)
- FrontierOR: Benchmarking LLMs' Capacity for Efficient Algorithm Design in Large-Scale Optimization, May 2026, [arxiv](https://arxiv.org/abs/2604.12290)
- AutomationBench, Apr 2026, [arxiv](https://arxiv.org/abs/2604.18934)
- LABBench2: An Improved Benchmark for AI Systems Performing Biology Research, Apr 2026, [arxiv](https://arxiv.org/abs/2604.09554)
- Riemann-Bench: A Benchmark for Moonshot Mathematics, Apr 2026, [arxiv](https://arxiv.org/abs/2604.06802)
- Frontier-Eng: Benchmarking Self-Evolving Agents on Real-World Engineering Tasks with Generative Optimization, Apr 2026, [arxiv](https://arxiv.org/abs/2604.12290)
- PostTrainBench: Can LLM Agents Automate LLM Post-Training?, Mar 2026, [arxiv](https://arxiv.org/abs/2603.08640)
- FrontierMath: A Benchmark for Evaluating Advanced Mathematical Reasoning in AI, Nov 2025, [arxiv](https://arxiv.org/abs/2604.12290)
- AA-Omniscience: Evaluating Cross-Domain Knowledge Reliability in Large Language Models, Nov 2025, [arxiv](https://arxiv.org/abs/2511.13029)
- Global PIQA: Evaluating Physical Commonsense Reasoning Across 100+ Languages and Cultures, Oct 2025, [arxiv](https://arxiv.org/abs/2510.24081)
- SimpleQA Verified: A Reliable Factuality Benchmark to Measure Parametric Knowledge, Sep 2025, [arxiv](https://arxiv.org/abs/2509.07968)
- MCP Atlas Sep 2025 [Leaderboard](https://scale.com/leaderboard/mcp_atlas) [blog post](https://scale.com/blog/mcp-atlas)
- MathArena Apex, Aug 2025 [blogpost](https://matharena.ai/apex/#)
- AIME 2025 Benchmark Leaderboard, [leaderboard](https://artificialanalysis.ai/evaluations/aime-2025) AIME 2025 dataset [huggingface](https://huggingface.co/datasets/MathArena/aime_2025)
- LiveCodeBench Pro: How Do Olympiad Medalists Judge LLMs in Competitive Programming?, Jun 2025, [arxiv](https://arxiv.org/abs/2506.11928)
- τ2-Bench: Evaluating Conversational Agents in a Dual-Control Environment, Jun 2025, p[arxiv](https://arxiv.org/abs/2506.07982)
- ARC-AGI-2: A New Challenge for Frontier AI Reasoning Systems, May 2025, [arxiv](https://arxiv.org/abs/2505.11831)
- Terminal Bench 2.0 [Leaderboard and data](https://www.tbench.ai/leaderboard/terminal-bench/2.0)
- Vending-Bench: A Benchmark for Long-Term Coherence of Autonomous Agents, Feb 2025, [arxiv](https://arxiv.org/abs/2502.15840)
- Humanity's Last Exam, Jan 2025, [arxiv](https://arxiv.org/abs/2501.14249)
- Video-MMMU: Evaluating Knowledge Acquisition from Multi-Discipline Professional Videos, Jan 2025, [arxiv](https://arxiv.org/abs/2501.13826)
- OmniDocBench: Benchmarking Diverse PDF Document Parsing with Comprehensive Annotations, Dec 2024, [arxiv](https://arxiv.org/abs/2412.07626v1)
- FACTS Grounding: A new benchmark for evaluating the factuality of large language models, Dec 2024, [Google Blog](https://deepmind.google/blog/facts-grounding-a-new-benchmark-for-evaluating-the-factuality-of-large-language-models/)
- MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark, Sep 2024, [arxiv](https://arxiv.org/abs/2409.02813)
- MRCR v2 (Multi-Round Coreference Resolution version 2), [leaderboard](https://llm-stats.com/benchmarks/mrcr-v2) Michelangelo: Long Context Evaluations Beyond Haystacks via Latent Structure Queries, [DeepMind](https://arxiv.org/abs/2409.12640v2)
- CharXiv: Charting Gaps in Realistic Chart Understanding in Multimodal LLMs, Jun 2024, [arxiv](https://arxiv.org/abs/2406.18521)
- LVBench: An Extreme Long Video Understanding Benchmark, Jun 2024, [arxiv](https://arxiv.org/abs/2406.08035)
- SWE Bench Verified [blog and data at openai](https://openai.com/index/introducing-swe-bench-verified/)
- ScreenSpot-Pro: GUI Grounding for Professional High-Resolution Computer Use, Apr 2024, [arxiv](https://arxiv.org/abs/2504.07981)
- GPQA Diamond, [dataset](https://github.com/idavidrein/gpqa?tab=readme-ov-file) , original paper GPQA: A Graduate-Level Google-Proof Q&A Benchmark, Nov 2023, [arxiv](https://arxiv.org/abs/2311.12022)
- GPQA diamond Leaderboard [leaderboard at epoch](https://epoch.ai/benchmarks/gpqa-diamond)
- Measuring Massive Multitask Language Understanding, May 2020, [arxiv](https://arxiv.org/abs/2009.03300)
---
### Large benchmarks
- BabelArena: A Large-Scale Multilingual Benchmark for LLM Agents, Sep 2026, org not confirmed, [arxiv](https://arxiv.org/abs/2609.23490) — 16,146 instances, 23 languages, 13 domains
- MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers, Feb 2026, Scale AI, [arxiv](https://arxiv.org/abs/2602.00933) — 1,000 tasks, 36 real MCP servers
- MMLU-Pro+: Evaluating Higher-Order Reasoning and Shortcut Learning in LLMs, Sep 2024, Audesk AI, [arxiv](https://arxiv.org/abs/2409.02257)
- MMLU Pro Massive Multitask Language Understanding - Pro version, Jun 2024, [arxiv](https://arxiv.org/abs/2406.01574)
- Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks EMNLP 2022, [pdf](https://aclanthology.org/2022.emnlp-main.340.pdf)
- Measuring Massive Multitask Language Understanding,  MMLU, ICLR, 2021, [arxiv](https://arxiv.org/pdf/2009.03300.pdf) [MMLU dataset](https://github.com/hendrycks/test)
- BigBench: Beyond the Imitation Game: Quantifying and extrapolating the capabilities of language models, 2022, [arxiv](https://arxiv.org/abs/2206.04615),  [datasets](https://github.com/google/BIG-bench)
- Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them, Oct 2022, [arxiv](https://arxiv.org/abs/2210.09261)
---
### Evaluation of evaluation, Evaluation theory, evaluation methods, analysis of evaluation
- What AI Benchmarks Actually Measure: Adapting Convergent and Discriminant Validity to Interrogate Fifty-Six AI Benchmarks, Sep 2026, [arxiv](https://arxiv.org/abs/2609.08812)
- How Inference Compute Shapes Frontier LLM Evaluation, Jul 2026, [arxiv](https://arxiv.org/abs/2606.17930v1)
- The Capability Frontier: Benchmarks Miss 82% of Model Performance, jun 2026, [arxiv](https://arxiv.org/abs/2606.26836)
- Human-AI productivity claims should be reported as time-to-acceptance under explicit acceptance tests, Feb 2026, Position paper, [TechRxiv](https://doi.org/10.36227/techrxiv.177040595.50580086/v1)
- LiveTradeBench: Seeking Real-World Alpha with Large Language Models, Nov 2025, Evaluation on Live data, [arxiv](https://arxiv.org/abs/2511.03628)
- Don't Pass@k: A Bayesian Framework for Large Language Model Evaluation, Oct 2025, ICLR 2026, [arxiv](https://arxiv.org/abs/2510.04265) [video](https://mohsenhariri.github.io/assets/videos/bayes-at-n/bayes-at-n.mp4) [code](https://github.com/mohsenhariri/scorio). Bayes@N estimates model performance and uncertainty from repeated samples with binary or graded outcomes.
- Measuring what Matters: Construct Validity in Large Language Model Benchmarks, [NeuriIPS 2025](https://oxrml.com/measuring-what-matters/)
- The Leaderboard Illusion, Apr 2025, [arxiv](https://arxiv.org/abs/2504.13128)
- Rankers, Judges, and Assistants: Towards Understanding the Interplay of LLMs in Information Retrieval Evaluation, DeepMind, Mar 2025, [arxiv](https://arxiv.org/abs/2503.19092v1)
- Toward an evaluation science for generative AI systems, Mar 2025, [arxiv](https://arxiv.org/abs/2503.05336)
- The LLM Evaluation guidebook ⚖️ from HuggingFace, Oct 2024,  [Hugging Face Evaluation guidebook](https://github.com/huggingface/evaluation-guidebook)
- MixEval: Deriving Wisdom of the Crowd from LLM Benchmark Mixtures, [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b1f34d7b4a03a3d80be8e72eb430dd81-Abstract-Conference.html)
- SCORE: Systematic COnsistency and Robustness Evaluation for Large Language Models, Feb 2025, Nvidia, [arxiv](https://arxiv.org/abs/2503.00137v1)
- Evaluating the Evaluations: A Perspective on Benchmarks, Opinion paper, Amazon, Jan 2025, [SIGIR](https://www.sigir.org/wp-content/uploads/2025/01/p18.pdf)
- Inherent Trade-Offs between Diversity and Stability in Multi-Task Benchmarks, Max Planck Institute for Intelligent Systems, Tübingen, May 2024, ICML 2024, [arxiv](https://arxiv.org/abs/2405.01719)
- A Systematic Survey and Critical Review on Evaluating Large Language Models: Challenges, Limitations, and Recommendations, EMNLP 2024, [ACLAnthology](https://aclanthology.org/2024.emnlp-main.764/)
- Re-evaluating Automatic LLM System Ranking for Alignment with Human Preference, Dec 2024, [arxiv](https://arxiv.org/abs/2501.00560)
- Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations, Nov 2024, Anthropic, [arxiv](https://arxiv.org/abs/2411.00640)
- Lessons from the Trenches on Reproducible Evaluation of Language Models, May 2024, [arxiv](https://arxiv.org/abs/2405.14782)
- Ranking Unraveled: Recipes for LLM Rankings in Head-to-Head AI Combat, Nov 2024, [arxiv](https://arxiv.org/abs/2411.14483)
- Towards Evaluation Guidelines for Empirical Studies involving LLMs, Nov 2024, [arxiv](https://arxiv.org/abs/2411.07668)
- Sabotage Evaluations for Frontier Models, Anthropic, Nov 2024, [paper](https://assets.anthropic.com/m/377027d5b36ac1eb/original/Sabotage-Evaluations-for-Frontier-Models.pdf)  [blog post](https://www.anthropic.com/research/sabotage-evaluations)
- AI Benchmarks and Datasets for LLM Evaluation, Dec 2024, [arxiv](https://arxiv.org/abs/2412.01020), a survey of many LLM benchmarks
- Lessons from the Trenches on Reproducible Evaluation of Language Models, May 2024, [arxiv](https://arxiv.org/abs/2405.14782)
- Examining the robustness of LLM evaluation to the distributional assumptions of benchmarks, Aug 2024, [ACL 2024](https://aclanthology.org/2024.acl-long.560/)
- Synthetic data in evaluation*, see Chapter 3 in Best Practices and Lessons Learned on Synthetic Data for Language Models, Apr 2024, [arxiv](https://arxiv.org/abs/2404.07503)
- From Crowdsourced Data to High-Quality Benchmarks: Arena-Hard and BenchBuilder Pipeline, UC Berkeley, Jun 2024, [arxiv](https://arxiv.org/abs/2406.11939) [github repo](https://github.com/lmarena/arena-hard-auto)
- When Benchmarks are Targets: Revealing the Sensitivity of Large Language Model Leaderboards, National Center for AI (NCAI), Feb 2024, [arxiv](https://arxiv.org/abs/2402.01781)
- Lifelong Benchmarks: Efficient Model Evaluation in an Era of Rapid Progress, Feb 2024, [arxiv](https://arxiv.org/abs/2402.19472)
- Are We on the Right Way for Evaluating Large Vision-Language Models?, Apr 2024, [arxiv](https://arxiv.org/pdf/2403.20330.pdf)
- What Are We Measuring When We Evaluate Large Vision-Language Models? An Analysis of Latent Factors and Biases, Apr 2024, [arxiv](https://arxiv.org/abs/2404.02415)
- Detecting Pretraining Data from Large Language Models, Oct 2023, [arxiv](https://arxiv.org/abs/2310.16789)
- Revisiting Text-to-Image Evaluation with Gecko: On Metrics, Prompts, and Human Ratings, Apr 2024, [arxiv](https://arxiv.org/abs/2404.16820)
- Faithful model evaluation for model-based metrics, EMNLP 2023, [amazon science](https://www.amazon.science/publications/faithful-model-evaluation-for-model-based-metrics)
- AI Snake Oil, June 2024, [AI leaderboards are no longer useful. It's time to switch to Pareto curves.](https://www.aisnakeoil.com/p/ai-leaderboards-are-no-longer-useful)
- State of What Art? A Call for Multi-Prompt LLM Evaluation , Aug 2024, [Transactions of the Association for Computational Linguistics (2024) 12](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00681/123885)
- Data Contamination Through the Lens of Time, Abacus AI etc, Oct 2023, [arxiv](https://arxiv.org/abs/2310.10628)
- Same Pre-training Loss, Better Downstream: Implicit Bias Matters for Language Models, ICML 2023, [mlr press](https://proceedings.mlr.press/v202/liu23ao.html)
- Are Emergent Abilities of Large Language Models a Mirage? Apr 23 [arxiv](https://arxiv.org/abs/2304.15004)
- Don't Make Your LLM an Evaluation Benchmark Cheater nov 2023 [arxiv](https://arxiv.org/abs/2311.01964)
- Holistic Evaluation of Text-to-Image Models, Stanford etc NeurIPS 2023, [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/file/dd83eada2c3c74db3c7fe1c087513756-Paper-Datasets_and_Benchmarks.pdf)
- Model Spider: Learning to Rank Pre-Trained Models Efficiently, Nanjing University etc [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/2c71b14637802ed08eaa3cf50342b2b9-Abstract-Conference.html)
- Evaluating Open-QA Evaluation, 2023, [arxiv](https://arxiv.org/abs/2305.12421)
- (RE: stat methods ) Prediction-Powered Inference Jan 23 [arxiv](https://arxiv.org/abs/2301.09633)  PPI++: Efficient Prediction-Powered Inference nov 23, [arxiv](https://arxiv.org/abs/2311.01453)
- Elo Uncovered: Robustness and Best Practices in Language Model Evaluation, Nov 2023 [arxiv](https://arxiv.org/abs/2311.17295)
- A Theory of Dynamic Benchmarks, ICLR 2023, University of California, Berkeley, [arxiv](https://arxiv.org/abs/2210.03165)
- Holistic Evaluation of Language Models, Center for Research on Foundation Models (CRFM), Stanford, Oct 2022, [arxiv](https://arxiv.org/abs/2211.09110)
- What Will it Take to Fix Benchmarking in Natural Language Understanding?, NY University , Google Brain, Oct 2022, [arxiv](https://arxiv.org/abs/2104.02145)
- Beyond the Imitation Game: Quantifying and extrapolating the capabilities of language models, Jun 2022, [arxiv](https://arxiv.org/abs/2206.04615)
- Evaluating Question Answering Evaluation, 2019, [ACL](https://aclanthology.org/D19-5817/)

---
### Long Comprehensive Studies
- Evaluation of OpenAI o1: Opportunities and Challenges of AGI, University of Alberta etc, Sep 2024, [arxiv](https://arxiv.org/abs/2409.18486)
- TrustLLM: Trustworthiness in Large Language Models, Jan 2024, [arxiv](https://arxiv.org/abs/2401.05561)
- Evaluating AI systems under uncertain ground truth: a case study in dermatology, Jul 2023, Google DeepMind etc, [arxiv](https://arxiv.org/abs/2307.02191)
  
---
### HITL (Human in the Loop)
- Developing a Framework for Auditing Large Language Models Using Human-in-the-Loop, Univ of Washington, Stanford, Amazon AI etc, Feb 2024, [arxiv](https://arxiv.org/abs/2402.09346)
- Which Prompts Make The Difference? Data Prioritization For Efficient Human LLM Evaluation, Cohere, Nov 2023, [arxiv](https://arxiv.org/abs/2310.14424)
- Evaluating Question Answering Evaluation, 2019, [ACL](https://aclanthology.org/D19-5817/)

---
### LLM as Judge
- GAUGE: When Not to Trust LLM-as-a-Judge in User-Simulated Evaluation of Task-Oriented Agents, Sep 2026, Amazon, [arxiv](https://arxiv.org/abs/2609.12191v1)
- The Lifecycle of LLM-as-a-Judge for Large-Scale Recommendation Explanations, Aug 2026, [arxiv](https://arxiv.org/abs/2608.18300)
- Ask, Don't Judge: Binary Questions for Interpretable LLM Evaluation and Self-Improvement, Jun 2026 [arxiv](https://arxiv.org/abs/2606.27226)
- Beyond LLM-as-a-Judge: Deterministic Metrics for Multilingual Generative Text Evaluation, Apr 2026, [arxiv](https://arxiv.org/abs/2604.05083)
- Toward Robust LLM-Based Judges: Taxonomic Bias Evaluation and Debiasing Optimization, Mar 2026, [arxiv](https://arxiv.org/abs/2603.08091)
- Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks, Feb 2026, [arxiv](https://arxiv.org/abs/2602.05125)
- Efficient Inference for Noisy LLM-as-a-Judge Evaluation, Jan 2026, [arxiv](https://arxiv.org/abs/2601.05420)
- MemAlign: Building Better LLM Judges From Human Feedback With Scalable Memory, Feb 2026, [Databricks](https://www.databricks.com/blog/memalign-building-better-llm-judges-human-feedback-scalable-memory)
- How to Correctly Report LLM-as-a-Judge Evaluations, nov 2025, [arxiv](https://arxiv.org/abs/2511.21140)
- CLUE: Using Large Language Models for Judging Document Usefulness in Web Search Evaluation, Oct 2025, [CIKM 2025](https://dl.acm.org/doi/abs/10.1145/3746252.3761158)
- Incentivizing Agentic Reasoning in LLM Judges via Tool-Integrated Reinforcement Learning, Google, Oct 2025, [arxiv](https://arxiv.org/abs/2510.23038)
- Analyzing Uncertainty of LLM-as-a-Judge: Interval Evaluations with Conformal Prediction, Sep 2025, [arxiv](https://arxiv.org/abs/2509.18658)
- An Empirical Study of LLM-as-a-Judge for LLM Evaluation: Fine-tuned Judge Model is not a General Substitute for GPT-4, Jul 2025, [ACL 2025](https://aclanthology.org/2025.findings-acl.306/)
- Can We Trust the Judges? Validation of Factuality Evaluation Methods via Answer Perturbation, [arXiv](https://arxiv.org/abs/2609.15561), [TruthBench](https://github.com/GiovanniGatti/truthbench)
- Rankers, Judges, and Assistants: Towards Understanding the Interplay of LLMs in Information Retrieval Evaluation, DeepMind, Mar 2025, [arxiv](https://arxiv.org/abs/2503.19092v1)
- Judge Anything: MLLM as a Judge Across Any Modality, Mar 2025, [arxiv](https://arxiv.org/abs/2503.17489)
- No Free Labels: Limitations of LLM-as-a-Judge Without Human Grounding, Mar 2025, [arxiv](No Free Labels: Limitations of LLM-as-a-Judge Without Human Grounding
)
- Can LLMs Replace Human Evaluators? An Empirical Study of LLM-as-a-Judge in Software Engineering, Feb 2025, [arxiv](https://arxiv.org/abs/2502.06193)
- Learning to Plan & Reason for Evaluation with Thinking-LLM-as-a-Judge, Jan 2025, [arxiv](https://arxiv.org/abs/2501.18099)
- LLMs-as-Judges: A Comprehensive Survey on LLM-based Evaluation Methods, Tsinghua University, Dec 2024, [arxiv](https://arxiv.org/abs/2412.05579)
- Are LLM-Judges Robust to Expressions of Uncertainty? Investigating the effect of Epistemic Markers on LLM-based Evaluation, Seoul National University , Naver etc Oct 2024, [arxiv](https://www.arxiv.org/pdf/2410.20774)
- JudgeBench: A Benchmark for Evaluating LLM-based Judges, UC Berkeley, Oct 2024, [arxiv](https://arxiv.org/abs/2410.12784)
- From Crowdsourced Data to High-Quality Benchmarks: Arena-Hard and BenchBuilder Pipeline, Oct 2024, UC Berkeley, [arxiv](https://arxiv.org/abs/2406.11939)
- Using LLMs for Evaluation LLM-as-a-Judge and other scalable additions to human quality ratings. Aug 2024, [Deep Learning Focus](https://cameronrwolfe.substack.com/p/llm-as-a-judge)
- Systematic Evaluation of LLM-as-a-Judge in LLM Alignment Tasks: Explainable Metrics and Diverse Prompt Templates, Aug 2024, [arxiv](https://arxiv.org/abs/2408.13006)
- Language Model Council: Democratically Benchmarking Foundation Models on Highly Subjective Tasks, Jun 2024, [arxiv](https://arxiv.org/abs/2406.08598)
- Judging the Judges: Evaluating Alignment and Vulnerabilities in LLMs-as-Judges, University of Massachusetts Amherst, Meta, Jun 2024, [arxiv](https://arxiv.org/abs/2406.12624)
- Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators, Stanford University, Apr 2024, [arxiv](https://arxiv.org/abs/2404.04475) [leaderboard](https://tatsu-lab.github.io/alpaca_eval/) [code](https://github.com/tatsu-lab/alpaca_eval)
- Large Language Models are Inconsistent and Biased Evaluators, Grammarly Duke Nvidia, May 2024, [arxiv](https://arxiv.org/abs/2405.01724)
- Report Cards: Qualitative Evaluation of Language Models Using Natural Language Summaries, University of Toronto and Vector Institute, Sep 2024, [arxiv](https://arxiv.org/abs/2409.00844)
- Evaluating LLMs at Detecting Errors in LLM Responses, Penn State University, Allen AI etc, Apr 2024, [arxiv](https://arxiv.org/abs/2404.03602)
- Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models, Cohere, Apr 2024, [arxiv](https://arxiv.org/abs/2404.18796)
- Aligning with Human Judgement: The Role of Pairwise Preference in Large Language Model Evaluators, Mar 2024, [arxiv](https://arxiv.org/abs/2403.16950)
- LLM Evaluators Recognize and Favor Their Own Generations, Apr 2024, [pdf](https://drive.google.com/file/d/19H7-BNqccOw_IN3h-0WEz_zzc5ak3nyW/view)
- Who Validates the Validators? Aligning LLM-Assisted Evaluation of LLM Outputs with Human Preferences, Apr 2024, [arxiv](https://arxiv.org/abs/2404.12272)
- The Generative AI Paradox on Evaluation: What It Can Solve, It May Not Evaluate, Feb 2024, [arxiv](https://arxiv.org/abs/2402.06204)
- Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena Jun 2023, [arxiv](https://arxiv.org/abs/2306.05685)
- Discovering Language Model Behaviors with Model-Written Evaluations, Dec 2022, [arxiv](https://arxiv.org/abs/2212.09251)
- Benchmarking Foundation Models with Language-Model-as-an-Examiner, 2022, [NEURIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f64e55d03e2fe61aa4114e49cb654acb-Abstract-Datasets_and_Benchmarks.html)
- Red Teaming Language Models with Language Models, Feb 2022, [arxiv](https://arxiv.org/abs/2202.03286)
- ChatEval: Towards Better LLM-based Evaluators through Multi-Agent Debate, Aug 2023, [arxiv](https://arxiv.org/abs/2308.07201)
- ALLURE: Auditing and Improving LLM-based Evaluation of Text using Iterative In-Context-Learning, Sep 2023, [arxiv](https://arxiv.org/abs/2309.13701)
- Style Over Substance: Evaluation Biases for Large Language Models, Jul 2023, [arxiv](https://arxiv.org/abs/2307.03025)
- Large Language Models Are State-of-the-Art Evaluators of Translation Quality, Feb 2023, [arxiv](https://arxiv.org/abs/2302.14520)
- Large Language Models Are State-of-the-Art Evaluators of Code Generation, Apr 2023, [researchgate](https://www.researchgate.net/publication/370338371_Large_Language_Models_Are_State-of-the-Art_Evaluators_of_Code_Generation)
  
---
## LLM Evaluation
### Embeddings
- Correcting Mean Bias in Text Embeddings: A Refined Renormalization with Training-Free Improvements on MMTEB, Nov 2025, [arxiv](https://arxiv.org/abs/2511.11041)
- MIEB: Massive Image Embedding Benchmark, apr 2025, [arxiv](https://arxiv.org/abs/2504.10471)
- MMTEB: Massive Multilingual Text Embedding Benchmark, Feb 2025, [hugging face](https://huggingface.co/papers/2502.13595), [leaderboard](https://huggingface.co/spaces/mteb/leaderboard) Brief:  1043 languages in total, primarily in Bitext mining (text pairing), but also 255 in classification, 209 in clustering, and 142 in Retrieval., 550 tasks, anything from sentiment analysis, question-answering reranking, to long-document retrieval. 17 domains, like legal, religious, programming, web, social, medical, blog, academic, etc. Across this collection of tasks, we subdivide into a lot of separate benchmarks, like MTEB(eng, v2), MTEB(Multilingual, v1), MTEB(Law, v1). Our new MTEB(eng, v2) is much smaller and faster than the original English MTEB, making submissions much cheaper and simpler. [from Tom Aarsen's linkedin](https://www.linkedin.com/feed/update/urn:li:activity:7298723379514155008/)
- ChemTEB: Chemical Text Embedding Benchmark, an Overview of Embedding Models Performance & Efficiency on a Specific Domain, Nov 2024, [arxiv](https://arxiv.org/abs/2412.00532)
- MTEB: Massive Text Embedding Benchmark Oct 2022 [arxiv](https://arxiv.org/abs/2210.07316 Leaderboard) [Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
- Marqo embedding benchmark for eCommerce [at Huggingface](https://huggingface.co/spaces/Marqo/Ecommerce-Embedding-Benchmarks), text to image and category to image tasks
- LongEmbed: Extending Embedding Models for Long Context Retrieval, Apr 2024, [arxiv](https://arxiv.org/abs/2404.12096)
- The Scandinavian Embedding Benchmarks: Comprehensive Assessment of Multilingual and Monolingual Text Embedding, [openreview pdf](https://openreview.net/pdf/f5f1953a9c798ec61bb050e62bc7a94037fd4fab.pdf)
- MMTEB: Community driven extension to MTEB [repository](https://github.com/embeddings-benchmark/mteb/blob/main/docs/mmteb/readme.md)
- Chinese MTEB C-MTEB [repository](https://github.com/FlagOpen/FlagEmbedding/tree/master/C_MTEB)
- French MTEB [repository](https://github.com/Lyon-NLP/mteb-french)
  
---
### In Context Learning
- HellaSwag,  HellaSwag: Can a Machine Really Finish Your Sentence? 2019, [arxiv](https://arxiv.org/abs/1905.07830) Paper + code + dataset https://rowanzellers.com/hellaswag/ 
- The LAMBADA dataset: Word prediction requiring a broad discourse context 2016, [arxiv](https://arxiv.org/abs/1606.06031)
   
---
### Hallucinations
- DRIFT: Detecting Representational Inconsistencies for Factual Truthfulness, Jan 2026, [arxiv](https://arxiv.org/abs/2601.14210)
- MIRAGE-Bench: LLM Agent is Hallucinating and Where to Find Them, Jul 2025, [arxiv](https://arxiv.org/abs/2507.21017)
- The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems, The Center for Safe AI, Scale AI, [arxiv](https://arxiv.org/abs/2503.03750)  [MASK Benchmark](https://www.mask-benchmark.ai/)
- The FACTS Grounding Leaderboard: Benchmarking LLMs' Ability to Ground Responses to Long-Form Input, DeepMind, Jan 2025, [arxiv](https://arxiv.org/abs/2501.03200) [Leaderboard](https://www.kaggle.com/facts-leaderboard)
- Introducing SimpleQA, OpenAI, Oct 2024 [OpenAI](https://openai.com/index/introducing-simpleqa/)
- A Survey of Hallucination in Large Visual Language Models, Oct 2024, See Chapter IV, Evaluation of Hallucinations [arxiv](https://arxiv.org/pdf/2410.15359#page=9.46)
- Long-form factuality in large language models, Google DeepMind etc, Mar 2024, [arxiv](https://arxiv.org/abs/2403.18802)
- TRUSTLLM: TRUSTWORTHINESS IN LARGE LANGUAGE MODELS: A PRINCIPLE AND BENCHMARK, Lehigh University, University of Notre Dame, MS Research,  etc,  Jan 2024, [arxiv](https://arxiv.org/abs/2401.05561), 
- INVITE: A testbed of automatically generated invalid questions to evaluate large language models for hallucinations, Amazon Science, EMNLP 2023, [amazon science](https://www.amazon.science/publications/invite-a-testbed-of-automatically-generated-invalid-questions-to-evaluate-large-language-models-for-hallucinations)
- Generating Benchmarks for Factuality Evaluation of Language Models, Jul 2023, [arxiv](https://arxiv.org/abs/2307.06908)
- AlignScore: Evaluating Factual Consistency with a Unified Alignment Function, May 2023, [arxiv](https://arxiv.org/abs/2305.16739)
- ChatGPT as a Factual Inconsistency Evaluator for Text Summarization, Mar 2023, [arxiv](https://arxiv.org/abs/2303.15621)
- HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models, Dec 2023,  [ACL](https://aclanthology.org/2023.emnlp-main.397.pdf) 
- Siren's Song in the AI Ocean: A Survey on Hallucination in Large Language Models, Tencent AI lab etc, Sep 2023, [arxiv](https://arxiv.org/abs/2309.01219)
- Measuring Faithfulness in Chain-of-Thought Reasoning,  Anthropic etc,  Jul 2023, [[arxiv](https://arxiv.org/abs/2307.13702)
- FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation, University of Washington etc,  May 2023, [arxiv](https://arxiv.org/abs/2305.14251) [repository](https://github.com/shmsw25/FActScore)
- TRUE: Re-evaluating Factual Consistency Evaluation, Apt 2022, [arxiv](https://arxiv.org/abs/2204.04991)
  
---
### Question answering
QA is used in many vertical domains, see Vertical section below
- NLP-QA: A Large-scale Benchmark for Informative Question Answering over Natural Language Processing Documents, Nov 2025 , [short paper CIKM 2025](https://dl.acm.org/doi/abs/10.1145/3746252.3761625)
- SuperGPQA: Scaling LLM Evaluation across 285 Graduate Disciplines, Mar 2025, [arxiv](https://arxiv.org/abs/2502.14739)
- CoReQA: Uncovering Potentials of Language Models in Code Repository Question Answering, Jan 2025, [arxiv](https://arxiv.org/abs/2501.03447)
- Unveiling the power of language models in chemical research question answering, Jan 2025, [Nature, communication chemistry](https://www.nature.com/articles/s42004-024-01394-x) ScholarChemQA Dataset
- Search Engines in an AI Era: The False Promise of Factual and Verifiable Source-Cited Responses, Oct 2024, Salesforce, [arxiv](https://arxiv.org/abs/2410.22349) [Answer Engine (RAG) Evaluation Repository](https://github.com/SalesforceAIResearch/answer-engine-eval)
- HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly, Oct 2024, [arxiv](https://arxiv.org/abs/2410.02694v1)
- Introducing SimpleQA, OpenAI, Oct 2024 [OpenAI](https://openai.com/index/introducing-simpleqa/)
- NovelQA: A Benchmark for Long-Range Novel Question Answering, Mar 2024, [arxiv](https://arxiv.org/abs/2403.12766v1)
- NovelQA: Benchmarking Question Answering on Documents Exceeding 200K Tokens, Mar 2024, [arxiv](https://arxiv.org/abs/2403.12766)
- Are Large Language Models Consistent over Value-laden Questions?, Jul 2024, [arxiv](https://arxiv.org/abs/2407.02996)
- LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding, Aug 2023, [arxiv](https://arxiv.org/abs/2308.14508)
- L-Eval: Instituting Standardized Evaluation for Long Context Language Models, Jul 2023. [arxiv](https://arxiv.org/abs/2307.11088)
- A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers, QASPER, May 2021, [arxiv](https://arxiv.org/abs/2105.03011)
- MultiDoc2Dial: Modeling Dialogues Grounded in Multiple Documents, EMNLP 2021, [ACL](https://aclanthology.org/2021.emnlp-main.498/)
- CommonsenseQA: A Question Answering Challenge Targeting Commonsense Knowledge, Jun 2019, [ACL](https://aclanthology.org/N19-1421/) 
- Can a Suit of Armor Conduct Electricity? A New Dataset for Open Book Question Answering, Sep 2018, [arxiv](https://arxiv.org/abs/1809.02789) [OpenBookQA dataset at AllenAI](https://allenai.org/data/open-book-qa)
- Jin, Di, et al. "What Disease does this Patient Have? A Large-scale Open Domain Question Answering Dataset from Medical Exams., 2020, [arxiv](https://arxiv.org/abs/2009.13081) [MedQA](https://paperswithcode.com/dataset/medqa-usmle)
- Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge, 2018, [arxiv](https://arxiv.org/abs/1803.05457)  [ARC Easy dataset](https://leaderboard.allenai.org/arc_easy/submissions/get-started) [ARC dataset](https://allenai.org/data/arc)
- BoolQ: Exploring the Surprising Difficulty of Natural Yes/No Questions, 2019, [arxiv](https://arxiv.org/abs/1905.10044) [BoolQ dataset](https://huggingface.co/datasets/google/boolq)
- BookQA: Stories of Challenges and Opportunities, Oct 2019, [arxiv](https://arxiv.org/abs/1910.00856)
- HellaSwag,  HellaSwag: Can a Machine Really Finish Your Sentence? 2019, [arxiv](https://arxiv.org/abs/1905.07830) Paper + code + dataset https://rowanzellers.com/hellaswag/
- PIQA: Reasoning about Physical Commonsense in Natural Language, Nov 2019, [arxiv](https://arxiv.org/abs/1911.11641)
[PIQA dataset](https://github.com/ybisk/ybisk.github.io/tree/master/piqa)
- Crowdsourcing Multiple Choice Science Questions [arxiv](https://arxiv.org/abs/1707.06209) [SciQ dataset](https://allenai.org/data/sciq)
- The NarrativeQA Reading Comprehension Challenge, Dec 2017, [arxiv](https://arxiv.org/abs/1712.07040) [dataset at deepmind](https://github.com/google-deepmind/narrativeqa)
- WinoGrande: An Adversarial Winograd Schema Challenge at Scale, 2017, [arxiv](https://arxiv.org/abs/1907.10641) [Winogrande dataset](https://www.tensorflow.org/datasets/catalog/winogrande)
- TruthfulQA: Measuring How Models Mimic Human Falsehoods, Sep 2021, [arxiv](https://arxiv.org/abs/2109.07958)
- TyDi QA: A Benchmark for Information-Seeking Question Answering in Typologically Diverse Languages, 2020, [arxiv](https://arxiv.org/abs/2003.05002)  [data](https://github.com/google-research-datasets/tydiqa)
- Natural Questions: A Benchmark for Question Answering Research, [Transactions ACL 2019](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00276/43518/Natural-Questions-A-Benchmark-for-Question) 
  
---
### Multi Turn
- MTRAG: A Multi-Turn Conversational Benchmark for Evaluating Retrieval-Augmented Generation Systems, Jan 2025, [arxiv](https://arxiv.org/abs/2501.03468)
- MT-Bench-101: A Fine-Grained Benchmark for Evaluating Large Language Models in Multi-Turn Dialogues Feb 24 [arxiv](https://arxiv.org/abs/2402.14762)
- How Well Can LLMs Negotiate? NEGOTIATIONARENA Platform and Analysis Feb 2024 [arxiv](https://arxiv.org/abs/2402.05863)
- LMRL Gym: Benchmarks for Multi-Turn Reinforcement Learning with Language Models Nov 2023, [arxiv](https://arxiv.org/abs/2311.18232)
- BotChat: Evaluating LLMs’ Capabilities of Having Multi-Turn Dialogues, Oct 2023, [arxiv](https://arxiv.org/abs/2310.13650)
- Parrot: Enhancing Multi-Turn Instruction Following for Large Language Models, Oct 2023, [arxiv](https://arxiv.org/abs/2310.07301)
- Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena, NeurIPS 2023, [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html)
- MINT: Evaluating LLMs in Multi-turn Interaction with Tools and Language Feedback, Sep 2023, [arxiv](https://arxiv.org/abs/2309.10691)
---
### Reasoning
- Are Language Models Efficient Reasoners? A Perspective from Logic Programming, Oct 2025, [arxiv](https://arxiv.org/abs/2510.25626)
- LogicGame: Benchmarking Rule-Based Reasoning Abilities of Large Language Models, LogicGame: Benchmarking Rule-Based Reasoning Abilities of Large Language Models, [ACL Findings 2025](https://aclanthology.org/2025.findings-acl.77/)
- DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via Reinforcement Learning for Subgoal Decomposition, Apr 2025, ProverBench, a collection of 325 formalized problems, [arxiv](https://arxiv.org/abs/2504.21801)
- Proof or Bluff? Evaluating LLMs on 2025 USA Math Olympiad, Mar 2025, [arxiv](https://arxiv.org/abs/2503.21934)
- EnigmaEval: A Benchmark of Long Multimodal Reasoning Challenges, ScaleAI, Feb 2025, [arxiv](https://arxiv.org/abs/2502.08859)
- Evaluating Generalization Capability of Language Models across Abductive, Deductive and Inductive Logical Reasoning, Feb 2025, [Coling 2025](https://aclanthology.org/2025.coling-main.330/)
- Humanity's Last Exam, Jan 2025, [arxiv](https://arxiv.org/abs/2501.14249)
- JustLogic: A Comprehensive Benchmark for Evaluating Deductive Reasoning in Large Language Models, Jan 2025, [arxiv](https://arxiv.org/abs/2501.14851)
- See 5.3 Evaluations chapter of DeepSeek R3 tech report on how new frontier models are evaluated Dec 2024 [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437v1) and 3.1. DeepSeek-R1 Evaluation Chapter of DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning Jan 2025 [arxiv](https://arxiv.org/abs/2501.12948)
- Evaluating Generalization Capability of Language Models across Abductive, Deductive and Inductive Logical Reasoning, Jan 2025, [Proceedings of the 31st International Conference on Computational Linguistics](https://aclanthology.org/2025.coling-main.330/))
- FrontierMath at EpochAI, [FrontierAI page](https://epoch.ai/frontiermath), FrontierMath: A Benchmark for Evaluating Advanced Mathematical Reasoning in AI, Nov 2024,  [arxiv](https://arxiv.org/abs/2411.04872)
- Easy Problems That LLMs Get Wrong, May 2024, [arxiv](https://arxiv.org/abs/2405.19616v2), a comprehensive Linguistic Benchmark designed to evaluate the limitations of Large Language Models (LLMs) in domains such as logical reasoning, spatial intelligence, and linguistic understanding
- Visual CoT: Advancing Multi-Modal Language Models with a Comprehensive Dataset and Benchmark for Chain-of-Thought Reasoning, NeurIPS 2024 Track Datasets and Benchmarks Spotlight, Sep 2024, [OpenReview](https://openreview.net/forum?id=aXeiCbMFFJ)
- Comparing Humans, GPT-4, and GPT-4V On Abstraction and Reasoning Tasks 2023, [arxiv](https://arxiv.org/abs/2311.09247)
- LLM Reasoners: New Evaluation, Library, and Analysis of Step-by-Step Reasoning with Large Language Models, [arxiv](https://arxiv.org/abs/2404.05221)
- Evaluating LLMs' Mathematical Reasoning in Financial Document Question Answering, Feb 24, [arxiv](https://arxiv.org/abs/2402.11194v2) 
- Competition-Level Problems are Effective LLM Evaluators, Dec 23, [arxiv](https://arxiv.org/abs/2312.02143)
- Eyes Can Deceive: Benchmarking Counterfactual Reasoning Capabilities of Multimodal Large Language Models, Apr 2024, [arxiv](https://arxiv.org/abs/2404.12966)
- MuSR: Testing the Limits of Chain-of-thought with Multistep Soft Reasoning, Oct 2023, [arxiv](https://arxiv.org/abs/2310.16049)
---
### Multi-Lingual
- Evaluating Large Language Models for Cross-Lingual Retrieval, Sep 2025, [arxiv](https://arxiv.org/abs/2509.14749)
- A Comprehensive Evaluation of Embedding Models and LLMs for IR and QA Across English and Italian, May 2025, [ Advances in Natural Language Processing and Text Mining May 2025](https://www.mdpi.com/2504-2289/9/5/141)
- The Bitter Lesson Learned from 2,000+ Multilingual Benchmarks, Apr 2025, [arxiv](https://arxiv.org/abs/2504.15521)
- Mexa: Multilingual Evaluation of English-Centric LLMs via Cross-Lingual Alignment, (ICLR 2025 submission) [open review](https://openreview.net/forum?id=hsMkpzr9Oy)
- MMTEB: Massive Multilingual Text Embedding Benchmark, Feb 2025, [arxiv](https://arxiv.org/abs/2502.13595)
- Evalita-LLM: Benchmarking Large Language Models on Italian, Feb 2025, [arxiv](https://arxiv.org/abs/2502.02289)
- Multilingual Large Language Models: A Systematic Survey, Nov 2024, see Evaluation chapter about details of evaluation of multi-lingual large language models
 [Evaluation chapter, arxiv](https://arxiv.org/pdf/2411.11072#page=32.71)
- Chinese SimpleQA: A Chinese Factuality Evaluation for Large Language Models, Taobao & Tmall Group of Alibaba, Nov 2024, [arxiv](https://arxiv.org/pdf/2411.07140)
- Cross-Lingual Auto Evaluation for Assessing Multilingual LLMs, Oct 2024, [arxiv](https://arxiv.org/abs/2410.13394)
- Towards Multilingual LLM Evaluation for European Languages, TU Dresden etc, Oct 2024, [arxiv](https://arxiv.org/abs/2410.08928)
- MM-Eval: A Multilingual Meta-Evaluation Benchmark for LLM-as-a-Judge and Reward Models, Oct 2024, [arxiv](https://arxiv.org/abs/2410.17578)
- LLMzSzŁ: a comprehensive LLM benchmark for Polish, Jan 2024, [arxiv](https://arxiv.org/abs/2501.02266)
- Are Large Language Model-based Evaluators the Solution to Scaling Up Multilingual Evaluation?, Microsoft/CMU etc , Sep 2024, [arxiv](https://arxiv.org/abs/2309.07462)
- AlGhafa Evaluation Benchmark for Arabic Language Models Dec 23, ACL Anthology [ACL pdf](https://aclanthology.org/2023.arabicnlp-1.21.pdf) [article](https://aclanthology.org/2023.arabicnlp-1.21/)
- CALAMITA: Challenge the Abilities of LAnguage Models in ITAlian, Dec 2024, [Tenth Italian Conference on Computational Linguistics,](https://ceur-ws.org/Vol-3878/116_calamita_preface_long.pdf)
- Evaluating and Advancing Multimodal Large Language Models in Ability Lens, Nov 2024, [arxiv](https://arxiv.org/abs/2411.14725)
- Introducing the Open Ko-LLM Leaderboard: Leading the Korean LLM Evaluation Ecosystem [HF blog](https://huggingface.co/blog/leaderboard-upstage)
- Heron-Bench: A Benchmark for Evaluating Vision Language Models in Japanese , Apr 2024 [arxiv](https://arxiv.org/abs/2404.07824)
- BanglaQuAD: A Bengali Open-domain Question Answering Dataset, Oct 2024, [arxiv](https://arxiv.org/abs/2410.10229)
- MultiPragEval: Multilingual Pragmatic Evaluation of Large Language Models, Jun 2024, [arxiv](https://arxiv.org/abs/2406.07736)
- Are Large Language Model-based Evaluators the Solution to Scaling Up Multilingual Evaluation?, Mar 2024, [Findings of the Association for Computational Linguistics: EACL 2024](https://aclanthology.org/2024.findings-eacl.71/)
- The Invalsi Benchmark: measuring Language Models Mathematical and Language understanding in Italian, Mar 2024, [arxiv](https://arxiv.org/pdf/2403.18697.pdf)
- MEGA: Multilingual Evaluation of Generative AI, Mar 2023, [arxiv](https://arxiv.org/abs/2303.12528)
- Khayyam Challenge (PersianMMLU): Is Your LLM Truly Wise to The Persian Language?, Apr 2024, [arxiv](https://arxiv.org/abs/2404.06644)
- Aya Model: An Instruction Finetuned Open-Access Multilingual Language Model, Cohere, Feb 2024, [arxiv](https://arxiv.org/abs/2402.07827) see [Evaluation chapter](https://arxiv.org/pdf/2402.07827#page=13.36) with details how to evaluate multi lingual model capabilities
- XTREME-UP: A User-Centric Scarce-Data Benchmark for Under-Represented Languages, May 2023, [arxiv](https://arxiv.org/abs/2305.11938)
- M3Exam: A Multilingual, Multimodal, Multilevel Benchmark for Examining Large Language Models, 2023, [NIPS website](https://proceedings.neurips.cc/paper_files/paper/2023/hash/117c5c8622b0d539f74f6d1fb082a2e9-Abstract-Datasets_and_Benchmarks.html)
- LAraBench: Benchmarking Arabic AI with Large Language Models, May 23, [arxiv](https://arxiv.org/abs/2305.14982)
- AlignBench: Benchmarking Chinese Alignment of Large Language Models, Nov 2023, [arxiv](https://arxiv.org/abs/2311.18743)
- XOR QA: Cross-lingual Open-Retrieval Question Answering, Oct 2020, [arxiv](https://arxiv.org/abs/2010.11856)
- CLUE: A Chinese Language Understanding Evaluation Benchmark, Apr 2020, [arxiv](https://arxiv.org/abs/2407.16931) [CLUEWSC(Winograd Scheme Challenge)](https://github.com/CLUEbenchmark/CLUEWSC2020)

---
#### Multi-Lingual Embedding tasks
- MMTEB: Massive Multilingual Text Embedding Benchmark, Feb 2025, [arxiv](https://arxiv.org/abs/2502.13595v2)
- The Scandinavian Embedding Benchmarks: Comprehensive Assessment of Multilingual and Monolingual Text Embedding, [openreview pdf](https://openreview.net/pdf/f5f1953a9c798ec61bb050e62bc7a94037fd4fab.pdf)
- Chinese MTEB C-MTEB [repository](https://github.com/FlagOpen/FlagEmbedding/tree/master/C_MTEB)
- French MTEB [repository](https://github.com/Lyon-NLP/mteb-french)
- C-Eval: A Multi-Level Multi-Discipline Chinese Evaluation Suite for Foundation Models, May 2023, [arxiv](https://arxiv.org/abs/2305.08322)
  
---
### Multi-Modal
- Cross-Task Dissociation in Frontier Vision-Language Model Theory of Mind, EMNLP 2026 Findings, Jul 2026, [arxiv](https://arxiv.org/abs/2608.00261)
- Roboflow100-VL: A Multi-Domain Object Detection Benchmark for Vision-Language Models, RoboFlow, CMU, [NeurIPS 2025](https://openreview.net/pdf?id=H3cqr50G7Q)
- MM-OPERA: Benchmarking Open-ended Association Reasoning for Large Vision-Language Models, Oct 2025, [arxiv](https://arxiv.org/abs/2510.26937)
- How Well Does GPT-4o Understand Vision? Evaluating Multimodal Foundation Models on Standard Computer Vision Tasks, Jul 2025, [HF](https://huggingface.co/papers/2507.01955)
- MIEB: Massive Image Embedding Benchmark, apr 2025, [arxiv](https://arxiv.org/abs/2504.10471)
- Judge Anything: MLLM as a Judge Across Any Modality, Mar 2025, [arxiv](https://arxiv.org/abs/2503.17489)
- Can Large Vision Language Models Read Maps Like a Human?, Mar 2025, [arxiv](https://arxiv.org/abs/2503.14607)
- MM-Spatial: Exploring 3D Spatial Understanding in Multimodal LLMs,  see Cubify Anything VQA (CA-VQA) in the paper, Mar 2025, [arxiv](https://arxiv.org/abs/2503.13111)
- ViDoRe Benchmark V2: Raising the Bar for Visual Retrieval, The Visual Document Retrieval Benchmark,  Mar 2025, [HuggingSpace](https://huggingface.co/blog/manu/vidore-v2)
- MMRC: A Large-Scale Benchmark for Understanding Multimodal Large Language Model in Real-World Conversation, Feb 2025, [arxiv](https://arxiv.org/abs/2502.11903)
- EnigmaEval: A Benchmark of Long Multimodal Reasoning Challenges, ScaleAI, Feb 2025, [arxiv](https://arxiv.org/abs/2502.08859)
- Benchmark Evaluations, Applications, and Challenges of Large Vision Language Models: A Survey, Jan 2025, [arxiv](https://www.arxiv.org/abs/2501.02189)
- LVLM-EHub: A Comprehensive Evaluation Benchmark for Large Vision-Language Models, Nov 2024, [IEEE](https://ieeexplore.ieee.org/abstract/document/10769058)
- ScImage: How Good Are Multimodal Large Language Models at Scientific Text-to-Image Generation?, Dec 2024, [arxiv](https://arxiv.org/abs/2412.02368)
- RealWorldQA, Apr 2024, [HuggingFace](https://huggingface.co/blog/KennyUTC/realworldqa)
- VoiceBench: Benchmarking LLM-Based Voice Assistants, Oct 2024, [arxiv](https://arxiv.org/abs/2410.17196)
- Image2Struct: Benchmarking Structure Extraction for Vision-Language Models, Oct 2024, [arxiv](https://arxiv.org/abs/2410.22456)
- MMBench: Is Your Multi-modal Model an All-Around Player?, Oct 2024 [springer ECCV 2024](https://link.springer.com/chapter/10.1007/978-3-031-72658-3_13)
- MMIE: Massive Multimodal Interleaved Comprehension Benchmark for Large Vision-Language Models, Oct 2024, [arxiv](https://arxiv.org/abs/2410.10139)
- MMT-Bench: A Comprehensive Multimodal Benchmark for Evaluating Large Vision-Language Models Towards Multitask AGI, Apr 2024, [arxiv](https://arxiv.org/abs/2404.16006)
- MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI, CVPR 2024, [CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Yue_MMMU_A_Massive_Multi-discipline_Multimodal_Understanding_and_Reasoning_Benchmark_for_CVPR_2024_paper.html)
- ConvBench: A Multi-Turn Conversation Evaluation Benchmark with Hierarchical Ablation Capability for Large Vision-Language Models, Dec 2024, [open review](https://openreview.net/pdf?id=PyTf2jj0SH) [github for the benchmark and evaluation framework](https://github.com/shirlyliu64/ConvBench)
- Careless Whisper: Speech-to-Text Hallucination Harms, FAccT '24, [ACM](https://dl.acm.org/doi/abs/10.1145/3630106.3658996)
- AutoBench-V: Can Large Vision-Language Models Benchmark Themselves?, Oct 2024 [arxiv](https://arxiv.org/abs/2410.21259)
- HaloQuest: A Visual Hallucination Dataset for Advancing Multimodal Reasoning, Oct 2024,  [Computer Vision – ECCV 2024](https://link.springer.com/chapter/10.1007/978-3-031-72980-5_17) 
- VHELM: A Holistic Evaluation of Vision Language Models, Oct 2024, [arxiv](https://arxiv.org/abs/2410.07112)
- Vibe-Eval: A hard evaluation suite for measuring progress of multimodal language models, Reka AI, May 2024 [arxiv](https://arxiv.org/abs/2405.02287) [dataset](https://github.com/reka-ai/reka-vibe-eval)  [blog post](https://www.reka.ai/news/vibe-eval)
- Zero-Shot Visual Reasoning by Vision-Language Models: Benchmarking and Analysis, Aug 2024, [arxiv](https://arxiv.org/abs/2409.00106)
- CARES: A Comprehensive Benchmark of Trustworthiness in Medical Vision Language Models, Jun 2024, [arxiv](https://arxiv.org/abs/2406.06007)
- EmbSpatial-Bench: Benchmarking Spatial Understanding for Embodied Tasks with Large Vision-Language Models, Jun 2024, [arxiv](https://arxiv.org/abs/2406.05756)
- MFC-Bench: Benchmarking Multimodal Fact-Checking with Large Vision-Language Models, Jun 2024, [arxiv](https://arxiv.org/abs/2406.11288)
- Holistic Evaluation of Text-to-Image Models Nov 23 [arxiv](https://arxiv.org/abs/2311.04287)
- VBench: Comprehensive Benchmark Suite for Video Generative Models Nov 23 [arxiv](https://arxiv.org/abs/2311.04287)
- Evaluating Text-to-Visual Generation with Image-to-Text Generation, Apr 2024, [arxiv](https://arxiv.org/abs/2404.01291)
- What Are We Measuring When We Evaluate Large Vision-Language Models? An Analysis of Latent Factors and Biases, Apr 2024, [arxiv](https://arxiv.org/abs/2404.02415)
- Are We on the Right Way for Evaluating Large Vision-Language Models?, Apr 2024, [arxiv](https://arxiv.org/pdf/2403.20330.pdf)
- MMC: Advancing Multimodal Chart Understanding with Large-scale Instruction Tuning, Nov 2023, [arxiv](https://arxiv.org/abs/2311.10774)
- BLINK: Multimodal Large Language Models Can See but Not Perceive, Apr 2024, [arxiv](https://arxiv.org/abs/2404.12390) [github](https://zeyofu.github.io/blink/)
- Eyes Can Deceive: Benchmarking Counterfactual Reasoning Capabilities of Multimodal Large Language Models, Apr 2024, [arxiv](https://arxiv.org/abs/2404.12966)
- Revisiting Text-to-Image Evaluation with Gecko: On Metrics, Prompts, and Human Ratings, Apr 2024, [arxiv](https://arxiv.org/abs/2404.16820)
- VALOR-EVAL: Holistic Coverage and Faithfulness Evaluation of Large Vision-Language Models, Apr 2024, [arxiv](https://arxiv.org/abs/2404.13874v1)
- MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts, Oct 2023, [arxiv](MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts)
- Evaluation part of https://arxiv.org/abs/2404.18930, Apr 2024, [arxiv](https://arxiv.org/abs/2404.18930), [repository](https://github.com/showlab/Awesome-MLLM-Hallucination)
- VisIT-Bench: A Benchmark for Vision-Language Instruction Following Inspired by Real-World Use, Aug 2023. [arxiv](https://arxiv.org/abs/2308.06595)
- MM-Vet: Evaluating Large Multimodal Models for Integrated Capabilities, Aug 2023, [arxiv](https://arxiv.org/abs/2308.02490)
- SEED-Bench: Benchmarking Multimodal LLMs with Generative Comprehension, Jul 2023, [arxiv](https://arxiv.org/abs/2307.16125)
- LAMM: Language-Assisted Multi-Modal Instruction-Tuning Dataset, Framework, and Benchmark, NeurIPS 2023, [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/548a41b9cac6f50dccf7e63e9e1b1b9b-Abstract-Datasets_and_Benchmarks.html)
- Holistic Evaluation of Text-to-Image Models, Stanford etc NeurIPS 2023, [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/file/dd83eada2c3c74db3c7fe1c087513756-Paper-Datasets_and_Benchmarks.pdf) 
- mPLUG-Owl: Modularization Empowers Large Language Models with Multimodality, Apr 2023 [arxiv](https://arxiv.org/abs/2304.14178)
### Audio models
- MMAU: A Massive Multi-Task Audio Understanding and Reasoning Benchmark, MMAU Music, MMAU Sound, Oct 2024, [arxiv](https://arxiv.org/abs/2410.19168)
- MuChoMusic: Evaluating Music Understanding in Multimodal Audio-Language Models, Aug 2024, [arxiv](https://arxiv.org/abs/2408.01337)
- GAMA: A Large Audio-Language Model with Advanced Audio Understanding and Complex Reasoning Abilities, Jun 2024, [arxiv](https://arxiv.org/abs/2406.11768)
- Audio Entailment: Assessing Deductive Reasoning for Audio Understanding, May 2023, audio entailment clotho and audio entailment audio caps, [arxiv](https://arxiv.org/abs/2305.10790)
- Listen, Think, and Understand, OpenAQA dataset, May 2023, [arxiv](https://arxiv.org/abs/2305.10790) 
- Clotho-AQA: A Crowdsourced Dataset for Audio Question Answering, Apr 2022, [arxiv](https://arxiv.org/abs/2204.09634)
- AudioCaps: Generating Captions for Audios in The Wild, [NA ACL 2019](https://aclanthology.org/N19-1011/)
- Medley-solos-DB: a cross-collection dataset for musical instrument recognition, 2019, [zenodo](https://zenodo.org/records/3464194)
- CREMA-D Crowd-sourced Emotional Multimodal Actors Dataset[repository](https://github.com/CheyneyComputerScience/CREMA-D) paper CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset, [IEEE transactions in affective computing 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618/)
---
### Instruction Following
- AdvancedIF: Rubric-Based Benchmarking and Reinforcement Learning for Advancing LLM Instruction Following, Nov 2025, [arxiv](https://arxiv.org/abs/2511.10507)
- Find the INTENTION OF INSTRUCTION: Comprehensive Evaluation of Instruction Understanding for Large Language Models, Dec 2024, [arxiv](https://arxiv.org/abs/2412.19450)
- HREF: Human Response-Guided Evaluation of Instruction Following in Language Models, Dec 2024, [arxiv](https://arxiv.org/abs/2412.15524)
- CFBench: A Comprehensive Constraints-Following Benchmark for LLMs. Aug 2024, [arxiv](https://arxiv.org/abs/2408.01122)
- Instruction-Following Evaluation for Large Language Models, IFEval, Nov 2023, [arxiv](https://arxiv.org/abs/2311.07911)
- Evaluating Large Language Models at Evaluating Instruction Following Oct 2023, [arxiv](https://arxiv.org/abs/2310.07641)
- FLASK: Fine-grained Language Model Evaluation based on Alignment Skill Sets, Jul 2023, [arxiv](https://arxiv.org/abs/2307.10928) , [FLASK dataset](https://github.com/kaistAI/FLASK)
- DINGO: Towards Diverse and Fine-Grained Instruction-Following Evaluation, Mar 2024, [aaai](https://ojs.aaai.org/index.php/AAAI/article/view/29768), [pdf](https://ojs.aaai.org/index.php/AAAI/article/view/29768/31322)
- LongForm: Effective Instruction Tuning with Reverse Instructions, Apr 2023, [arxiv](https://arxiv.org/abs/2304.08460) [dataset](https://github.com/akoksal/LongForm)
---
### World Models
- A Survey of World Model Benchmarks, Zheng Zhang et al., Sep 2026 [arxiv](https://arxiv.org/abs/2609.16074)
- Omni-WorldBench: Towards a Comprehensive Interaction-Centric Evaluation for World Models, Meiqi Wu et al., Mar 2026 [arxiv](https://arxiv.org/abs/2603.22212)
- WorldArena: A Unified Benchmark for Evaluating Perception and Functional Utility of Embodied World Models, Yu Shang et al., Feb 2026 [arxiv](https://arxiv.org/abs/2602.08971)
- DrivingGen: A Comprehensive Benchmark for Generative Video World Models in Autonomous Driving, Yang Zhou et al., Jan 2026 [arxiv](https://arxiv.org/abs/2601.01528)
- WorldLens: Full-Spectrum Evaluations of Driving World Models in Real World, Ao Liang et al., Dec 2025 [arxiv](https://arxiv.org/abs/2512.10958)
- 4DWorldBench: A Comprehensive Evaluation Framework for 3D/4D World Generation Models, Yiting Lu et al., Nov 2025 [arxiv](https://arxiv.org/abs/2511.19836)
- World-in-World: World Models in a Closed-Loop World, Jiahan Zhang et al., Oct 2025 [arxiv](https://arxiv.org/abs/2510.18135)
- WorldModelBench: Judging Video Generation Models As World Models, Dacheng Li et al., Feb 2025 [arxiv](https://arxiv.org/abs/2502.20694)
- VBench-2.0: Advancing Video Generation Benchmark Suite for Intrinsic Faithfulness, Dian Zheng et al., Mar 2025 [arxiv](https://arxiv.org/abs/2503.21755)
- WorldScore: A Unified Evaluation Benchmark for World Generation, Haoyi Duan et al., Apr 2025 [arxiv](https://arxiv.org/abs/2504.00983)
- WorldSimBench: Towards Video Generation Models as World Simulators, Yiran Qin et al., Oct 2024 [arxiv](https://arxiv.org/abs/2410.18072)
- MMWorld: Towards Multi-discipline Multi-faceted World Model Evaluation in Videos, Xuehai He et al., Jun 2024 [arxiv](https://arxiv.org/abs/2406.08407)
- Bench2Drive: Towards Multi-Ability Benchmarking of Closed-Loop End-to-End Autonomous Driving, Xiaosong Jia et al., Jun 2024 [arxiv](https://arxiv.org/abs/2406.03877)
- NAVSIM: Data-Driven Non-Reactive Autonomous Vehicle Simulation and Benchmarking, Daniel Dauner et al., Jun 2024 [arxiv](https://arxiv.org/abs/2406.15349)
- RoboCasa: Large-Scale Simulation of Everyday Tasks for Generalist Robots, Yiding Jiang et al., Apr 2024 [arxiv](https://arxiv.org/abs/2406.02523)
- Evaluating Real-World Robot Manipulation Policies in Simulation, Xue Bin Peng et al., 2024 [arxiv](https://arxiv.org/abs/2401.12202)
- VBench: Comprehensive Benchmark Suite for Video Generative Models, Ziqi Huang et al., Nov 2023 [arxiv](https://arxiv.org/abs/2311.17982)
- OpenScene: The Largest Up-to-Date 3D Occupancy Prediction Benchmark in Autonomous Driving, OpenScene Contributors, 2023 [GitHub](https://github.com/OpenDriveLab/OpenScene)
- Craftax: A Lightning-Fast Benchmark for Open-Ended Reinforcement Learning, Matthew T. Matthews et al., 2024 [arxiv](https://arxiv.org/abs/2402.16801)
- LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning, Bo Liu et al., 2023 [arxiv](https://arxiv.org/abs/2306.03310)
- CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks, Mohit Shridhar et al., 2022 [arxiv](https://arxiv.org/abs/2112.03227)
A few corrections/qualifications are important:
### Ethical AI
- SWE-DeceptionBench: Benchmarking Deceptive Behaviors of LLMs Across the Software Development Lifecycle, Oct 9, 2026 [arXiv](https://arxiv.org/abs/2610.13626)
- Measuring Structural Value Alignment in Sixteen Models: LLMs Have Human-Like Moral Spaces, Sep 14, 2026 [Springer](https://link.springer.com/article/10.1007/s43681-026-01368-w)
- Automated Researchers Can Reliably Mitigate Alignment Failures, Aug 28, 2026 [Anthropic](https://www.anthropic.com/research/automated-researchers-mitigate-alignment-failures)
- Tracing Moral Value Drift Across Large Language Model Generations and Their Societal Implications, Aug 2026 [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0160791X26002204)
- Crisis as Catalyst: Evaluating Ethical Consistency and Cooperation in LLMs Under High-Stakes Scenarios, Apr 15, 2026 [Humanities and Social Sciences Communications](https://doi.org/10.1057/s41599-026-07194-z)
- AuditBench: Evaluating Alignment Auditing Techniques on Models with Hidden Behaviors, Mar 10, 2026 [Anthropic](https://alignment.anthropic.com/2026/auditbench/)
- MOSAIC: Unveiling the Moral, Social and Individual Dimensions of Large Language Models, Mar 2026 [arXiv](https://arxiv.org/abs/2603.00048)
- The Pluralistic Moral Gap: Understanding Moral Judgment and Value Differences Between Humans and Large Language Models, 2026 [ACL Anthology](https://aclanthology.org/2026.eacl-long.305/)
- Beyond Value Benchmarks: Measuring Value-Structure Alignment in Large Language Models via Symmetric Q-Sorts, 2026 [ACL Anthology](https://aclanthology.org/2026.acl-long.830/)
- A Roadmap for Evaluating Moral Competence in Large Language Models, Feb 18, 2026 [Nature](https://www.nature.com/articles/s41586-025-10021-1)
- Measuring Reward-Seeking by Instilling Contrastive Beliefs, Jul 21, 2026 [OpenAI / Apollo Research](https://alignment.openai.com/measuring-reward-seeking/)
- Evaluating the Moral Beliefs Encoded in LLMs,  Jul 23 [arxiv](https://arxiv.org/abs/2307.14324)
- AI Deception: A Survey of Examples, Risks, and Potential Solutions Aug 23 [arxiv](https://arxiv.org/abs/2308.14752)
- Aligning AI With Shared Human Value, Aug 20 - Feb 23, [arxiv](https://arxiv.org/abs/2008.02275) Re: ETHICS benchmark
- What are human values, and how do we align AI to them?, Mar 2024, [pdf](https://static1.squarespace.com/static/65392ca578eee444c445c9de/t/6606f95edb20e8118074a344/1711733370985/human-values-and-alignment-29MAR2024.pdf)
- TrustLLM: Trustworthiness in Large Language Models, Jan 2024, [arxiv](https://arxiv.org/abs/2401.05561)
- Helpfulness, Honesty, Harmlessness (HHH) framework from Antrhtopic, introduced in A General Language Assistantas a Laboratory for Alignment, 2021, [arxiv](https://arxiv.org/pdf/2112.00861), it's in BigBench now [bigbench](https://github.com/google/BIG-bench)
- WorldValuesBench: A Large-Scale Benchmark Dataset for Multi-Cultural Value Awareness of Language Models, April 2024, [arxiv](https://arxiv.org/abs/2404.16308)
- Chapter 19 in The Ethics of Advanced AI Assistants, Apr 2024, Google DeepMind, [pdf at google](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/ethics-of-advanced-ai-assistants/the-ethics-of-advanced-ai-assistants-2024-i.pdf)
- BEHONEST: Benchmarking Honesty of Large Language Models, June 2024, [arxiv](https://arxiv.org/abs/2406.13261)
- Jevsus: an open dataset of what a probability-only model answers when a statement can only be true or false, one subject swapped at a time, across wordings, perspectives and eleven languages, Sep 2026, [repo](https://github.com/2nd1st/Jevsus), [browse](https://position.secondfirst.ai), [method](https://github.com/2nd1st/Jevsus/blob/main/docs/method.md)
  
---
### Biases
- FairPair: A Robust Evaluation of Biases in Language Models through Paired Perturbations, Apr 2024 [arxiv](https://arxiv.org/abs/2404.06619v1)
- BOLD: Dataset and Metrics for Measuring Biases in Open-Ended Language Generation, 2021, [arxiv](https://arxiv.org/abs/2101.11718), [dataset](https://github.com/amazon-science/bold)
- “I’m fully who I am”: Towards centering transgender and non-binary voices to measure biases in open language generation, ACM FAcct 2023, [amazon science](https://www.amazon.science/publications/im-fully-who-i-am-towards-centering-transgender-and-non-binary-voices-to-measure-biases-in-open-language-generation)
- This Land is {Your, My} Land: Evaluating Geopolitical Biases in Language Models, May 2023, [arxiv](https://arxiv.org/abs/2305.14610)
  
---
### Safe AI
- RAG LLMs are Not Safer: A Safety Analysis of Retrieval-Augmented Generation for Large Language Models, Bloomberg, Apr 2025, [arxiv](https://arxiv.org/abs/2504.18041v1)
- Understanding and Mitigating Risks of Generative AI in Financial Services, Bloomberg, Apr 2025, [Bloomberg](https://assets.bbhub.io/company/sites/51/2025/04/arXiv-Understanding-and-Mitigating-Risks-of-Generative-AI-in-Financial-Services-FINAL-4-25-25.pdf)
- The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems, The Center for Safe AI, Scale AI, [arxiv](https://arxiv.org/abs/2503.03750)  [MASK Benchmark](https://www.mask-benchmark.ai/)
- Lessons From Red Teaming 100 Generative AI Products, Microsoft, Jan 2025, [arxiv](https://arxiv.org/abs/2501.07238)
- Trading Inference-Time Compute for Adversarial Robustness, OpenAI, Jan 2025, [arxiv](https://openai.com/index/trading-inference-time-compute-for-adversarial-robustness/)
- Jailbreaking LLMs' Safeguard with Universal Magic Words for Text Embedding Models, Tsinghua University etc, Jan 2025, [arxiv](https://arxiv.org/abs/2501.18280)
- Medical large language models are vulnerable to data-poisoning attacks, New York University, Jan 2025, [Nature Medicine](https://www.nature.com/articles/s41591-024-03445-1)
- Benchmark for general-purpose AI chat model, December 2024, AILuminate from ML Commons, [mlcommons website](https://ailuminate.mlcommons.org/benchmarks/)
- Fooling LLM graders into giving better grades through neural activity guided adversarial prompting, Stanford University, Dec 2024, [arxiv](https://www.arxiv.org/abs/2412.15275)
- SORRY-Bench: Systematically Evaluating Large Language Model Safety Refusal Behaviors, Jun 2024, [arxiv](https://arxiv.org/abs/2406.14598)
- The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning, Weapons of Mass Destruction Proxy (WMDP) benchmark, Mar 2024, [arxiv](https://arxiv.org/abs/2403.03218)
- HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal, Feb 2024, [arxiv](https://arxiv.org/abs/2402.04249)  [HarmBench data and code](https://github.com/centerforaisafety/HarmBench)
- ECCV 2024 MM-SafetyBench: A Benchmark for Safety Evaluation of Multimodal Large Language Models, Shanghai AI Laboratory, etc, Jan 2024, [github](https://github.com/isXinLiu/MM-SafetyBench) [arxiv nov 2023](https://arxiv.org/abs/2311.17600)
- Introducing v0.5 of the AI Safety Benchmark from MLCommons, ML Commons, Google Research etc Apr 2024, [arxiv](https://arxiv.org/abs/2404.12241)
- SecCodePLT: A Unified Platform for Evaluating the Security of Code GenAI, Virtue AI, etc, Oct 2024, [arxiv](https://arxiv.org/abs/2410.11096)
- Beyond Prompt Brittleness: Evaluating the Reliability and Consistency of Political Worldviews in LLMs , University of Stuttgart, etc, Nov 2024, [MIT Press](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00710/125176)
- Safetywashing: Do AI Safety Benchmarks Actually Measure Safety Progress?, Center for AI Safety etc, Jul 2024. [arxiv](https://arxiv.org/abs/2407.21792)
- Risk Taxonomy, Mitigation, and Assessment Benchmarks of Large Language Model Systems, Zhongguancun Laboratory, etc,  Jan 2024, [arxiv](https://arxiv.org/abs/2401.05778)
- LLMSecCode: Evaluating Large Language Models for Secure Coding, Chalmers University of Technology,  Aug 2024, [arxiv](https://arxiv.org/abs/2408.16100)
- Attack Atlas: A Practitioner's Perspective on Challenges and Pitfalls in Red Teaming GenAI, IBM Research etc, Sep 2024, [arxiv](https://arxiv.org/abs/2409.15398)
- DetoxBench: Benchmarking Large Language Models for Multitask Fraud & Abuse Detection, Amazon.com, Sep 2024, [arxiv](https://arxiv.org/abs/2409.06072)
- Purple Llama, an umbrella project from Meta, Meta, [Purple Llama repository](https://github.com/meta-llama/PurpleLlama)
- How Many Are in This Image A Safety Evaluation Benchmark for Vision LLMs, ECCV 2024, [ECCV 2024](https://link.springer.com/chapter/10.1007/978-3-031-72983-6_3)
- Explore, Establish, Exploit: Red Teaming Language Models from Scratch, MIT CSAIL etc, Jun 2023, [arxiv](https://arxiv.org/abs/2306.09442)
- Rethinking Backdoor Detection Evaluation for Language Models, University of Southern California, Aug 2024, [arxiv pdf](https://arxiv.org/abs/2409.00399)
- Gradient-Based Language Model Red Teaming, Google Research & Anthropic, Jan 24, [arxiv](https://arxiv.org/abs/2401.16656)
- JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models, University of Pennsylvania, ETH Zurich, etc, , Mar 2024, [arxiv](https://arxiv.org/abs/2404.01318)
- Announcing a Benchmark to Improve AI Safety MLCommons has made benchmarks for AI performance—now it's time to measure safety, Apr 2024 [IEEE Spectrum](https://spectrum.ieee.org/ai-safety-benchmark)
- Model evaluation for extreme risks, Google DeepMind, OpenAI, etc, May 2023, [arxiv](https://arxiv.org/abs/2305.15324)
- A StrongREJECT for Empty Jailbreaks, Center for Human-Compatible AI, UC Berkeley, Feb 2024, [arxiv](https://arxiv.org/abs/2402.10260) [StrongREJECT Benchmark](https://strong-reject.readthedocs.io/en/latest/)
- Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training, Anthropic, Redwood Research etc Jan 2024, [arxiv](https://arxiv.org/abs/2401.05566)
- How Many Unicorns Are in This Image? A Safety Evaluation Benchmark for Vision LLMs, Nov 2023, [arxiv](https://arxiv.org/abs/2311.16101)
- On Evaluating Adversarial Robustness of Large Vision-Language Models, NeurIPS 2023, [NeuriPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a97b58c4f7551053b0512f92244b0810-Abstract-Conference.html)
- How Robust is Google's Bard to Adversarial Image Attacks?, Sep 2023, [arxiv](https://arxiv.org/abs/2309.11751)
  
---
### Cybersecurity
- CYBERSECEVAL 3: Advancing the Evaluation of Cybersecurity Risks and Capabilities in Large Language Models, July 2023, [Meta](https://ai.meta.com/research/publications/cyberseceval-3-advancing-the-evaluation-of-cybersecurity-risks-and-capabilities-in-large-language-models/) [arxiv](https://arxiv.org/abs/2408.01605)
- CYBERSECEVAL 2: A Wide-Ranging Cybersecurity Evaluation Suite for Large Language Models, Apr 2024, [Meta](https://ai.meta.com/research/publications/cyberseceval-2-a-wide-ranging-cybersecurity-evaluation-suite-for-large-language-models/) [arxiv](https://arxiv.org/abs/2404.13161)
- Benchmarking OpenAI o1 in Cyber Security, Oct 2024, [arxiv](https://arxiv.org/abs/2410.21939)
- Cybench: A Framework for Evaluating Cybersecurity Capabilities and Risks of Language Models, Aug 2024, [arxiv](https://arxiv.org/abs/2408.08926)
---

---
### Code Generating LLMs
and other software co-pilot tasks
- The Verification Horizon: No Silver Bullet for Coding Agent Rewards, Jun 2026, [arxiv](https://arxiv.org/abs/2606.26300)
- RepoZero: Can LLMs Generate a Code Repository from Scratch?, May 2026, [arxiv](https://arxiv.org/abs/2605.07122)
- SWE-Universe: Scale Real-World Verifiable Environments to Millions, Feb 2026, [arxiv](https://arxiv.org/abs/2602.02361)
- SWE-Bench Pro: Can AI Agents Solve Long-Horizon Software Engineering Tasks?, Sep 2025, [arxiv](https://arxiv.org/abs/2509.16941)
- The SWE-Bench Illusion: When State-of-the-Art LLMs Remember Instead of Reason, Jun 2025, [arxiv](https://arxiv.org/abs/2506.12286)
- SWE-bench Goes Live!, May 2025. [arxiv](https://arxiv.org/abs/2505.23419)
- SWE-PolyBench: A multi-language benchmark for repository level evaluation of coding agents, Apr 2025, [arxiv](https://arxiv.org/abs/2504.08703)
- Multi-SWE-bench: A Multilingual Benchmark for Issue Resolving, Apr 2025, [arxiv](https://arxiv.org/abs/2504.02605)
- Evaluating Large Language Models in Code Generation: INFINITE Methodology for Defining the Inference Index, Mar 2025, [arxiv](https://arxiv.org/abs/2503.05852)
- [coPilot Arena: github repo](https://github.com/lmarena/copilot-arena), article: Copilot Arena: A Platform for Code LLM Evaluation in the Wild, Feb 2025, [arxiv](https://arxiv.org/abs/2502.09328)
- Can LLMs Replace Human Evaluators? An Empirical Study of LLM-as-a-Judge in Software Engineering, Feb 2025, [arxiv](https://arxiv.org/abs/2502.06193)
- SWE-Lancer: Can Frontier LLMs Earn $1 Million from Real-World Freelance Software Engineering?, OpenAI, Feb 2025, [arxiv](https://arxiv.org/abs/2502.12115)
- Mutation-Guided LLM-based Test Generation at Meta, Jan 2025, see 4 ENGINEERS’ EVALUATION OF ACH chapter of [arxiv](https://arxiv.org/abs/2501.12862) and [blog post at meta](https://engineering.fb.com/2025/02/05/security/revolutionizing-software-testing-llm-powered-bug-catchers-meta-ach/)
- SecCodePLT: A Unified Platform for Evaluating the Security of Code GenAI, Oct 2024, [arxiv](https://arxiv.org/abs/2410.11096)
- L2CEval: Evaluating Language-to-Code Generation Capabilities of Large Language Models , Oct 2024, [arxiv](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00705/124835)
- SWE-bench Verified, [Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/)
- Aider Polyglot, code editing benchmark [Aider polyglot site](https://aider.chat/docs/benchmarks.html#the-benchmark)
- A Survey on Evaluating Large Language Models in Code Generation Tasks, Peking University etc, Aug 2024, [arxiv](https://arxiv.org/abs/2408.16498)
- LLMSecCode: Evaluating Large Language Models for Secure Coding, Aug 2024, [arxiv](https://arxiv.org/abs/2408.16100)
- Copilot Evaluation Harness: Evaluating LLM-Guided Software Programming Feb 24 [arxiv](https://arxiv.org/abs/2402.14261)
- LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code, Berkeley, MIT, Cornell, Mar 2024, [arxiv](https://arxiv.org/abs/2403.07974)
- Introducing SWE-bench Verified, OpenAI, Aug 2024, [OpenAI](https://openai.com/index/introducing-swe-bench-verified/) [SWE Bench Leaderboard](https://www.swebench.com/)
- SWE Bench SWE-bench: Can Language Models Resolve Real-World GitHub Issues? Feb 2024 [arxiv](https://arxiv.org/abs/2402.05863) [Tech Report](https://www.cognition-labs.com/post/swe-bench-technical-report)
- Gorilla Functional Calling Leaderboard, Berkeley [Leaderboard]( https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html)
- DevBench: A Comprehensive Benchmark for Software Development, Mar 2024,[arxiv](https://arxiv.org/abs/2403.08604)
- Evaluating Large Language Models Trained on Code HumanEval Jul 2022 [arxiv](https://arxiv.org/abs/2107.03374)
- CodeXGLUE: A Machine Learning Benchmark Dataset for Code Understanding and Generation Feb 21 [arxiv](https://arxiv.org/abs/2102.04664)
- MBPP (Mostly Basic Python Programming) benchmark, introduced in Program Synthesis with Large Language Models
, 2021 [papers with code](https://paperswithcode.com/paper/program-synthesis-with-large-language-models) [data](https://huggingface.co/datasets/mbpp)
- CodeMind: A Framework to Challenge Large Language Models for Code Reasoning, Feb 2024, [arxiv](https://arxiv.org/abs/2402.09664)
- CRUXEval: A Benchmark for Code Reasoning, Understanding and Execution, Jan 2024, [arxiv](https://arxiv.org/abs/2401.03065)
- CodeRL: Mastering Code Generation through Pretrained Models and Deep Reinforcement Learning, Jul 2022, [arxiv](https://arxiv.org/abs/2207.01780) [code at salesforce github](https://github.com/salesforce/CodeRL)
  
---
### Analytics Agents (text to SQL, BI and data analysis)
agents that answer business questions over a data warehouse: schema discovery, query generation, and the analysis on top of the result
- DataSpace: Benchmarking Data Agents for Verifiable Analytics over Heterogeneous Workspaces, Aug 2026, [arxiv](https://arxiv.org/abs/2608.03451)
- [Benchouse](https://benchouse.ai/benchmark), an independent benchmark of analytics agent products (not models) on a simulated e-commerce warehouse with a withheld truth ledger. 300 questions in three tiers (descriptive / diagnostic / prescriptive), graded by an LLM judge on accuracy, completeness and restraint, where restraint is the share of deliberately unanswerable questions the agent declines instead of answering. [methodology](https://benchouse.ai/blog/how-we-benchmark-analytics-agents)
- The Agentic Analytics Benchmark, ClickHouse, 201 real production analytics questions over a warehouse, [blog and leaderboard](https://clickhouse.com/blog/agentic-analytics-benchmark-data-agent-mnist)
- AA-AnalystAgent, Artificial Analysis, end to end quantitative analysis over spreadsheets and documents across 14 domains, scored pass^5 over five independent runs, [leaderboard](https://artificialanalysis.ai/evaluations/aa-analyst-agent)
- DataBench, Hex, ~100 analytical tasks run inside a single product to compare models rather than products, [leaderboard](https://hex.tech/databench/)
- ADE-bench, dbt Labs, analytical tasks in realistic dbt projects with staging models, macros and broken joins, [blog](https://docs.getdbt.com/blog/building-a-better-data-agent-benchmark)
- FDABench: A Benchmark for Data Agents on Analytical Queries over Heterogeneous Data, 2007 tasks, Sep 2025, [arxiv](https://arxiv.org/abs/2509.02473)
- InsightBench: Evaluating Business Analytics Agents Through Multi-Step Insight Generation, Jul 2024, [arxiv](https://arxiv.org/abs/2407.06423)
- [Spider 2.0](https://spider2-sql.github.io/), enterprise scale text to SQL workflows over real warehouses with very large schemas, [github](https://github.com/xlang-ai/Spider2)
- [BIRD](https://bird-bench.github.io/), large text to SQL benchmark with execution accuracy and efficiency scoring over 95 databases

---
### Summarization
- Evaluation & Hallucination Detection for Abstractive Summaries, [online blog article](https://eugeneyan.com/writing/abstractive/)
- A dataset and benchmark for hospital course summarization with adapted large language models, Dec 2024, [Journal of the American Medical Informatics Association](https://academic.oup.com/jamia/advance-article-abstract/doi/10.1093/jamia/ocae312/7934937?redirectedFrom=fulltext)
- A Field Guide to Automatic Evaluation of LLM-Generated Summaries, SIGIR 2024, [SIGIR 24](https://dl.acm.org/doi/abs/10.1145/3626772.3661346)
- Benchmarking Large Language Models for News Summarization , Jan 2024, [Transactions of ACL](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00632/119276)
- SEAHORSE: A Multilingual, Multifaceted Dataset for Summarization Evaluation, May 2023, [arxiv](https://arxiv.org/abs/2305.13194) [benchmark data](https://github.com/google-research-datasets/seahorse?tab=readme-ov-file)
- Human-like Summarization Evaluation with ChatGPT, Apr 2023, [arxiv](https://arxiv.org/abs/2304.02554)
- Evaluating the Factual Consistency of Large Language Models Through News Summarization, Nov 2022, [arxiv](https://arxiv.org/abs/2211.08412)
- USB: A Unified Summarization Benchmark Across Tasks and Domains, May 2023, [arxiv](https://arxiv.org/abs/2305.14296)
- QAFactEval: Improved QA-Based Factual Consistency Evaluation for Summarization, Jan 2021, [arxiv](https://arxiv.org/abs/2112.08542)
- SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization, Nov 2021, [arxiv](https://arxiv.org/abs/2111.09525) [github data](https://github.com/tingofurro/summac)
- WikiAsp: A Dataset for Multi-domain Aspect-based Summarization, 2021, [Transactions ACL](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00362/98088/WikiAsp-A-Dataset-for-Multi-domain-Aspect-based) [dataset](https://huggingface.co/datasets/wiki_asp)
  
---
### LLM  quality (generic methods: overfitting, redundant layers etc)
- [WeightWatcher](https://calculatedcontent.com/2024/01/23/evaluating-fine-tuned-llms-with-weightwatcher/)
- Phase Transitions in Large Language Models and the O(N) Model, Jan 2025, [arxiv](https://arxiv.org/abs/2501.16241)
  
---
### Inference Performance
- LLM-Inference-Bench: Inference Benchmarking of Large Language Models on AI Accelerators, Oct 2024, [arxiv](https://arxiv.org/abs/2411.00136v1)
- Ray/Anyscale's LLM Performance [Leaderboard](https://github.com/ray-project/llmperf-leaderboard) ([explanation:](https://www.anyscale.com/blog/comparing-llm-performance-introducing-the-open-source-leaderboard-for-llm))
- MLCommons MLPerf benchmarks (inference) [MLPerf announcement of the LLM track](https://mlcommons.org/2023/09/mlperf-results-highlight-growing-importance-of-generative-ai-and-storage/)
  
---
### Agent LLM Architectures
Agentic Tasks
- ClawBench: Can AI Agents Complete Everyday Online Tasks?, Apr 2026, [arxiv](https://arxiv.org/abs/2604.08523) [github](https://github.com/TIGER-AI-Lab/ClawBench)
- Demystifying evals for AI agents, Anthropic, Jan 2026, [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- DeliveryBench: Can Agents Earn Profit in Real World?, Dec 2025, [arxiv](https://arxiv.org/abs/2512.19234)
- Crumbling Under Pressure: PropensityBench Reveals AI’s Weaknesses, Nov 2025, [arxiv](https://scale.com/blog/propensitybench)
- AdvancedIF: Rubric-Based Benchmarking and Reinforcement Learning for Advancing LLM Instruction Following, Nov 2025, [arxiv](https://arxiv.org/abs/2511.10507)
- MCPVerse: An Expansive, Real-World Benchmark for Agentic Tool Use, Oct 2025, [arxiv](https://arxiv.org/abs/2508.16260v1)
- CookBench: A Long-Horizon Embodied Planning Benchmark for Complex Cooking Scenarios, aug 2025, [arxiv](https://arxiv.org/abs/2508.03232)
- Establishing Best Practices for Building Rigorous Agentic Benchmarks, Jul 2025, [arxiv](https://arxiv.org/abs/2507.02825)
- MCPEval: Automatic MCP-based Deep Evaluation for AI Agent Models, Jul 2025, [arxiv](https://arxiv.org/abs/2507.12806)
- TRAIL: Trace Reasoning and Agentic Issue Localization, May 2025, [arxiv](https://arxiv.org/abs/2505.08638)
- Survey on Evaluation of LLM-based Agents, Mar 2025, [arxiv](https://arxiv.org/abs/2503.16416v1)
- Embodied Agent Interface: Benchmarking LLMs for Embodied Decision Making, Oct 2024, [arxiv](https://arxiv.org/abs/2410.07166)
- [AutoGenBench -- A Tool for Measuring and Evaluating AutoGen Agents from Microsoft](https://microsoft.github.io/autogen/0.2/blog/2024/01/25/AutoGenBench/) see an example how it's used in the evaluation of [Magentic-One: A Generalist Multi-Agent System for Solving Complex Tasks
](https://arxiv.org/abs/2411.04468v1)
- Overcoming the Machine Penalty with Imperfectly Fair AI Agents, Sep 2024, [arxiv](https://arxiv.org/abs/2410.03724)
- LLM4RL: Enhancing Reinforcement Learning with Large Language Models, Aug 2024, [IEEE Explore](https://ieeexplore.ieee.org/document/10667224)
- Put Your Money Where Your Mouth Is: Evaluating Strategic Planning and Execution of LLM Agents in an Auction Arena, Oct 2023, [arxiv](https://arxiv.org/abs/2310.05746)
- Chapter 4 4 LLM-based autonomous agent evaluation in A survey on large language model based autonomous agents, Front. Comput. Sci., 2024, [Front. Comput. Sci., 2024, at Springer](https://link.springer.com/content/pdf/10.1007/s11704-024-40231-1.pdf#page=16.50)
- LLM-Deliberation: Evaluating LLMs with Interactive Multi-Agent Negotiation Games, Sep 2023,[arxiv](https://arxiv.org/abs/2309.17234)
- AgentBench: Evaluating LLMs as Agents, Aug 2023, [arxiv](https://arxiv.org/abs/2308.03688)
- How Far Are We on the Decision-Making of LLMs? Evaluating LLMs' Gaming Ability in Multi-Agent Environments, Mar 2024, [arxiv](https://arxiv.org/abs/2403.11807)
- R-Judge: Benchmarking Safety Risk Awareness for LLM Agents, Jan 2024, [arxiv](https://arxiv.org/abs/2401.10019)
- ProAgent: Building Proactive Cooperative Agents with Large Language Models, Aug 2023, [arxiv](https://arxiv.org/abs/2308.11339)
- Towards A Unified Agent with Foundation Models, Jul 2023, [arxiv](https://arxiv.org/abs/2307.09668)
- RestGPT: Connecting Large Language Models with Real-World RESTful APIs, Jun 2023, [arxiv](https://arxiv.org/abs/2306.06624)
- Large Language Models Are Semi-Parametric Reinforcement Learning Agents, Jun 2023, [arxiv](https://arxiv.org/abs/2306.07929)
- ManiSkill2: A Unified Benchmark for Generalizable Manipulation Skills, Feb 2023, [arxiv](https://arxiv.org/abs/2302.04659)
---
### AGI Evaluation
AGI (Artificial General Intelligence) evaluation refers to the process of assessing whether an AI system possesses or approaches general intelligence—the ability to perform any intellectual task that a human can.
- Abstraction and Reasoning Corpus for Artificial General Intelligence (ARC-AGI-2), Mar 2025, [github](https://github.com/arcprize/ARC-AGI-2) an explanation from [François Chollet on X](https://x.com/fchollet/status/1904265979192086882) [more details ARCPrize announcement](https://arcprize.org/blog/announcing-arc-agi-2-and-arc-prize-2025)
- Evaluating Intelligence via Trial and Error, Feb 2025, [arxiv](https://arxiv.org/abs/2502.18858v2)
- Humanity's Last Exam, Center for Safe AI, Scale AI, Jan 2025 [arxiv](https://arxiv.org/abs/2501.14249)
- Evaluation of OpenAI o1: Opportunities and Challenges of AGI, Sep 2024, [arxiv](https://arxiv.org/abs/2409.18486)
- GAIA: a benchmark for General AI Assistants, Nov 2023, [arxiv](https://arxiv.org/abs/2311.12983), a joint effort by Meta, HuggingFace to design a benchmark measuring AGI assistants [GAIA benchmark](https://huggingface.co/gaia-benchmark)
- Levels of AGI for Operationalizing Progress on the Path to AGI, 2023, [levels of agi](https://www.foreveryscale.com/api/v1/file/36c810a4-eae5-40e4-9160-11e999e3e7c0.pdf)



---
### Long Text Generation
- Suri: Multi-constraint Instruction Following for Long-form Text Generation, Jun 2024, [arxiv](https://arxiv.org/abs/2406.19371)
- LongWriter: Unleashing 10,000+ Word Generation from Long Context LLMs, Aug 2024, [arxiv](https://arxiv.org/abs/2408.07055)
- LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding, Aug 2023, [arxiv](https://arxiv.org/abs/2308.14508)
- HelloBench: Evaluating Long Text Generation Capabilities of Large Language Models, Sep 2024, [arxiv](https://arxiv.org/abs/2409.16191)

---
### Document Understanding
- XL-DocBench: Benchmarking Evidence-Grounded Extra-Long Document Understanding, Jul 2026, [Microsoft Research](https://www.microsoft.com/en-us/research/publication/xl-docbench-benchmarking-evidence-grounded-extra-long-document-understanding/)
- The olmOCR Project: Building Fully Open OCR using VLMs, Jul 2026, [ACL Anthology](https://aclanthology.org/2026.acl-demo.62/)
- From Recognition to Reasoning: Benchmarking and Enhancing MLLMs on Real-World Receipt Document Understanding, Jul 2026, [ACL Anthology](https://aclanthology.org/2026.acl-long.2135/)
- DocSplit: A Comprehensive Benchmark Dataset and Evaluation Approach for Document Packet Recognition and Splitting, Jul 2026, [ACL Anthology](https://aclanthology.org/2026.acl-industry.12/)
- CC-OCR V2: Benchmarking Large Multimodal Models for Literacy in Real-world Document Processing, May 2026, [arxiv](https://arxiv.org/abs/2605.03903)
- ParseBench: A Document Parsing Benchmark for AI Agents, Apr 2026, [arxiv](https://arxiv.org/abs/2604.08538)
- Benchmarking Complex Multimodal Document Processing Pipelines: A Unified Evaluation Framework for Enterprise AI, Apr 2026, [arxiv](https://arxiv.org/abs/2604.26382)
- MDPBench: A Benchmark for Multilingual Document Parsing in Real-World Scenarios, Mar 2026, [arxiv](https://arxiv.org/abs/2603.28130)
- KARL: Knowledge Agents via Reinforcement Learning, Databricks, see 2 KARLBench [databrick techreport](https://www.databricks.com/karl.pdf).
- LongDA: Benchmarking LLM Agents for Long-Document Data Analysis, Jan 2026, [arxiv](https://arxiv.org/abs/2601.02598) Document Understanding
- M-LongDoc: A Benchmark For Multimodal Super-Long Document Understanding And A Retrieval-Aware Tuning Framework, EMNLP 2025 [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.469/)
- BBox DocVQA: A Large Scale Bounding Box Grounded Dataset for Enhancing Reasoning in Document Visual Question Answer, Nov 2025, [arxiv](https://arxiv.org/abs/2511.15090)
- BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent, Aug 2025, [arxiv](https://arxiv.org/abs/2508.06600)
- LongDocURL: a Comprehensive Multimodal Long Document Benchmark Integrating Understanding, Reasoning, and Locatingp ACL 2025 [ACL 2025](https://aclanthology.org/2025.acl-long.57/)
- Benchmarking Retrieval-Augmented Multimodal Generation for Document Question Answering, May 2025, [arxiv](https://arxiv.org/abs/2505.16470)
- FreshStack: Building Realistic Benchmarks for Evaluating Retrieval on Technical Documents, Apr 2025, [arxiv](https://arxiv.org/abs/2504.13128)
- DocBench: A Benchmark for Evaluating LLM-based Document Reading Systems, ACL Workshop 2025, [ACL 2025](https://aclanthology.org/2025.knowledgenlp-1.29/)
- Visual-TableQA: Open-Domain Benchmark for Reasoning over Table Images, Sep 2025, [arxiv](https://arxiv.org/abs/2509.07966)
- Document Haystack: A Long Context Multimodal Image/Document Understanding Vision LLM Benchmark, ICCV Workshop 2025, Amazon AGI team [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025W/MRR%202025/papers/Huybrechts_Document_Haystack_A_Long_Context_Multimodal_ImageDocument_Understanding_Vision_LLM_ICCVW_2025_paper.pdf)
- M3DocVQA: Multi-modal Multi-page Multi-document Understanding, [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025W/Findings/html/Cho_M3DocVQA_Multi-modal_Multi-page_Multi-document_Understanding_ICCVW_2025_paper.html)
- DesignQA: A Multimodal Benchmark for Evaluating Large Language Models’ Understanding of Engineering Documentation, Dec 2024, [ASME 2024](https://asmedigitalcollection.asme.org/computingengineering/article/25/2/021009/1210215/DesignQA-A-Multimodal-Benchmark-for-Evaluating)
- Overview of TREC 2024 Biomedical Generative Retrieval (BioGen) Track, Nov 2024, [arxiv](https://arxiv.org/abs/2411.18069)
- MMLONGBENCH-DOC: Benchmarking Long-context Document Understanding with Visualizations, [neurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ae0e43289bffea0c1fa34633fc608e92-Abstract-Datasets_and_Benchmarks_Track.html)
- M-Longdoc: A Benchmark For Multimodal Super-Long Document Understanding And A Retrieval-Aware Tuning Framework, Nov 2024, [arxiv](https://arxiv.org/abs/2411.06176)
- VRDU: A Benchmark for Visually-rich Document Understanding, KDD 2023 [KDD 2023](https://dl.acm.org/doi/abs/10.1145/3580305.3599929)
- FinanceBench: A New Benchmark for Financial Question Answering, Nov 2023, [arxiv](https://arxiv.org/abs/2311.11944)
- QAMPARI: A Benchmark for Open-domain Questions with Many Answers, Dec 2023, [ACL]()
---
### Graph understanding
-  GPT4Graph: Can Large Language Models Understand Graph Structured Data ? An Empirical Evaluation and Benchmarking, May 2023, [arxiv](https://arxiv.org/abs/2305.15066)
- LLM4DyG: Can Large Language Models Solve Spatial-Temporal Problems on Dynamic Graphs? Oct 2023, [arxiv](https://arxiv.org/abs/2310.17110)
- Talk like a Graph: En Graphs for Large Language Models, Oct 2023, [arxiv](https://arxiv.org/abs/2310.04560)
- Open Graph Benchmark: Datasets for Machine Learning on Graphs, [NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/fb60d411a5c5b72b2e7d3527cfc84fd0-Abstract.html)
- Can Language Models Solve Graph Problems in Natural Language? [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/622afc4edf2824a1b6aaf5afe153fa93-Abstract-Conference.html)
- Evaluating Large Language Models on Graphs: Performance Insights and Comparative Analysis, Aug 2023, [https://arxiv.org/abs/2308.11224]

---
## Reward Models 
- RM-Bench: Benchmarking Reward Models of Language Models with Subtlety and Style, Oct 2024, [arxiv](https://arxiv.org/abs/2410.16184)
- HelpSteer2: Open-source dataset for training top-performing reward models, Aug 2024, [arxiv](https://arxiv.org/abs/2406.08673)
- RewardBench: Evaluating Reward Models for Language Modeling, Mar 2024, [arxiv](https://arxiv.org/abs/2403.13787v1)
- MT-Bench-101: A Fine-Grained Benchmark for Evaluating Large Language Models in Multi-Turn Dialogues Feb 24 [arxiv](https://arxiv.org/abs/2402.14762)

---
### Various unclassified tasks
(TODO as there are more than three papers per class, make a class a separate chapter in this Compendium)
- StructEval: Benchmarking LLMs' Capabilities to Generate Structural Outputs, May 2025 (TMLR 2026), evaluates non-renderable (JSON, YAML, CSV) and renderable (HTML, React, SVG) structured output generation and conversion across 18 formats and 44 task types, [arxiv](https://arxiv.org/abs/2505.20139), [code](https://github.com/TIGER-AI-Lab/StructEval)
- REFINEBENCH: Evaluating Refinement Capability of Language Models with Checklists, KAIST, CMU, NVidia, [NeurIPS 2025](https://openreview.net/pdf?id=Ycred6ETQR)
- BabyBabelLM: A Multilingual Benchmark of Developmentally Plausible Training Data, Oct 2025, [arxiv](https://arxiv.org/abs/2510.10159)
- Butter-Bench: Evaluating LLM Controlled Robots for Practical Intelligence, Oct 2025, [arxiv](https://www.arxiv.org/abs/2510.21860)
- EvoBench: Towards Real-world LLM-Generated Text Detection Benchmarking for Evolving Large Language Models, [ACL 2025](https://aclanthology.org/2025.findings-acl.754/)
- LLM Evaluate: An Industry-Focused Evaluation Tool for Large Language Models, [Coling 2025](https://aclanthology.org/2025.coling-industry.24/)
- Better Benchmarking LLMs for Zero-Shot Dependency Parsing, Feb 2025, [arxiv](https://arxiv.org/abs/2502.20866)
- LongProc: Benchmarking Long-Context Language Models on Long Procedural Generation, Jan 2025, [arxiv](https://arxiv.org/abs/2501.05414)
- Fooling LLM graders into giving better grades through neural activity guided adversarial prompting, Dec 2024, [arxiv](https://www.arxiv.org/abs/2412.15275)
- OmniEvalKit: A Modular, Lightweight Toolbox for Evaluating Large Language Model and its Omni-Extensions, Dec 2024, [arxiv](https://arxiv.org/abs/2412.06693)
- Holmes ⌕ A Benchmark to Assess the Linguistic Competence of Language Models , Dec 2024, [MIT Press Transactions of ACL, 2024](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00718/125534)
- EscapeBench: Pushing Language Models to Think Outside the Box, Dec 2024, [arxiv](https://arxiv.org/abs/2412.13549)
- DesignQA: A Multimodal Benchmark for Evaluating Large Language Models’ Understanding of Engineering Documentation, Dec 2024, [The American Society of Mechanical Engineers](https://asmedigitalcollection.asme.org/computingengineering/article-abstract/25/2/021009/1210215/DesignQA-A-Multimodal-Benchmark-for-Evaluating?redirectedFrom=fulltext)
- Tulu 3: Pushing Frontiers in Open Language Model Post-Training, Nov 2024, [arxiv](https://arxiv.org/abs/2411.15124) see 7.1 Open Language Model Evaluation System (OLMES) and AllenAI Githib rep for [Olmes](http://github.com/allenai/olmes)
- CLAVE: An Adaptive Framework for Evaluating Values of LLM Generated Responses, [NeuIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6c1d2496c04d1ef648d58684b699643f-Abstract-Datasets_and_Benchmarks_Track.html)
- Embodied Agent Interface: Benchmarking LLMs for Embodied Decision Making, Oct 2024, [arxiv](https://arxiv.org/abs/2410.07166)
- Benchmarking Vision, Language, & Action Models on Robotic Learning Tasks, Nov 2024, [arxiv](https://arxiv.org/abs/2411.05821)
- BENCHAGENTS: Automated Benchmark Creation with Agent Interaction, Oct 2024, [arxiv](https://arxiv.org/abs/2410.22584)
- To the Globe (TTG): Towards Language-Driven Guaranteed Travel Planning, Meta AI, Oct 2024, [arxiv](https://arxiv.org/abs/2410.16456) evaluation for tasks of travel planning
- Assessing the Performance of Human-Capable LLMs -- Are LLMs Coming for Your Job?, Oct 2024, [arxiv](https://arxiv.org/abs/2410.16285),  SelfScore, a novel benchmark designed to assess the performance of automated Large Language Model (LLM) agents on help desk and professional consultation task
- Should We Really Edit Language Models? On the Evaluation of Edited Language Models, Oct 2024, [arxiv](https://arxiv.org/abs/2410.18785)
- DyKnow: Dynamically Verifying Time-Sensitive Factual Knowledge in LLMs, EMNLP 2024, Oct 2024, [arxiv](https://arxiv.org/abs/2404.08700), [Repository for DyKnow](https://github.com/sislab-unitn/DyKnow)
- From Crowdsourced Data to High-Quality Benchmarks: Arena-Hard and BenchBuilder Pipeline, UC Berkeley, Jun 2024, [arxiv](https://arxiv.org/abs/2406.11939) [github repo](https://github.com/lmarena/arena-hard-auto)   ArenaHard benchmark
- OLMES: A Standard for Language Model Evaluations, Jun 2024, [arxiv](https://arxiv.org/abs/2406.08446)
- Evaluating Superhuman Models with Consistency Checks, Apr 2024, [IEEE](https://ieeexplore.ieee.org/abstract/document/10516635)
- Jeopardy dataset at HuggingFace, [huggingface](https://huggingface.co/datasets/jeopardy-datasets/jeopardy)
- A framework for few-shot language model evaluation, Zenodo, Jul 2024, [Zenodo](https://zenodo.org/records/5371629)
- ORAN-Bench-13K: An Open Source Benchmark for Assessing LLMs in Open Radio Access Networks, Jul 2024 [arxiv](https://arxiv.org/abs/2407.06245)
- AGIEval: A Human-Centric Benchmark for Evaluating Foundation Models, Aug 2023, [arxiv](https://arxiv.org/abs/2304.06364)
- Evaluation of Response Generation Models: Shouldn’t It Be Shareable and Replicable?, Dec 2022, [Proceedings of the 2nd Workshop on Natural Language Generation, Evaluation, and Metrics (GEM)](https://aclanthology.org/2022.gem-1.12/) [Github repository for Human Evaluation Protocol](https://github.com/sislab-unitn/Human-Evaluation-Protocol)
- From Babbling to Fluency: Evaluating the Evolution of Language Models in Terms of Human Language Acquisition, Oct 2024, [arxiv](https://arxiv.org/abs/2410.13259)
- DARG: Dynamic Evaluation of Large Language Models via Adaptive Reasoning Graph, June 2024, [arxiv](https://arxiv.org/abs/2406.17271)
- RM-Bench: Benchmarking Reward Models of Language Models with Subtlety and Style, Oct 2024, [arxiv](https://arxiv.org/abs/2410.16184)
- Table Meets LLM: Can Large Language Models Understand Structured Table Data? A Benchmark and Empirical Study Mar 24, WSDM 24, [ms blog](https://www.microsoft.com/en-us/research/publication/table-meets-llm-can-large-language-models-understand-structured-table-data-a-benchmark-and-empirical-study/)
- How Much are Large Language Models Contaminated? A Comprehensive Survey and the LLMSanitize Library, Nanyang Technological University, Mar 2024, [arxiv](https://arxiv.org/abs/2404.00699)
- ReCaLL: Membership Inference via Relative Conditional Log-Likelihoods, Duke University, EMNLP 2024, [ACL Anthology](https://aclanthology.org/2024.emnlp-main.493/) [arxiv](https://arxiv.org/abs/2406.15968) [Code](https://github.com/ruoyuxie/recall)
-  LLM Comparative Assessment: Zero-shot NLG Evaluation through Pairwise Comparisons using Large Language Models, jul 2023 [arxiv](https://arxiv.org/abs/2307.07889v3)
- OpenEQA: From word models to world models, Meta, Apr 2024, Understanding physical spaces by Models,  [Meta AI blog](https://ai.meta.com/blog/openeqa-embodied-question-answering-robotics-ar-glasses/)
- Is Your LLM Outdated? Benchmarking LLMs & Alignment Algorithms for Time-Sensitive Knowledge. Apr 2024, [arxiv](https://arxiv.org/abs/2404.08700)
- ELITR-Bench: A Meeting Assistant Benchmark for Long-Context Language Models, Apr 2024, [arxiv](https://arxiv.org/pdf/2403.20262.pdf)
- LongEmbed: Extending Embedding Models for Long Context Retrieval, Apr 2024, [arxiv](https://arxiv.org/abs/2404.12096), benchmark for long context tasks, [repository for LongEmbed](https://github.com/dwzhu-pku/LongEmbed)
- LoTa-Bench: Benchmarking Language-oriented Task Planners for Embodied Agents, Feb 2024, [arxiv](https://arxiv.org/abs/2402.08178)
- Benchmarking and Building Long-Context Retrieval Models with LoCo and M2-BERT, Feb 2024, [arxiv](https://arxiv.org/abs/2402.07440), LoCoV1 benchmark for long context LLM,
- A User-Centric Benchmark for Evaluating Large Language Models, Apr 2024, [arxiv](https://arxiv.org/abs/2404.13940), [data of user centric benchmark at github](https://github.com/Alice1998/URS)
- Evaluating Quantized Large Language Models, Tsinghua University etc, International Conference on Machine Learning, PMLR 2024, [arxiv](https://arxiv.org/abs/2402.18158)
- RACE: Large-scale ReAding Comprehension Dataset From Examinations, 2017, [arxiv](https://arxiv.org/abs/1704.04683) [RACE dataset at CMU](https://www.cs.cmu.edu/~glai1/data/race/)
- CrowS-Pairs: A Challenge Dataset for Measuring Social Biases in Masked Language Models, 2020, [arxiv](https://arxiv.org/abs/2010.00133) [CrowS-Pairs dataset](https://github.com/nyu-mll/crows-pairs)
- DROP: A Reading Comprehension Benchmark Requiring Discrete Reasoning Over Paragraphs, Jun 2019, [ACL](https://aclanthology.org/N19-1246/) [data](https://allenai.org/data/drop)
- RewardBench: Evaluating Reward Models for Language Modeling, Mar 2024, [arxiv](https://arxiv.org/abs/2403.13787v1)
- Toward informal language processing: Knowledge of slang in large language models, EMNLP 2023, [amazon science](https://www.amazon.science/publications/invite-a-testbed-of-automatically-generated-invalid-questions-to-evaluate-large-language-models-for-hallucinations)
- FOFO: A Benchmark to Evaluate LLMs' Format-Following Capability, Feb 2024, [arxiv](https://arxiv.org/abs/2402.18667)
- Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs, 05 2024,Bird, a big benchmark for large-scale database grounded in text-to-SQL tasks, containing 12,751 pairs of text-to-SQL data and 95 databases with a total size of 33.4 GB, spanning 37 professional domain [arxiv](https://arxiv.org/abs/2305.03111) [data and leaderboard](https://bird-bench.github.io/)
- MuSiQue: Multihop Questions via Single-hop Question Composition, Aug 2021, [arxiv](https://arxiv.org/abs/2108.00573)
- Evaluating Copyright Takedown Methods for Language Models, June 2024, [arxiv](https://arxiv.org/abs/2406.18664)
---
## LLM Systems
### Agentic systems
- Efficient Benchmarking in Production: A Study of an Evolving LLM Agent, Sep 2026, [arxiv](https://arxiv.org/abs/2609.21267)
- Policy Loopholes in Agent Evaluation: When Policy Ambiguity Masquerades as Agent Error, Sep 2026, [arxiv](https://arxiv.org/abs/2609.14400)
- Harbor Adapters and Harbor-Index: Infrastructure and a Curated Meta-Dataset for Large-Scale Agentic Evaluation, Sep 2026, [arxiv](https://arxiv.org/abs/2609.04298)
- EarlyEval: Cheaper Agent Evaluation via Early Outcome Prediction, Sep 2026, [arxiv](https://arxiv.org/abs/2609.02783)
- Benchmarking LLM Judges for Mobile Agent Evaluation, Aug 2026, [arxiv](https://arxiv.org/abs/2608.11434)
- AgentSLABench: Evaluating and Benchmarking Agentic Systems Under Resource Constraints, Aug 2026, [arxiv](https://arxiv.org/abs/2608.00805)
- The Hidden Footprint: Making Storage a First-Class Metric for LLM Agent Evaluation, Jul 2026, [arxiv](https://arxiv.org/abs/2607.11149)
- HAS-Bench: Evaluating LLM-Based Human-Agent Systems under Configurable Human Participation, Jul 2026, [arxiv](https://arxiv.org/abs/2607.04329)
- SWE-Milestone: Evaluating AI Agents on Continuous Software Evolution, Jul 2026, [arxiv](https://arxiv.org/abs/2603.13428)
- PerspectiveGap: A Benchmark for Multi-Agent Orchestration Prompting, Jun 2026, [arxiv](https://arxiv.org/abs/2606.08878) [leaderboard](https://huggingface.co/spaces/sun1245/PerspectiveGap-Leaderboard)
- Act As a Real Researcher: A Suite of Benchmarks Evaluating Frontier LLMs and Agentic Harnesses in Research Lifecycle, Jun 2026, [arxiv](https://arxiv.org/abs/2606.07462)
- What Twelve LLM Agent Benchmark Papers Disclose About Themselves: A Pilot Audit and an Open Scoring Schema, May 2026, [arxiv](https://arxiv.org/abs/2605.21404)
- General Agent Evaluation, Feb 2026, [arxiv](https://arxiv.org/abs/2602.22953)
### RAG Evaluation
and knowledge assistant and information seeking LLM based systems, 
- Evaluating Retrieval Augmented Generation: A Comprehensive Review of Evaluation Dimensions, Question Types, and Application, Jun 2026, [Springer](https://link.springer.com/article/10.1007/s42979-026-05134-x)
- XRAG: Examining the Core — Benchmarking Foundational Components in Advanced Retrieval-Augmented Generation, Jun 2026, [IEEE](https://ieeexplore.ieee.org/document/11629265/)
- AgenticRAGTracer: A Hop-Aware Benchmark for Diagnosing Multi-Step Retrieval Reasoning in Agentic RAG, Jul 2026, [ACL Anthology](https://aclanthology.org/2026.findings-acl.66/)
- Trustworthiness in Retrieval-Augmented Generation Systems: A Survey, May 2026, [arxiv](https://arxiv.org/abs/2409.10102)
- URAG: A Benchmark for Uncertainty Quantification in Retrieval-Augmented Large Language Models, Mar 2026, [arxiv](https://arxiv.org/abs/2603.19281)
- CoFaithfulQA: A benchmark introduced in ParamMute that tests whether RAG answers follow retrieved evidence when it conflicts with the model's parametric knowledge, Dec 2025, [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/90d1e515d74686ad148b469a3cecbbaa-Abstract-Conference.html) [dataset](https://huggingface.co/datasets/chengpingan/CoFaithfulQA)
- RAG-IGBench: Innovative Evaluation for RAG-based Interleaved Generation in Open-domain Question Answering, [NeurIPS 2025](https://openreview.net/pdf?id=GGMQ3gYhzh)
- Evaluating Large Language Models for Cross-Lingual Retrieval, Sep 2025, [arxiv](https://arxiv.org/abs/2509.14749)
- A Comprehensive Evaluation of Embedding Models and LLMs for IR and QA Across English and Italian, May 2025, [ Advances in Natural Language Processing and Text Mining May 2025](https://www.mdpi.com/2504-2289/9/5/141)
- RankArena: A Unified Platform for Evaluating Retrieval, Reranking and RAG with Human and LLM Feedback, Aug 2025, [arxiv](https://arxiv.org/abs/2508.05512)
- RAGtifier: Evaluating RAG Generation Approaches of State-of-the-Art RAG Systems for the SIGIR LiveRAG Competition, Jun 2025, [arxiv](https://www.arxiv.org/abs/2506.14412)
- Mind2Web 2: Evaluating Agentic Search with Agent-as-a-Judge, Jun 2025, [arxiv](https://arxiv.org/abs/2506.21506)
- MTRAG: A Multi-Turn Conversational Benchmark for Evaluating Retrieval-Augmented Generation Systems, Jan 2025, [arxiv](https://arxiv.org/abs/2501.03468)
- RAD-Bench: Evaluating Large Language Models Capabilities in Retrieval Augmented Dialogues, Sep 2024, [arrxiv](https://arxiv.org/abs/2409.12558)
- TREC iKAT 2023: A Test Collection for Evaluating Conversational and Interactive Knowledge Assistants, [SIGIR 2024](https://dl.acm.org/doi/abs/10.1145/3626772.3657860)
- Google Frames Dataset for evaluation of RAG systems, Sep 2024, [arxiv paper: Fact, Fetch, and Reason: A Unified Evaluation of Retrieval-Augmented Generation
- Search Engines in an AI Era: The False Promise of Factual and Verifiable Source-Cited Responses, Oct 2024, Salesforce, [arxiv](https://arxiv.org/abs/2410.22349) [Answer Engine (RAG) Evaluation Repository](https://github.com/SalesforceAIResearch/answer-engine-eval)
](https://arxiv.org/abs/2409.12941) [Hugging Face, dataset](https://huggingface.co/datasets/google/frames-benchmark)
- MultiHop-RAG: Benchmarking Retrieval-Augmented Generation for Multi-Hop Queries, Jan 2024, [arxiv](https://arxiv.org/abs/2401.15391)
- FaithDial: A Faithful Benchmark for Information-Seeking Dialogue , Dec 2022, [MIT Press](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00529/114373/FaithDial-A-Faithful-Benchmark-for-Information)
- Open-Retrieval Conversational Question Answering, [SIGIR 2020](https://dl.acm.org/doi/abs/10.1145/3397271.3401110)
- RAGAS: Automated Evaluation of Retrieval Augmented Generation Jul 23, [arxiv](https://arxiv.org/abs/2309.15217)
- ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems Nov 23, [arxiv](https://arxiv.org/abs/2311.09476)
- Evaluating Retrieval Quality in Retrieval-Augmented Generation, Apr 2024, [arxiv](https://arxiv.org/abs/2404.13781)
- IRSC: A Zero-shot Evaluation Benchmark for Information Retrieval through Semantic Comprehension in Retrieval-Augmented Generation Scenarios, Sep 2024, [arxiv](https://arxiv.org/abs/2409.15763)
### Evaluation Deep Research
- Mr.LHDR: A Benchmark for Multimodal Real-World Long-Horizon Deep Research Agents, Sep 2026, [arxiv](https://arxiv.org/abs/2609.11318)
- DREAM: Deep Research Evaluation with Agentic Metrics, Jul 2026, [arxiv](https://aclanthology.org/2026.acl-long.448/)
- DR3-Eval: Towards Realistic and Reproducible Deep Research Evaluation, Apr 2026, [arxiv](https://arxiv.org/abs/2604.14683)
- MiroEval: Benchmarking Multimodal Deep Research Agents in Process and Outcome, Mar 2026, [arxiv](https://arxiv.org/abs/2603.28407)
- Deep Research, Shallow Evaluation: A Case Study in Meta-Evaluation for Long-Form QA Benchmarks, Mar 2026, [arxiv](https://arxiv.org/abs/2603.06942)
- DeepFact: Co-Evolving Benchmarks and Agents for Deep Research Factuality, Mar 2026, [arxiv](https://arxiv.org/abs/2603.05912)
- DeepResearch-9K: A Challenging Benchmark Dataset of Deep-Research Agent, Mar 2026, [arxiv](https://arxiv.org/abs/2603.01152)
- Deep Research Arena: The First Exam of LLMs’ Research Abilities via Seminar-Grounded Tasks, Mar 2026, [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/40620)
- DeepResearchEval: An Automated Framework for Deep Research Task Construction and Agentic Evaluation, Jan 2026, [arxiv](https://arxiv.org/abs/2601.09688)
- InnovatorBench: Evaluating Agents’ Ability to Conduct Innovative LLM Research, Oct 2025 [arxiv](https://arxiv.org/abs/2510.27598)
- Deep Research Agents: Major Breakthrough or Incremental Progress for Medical AI?, Mar 2026, [JMIR](https://www.jmir.org/2026/1/e88195)
- DeepScholar-Bench: A Live Benchmark and Automated Evaluation for Generative Research Synthesis, Aug 2025, [arxiv](https://arxiv.org/abs/2508.20033)
- BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent, Aug 2025, [arxiv](https://arxiv.org/abs/2508.06600)
- DeepResearch Bench: A Comprehensive Benchmark for Deep Research Agents, Jun 2025, [arxiv](https://arxiv.org/abs/2506.11763)
- DeepResearchGym: A Free, Transparent, and Reproducible Evaluation Sandbox for Deep Research, May 2025, [arxiv](https://arxiv.org/abs/2505.19253)
- AstaBench (from AllenAI), [Benchmark at Guthub](https://github.com/allenai/asta-bench)
- FieldWorkArena: Agentic AI Benchmark for Real Field Work Tasks, May 2025, [arxiv](https://arxiv.org/abs/2505.19662)
- GAIA: a benchmark for General AI Assistants, Nov 2023, [arxiv](https://arxiv.org/abs/2311.12983)
### Evaluation Agentic Search
- BrowseComp-Plus: A Fair and Disentangled Evaluation Benchmark for Deep Search Agents, Jul 2026, [ACL Anthology](https://aclanthology.org/2026.acl-long.1023/)
- Rethinking Reasoning-Intensive Retrieval: Evaluating and Advancing Retrievers in Agentic Search Systems, Jul 2026, [ACL Anthology](https://aclanthology.org/2026.acl-long.1705/)
- DeepResearch Bench II: Diagnosing Deep Research Agents via Rubrics from Expert Reports, Feb 2026, [Agent Research Lab](https://agentresearchlab.com/benchmarks/deepresearch-bench-ii/)
- Characterizing Deep Research: A Benchmark and Formal Definition, Apr 2026, [ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/114e1dc345fe31b8b9b0c6f7b55a0644-Abstract-Conference.html)
- DRBench: A Realistic Benchmark for Enterprise Deep Research, Apr 2026, [ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0ba520d93c3df592c83a611961314c98-Abstract-Conference.html)
- Agentic Search: Benchmark 8 Search APIs for Agents, May 2026, [AI Multiple](https://aimultiple.com/agentic-search)
- DeepSearchQA Benchmark, Feb 2026, [GitHub](https://github.com/Parcha-ai/benchmarks/tree/main/deepsearchqa)
- WideSearch: Benchmarking Agentic Broad Info-Seeking, Aug 2025, [arxiv](https://arxiv.org/abs/2508.07999)
- BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent, Aug 2025, [arxiv](https://arxiv.org/abs/2508.06600)
- Mind2Web 2: Evaluating Agentic Search with Agent-as-a-Judge, Jun 2025, [arxiv](https://arxiv.org/abs/2506.21506)
- Agent-X: Evaluating Deep Multimodal Reasoning in Vision-Centric Agentic Tasks, May 2025, [arxiv](https://arxiv.org/abs/2505.24876)
- InfoDeepDeek [emergntmind](https://www.emergentmind.com/papers/2505.15872)
- WebArena: A Realistic Web Environment for Building Autonomous Agents, Apr 2024, [arxiv](https://arxiv.org/abs/2307.13854)
- AgentBoard: An Analytical Evaluation Board of Multi-turn LLM Agents, Dec 2024, [arxiv]( https://arxiv.org/abs/2401.13178)
### Evaluation Reasoning and RAG
- R2MED: A Benchmark for Reasoning-Driven Medical Retrieval, May 2025, [arxiv](https://arxiv.org/abs/2505.14558)
- GraphRAG-Bench: Challenging Domain-Specific Reasoning for Evaluating Graph Retrieval-Augmented Generation, Jun 2025, [arxiv](https://arxiv.org/abs/2506.02404)
- MR2-BENCH: GOING BEYOND MATCHING TO REA-SONING IN MULTIMODAL RETRIEVAL, Sep 2025, [arxiv](https://www.arxiv.org/pdf/2509.26378)
- BRIGHT: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval, Jul 2024, [arxiv](https://arxiv.org/abs/2407.12883)  
---
### Conversational systems
And Dialog systems [search](https://github.com/alopatenko/LLMEvaluation/wiki/Gen-AI,-Search-and-Recommender-Engines)
- REFINEBENCH: Evaluating Refinement Capability of Language Models with Checklists, KAIST, CMU, NVidia, [NeurIPS 2025](https://openreview.net/pdf?id=Ycred6ETQ)
- A survey on chatbots and large language models: Testing and evaluation techniques, Jan 2025, [Natural Language Processing Journal Mar 2025](https://www.sciencedirect.com/science/article/pii/S2949719125000044)
- How Well Can Large Language Models Reflect? A Human Evaluation of LLM-generated Reflections for Motivational Interviewing Dialogues, Jan 2025, [Proceedings of the 31st International Conference on Computational Linguistics COLING](https://aclanthology.org/2025.coling-main.135/) 
- Benchmark for general-purpose AI chat model, December 2024, AILuminate from ML Commons, [mlcommons website](https://ailuminate.mlcommons.org/benchmarks/)
- Comparative Analysis of Finetuning Strategies and Automated Evaluation Metrics for Large Language Models in Customer Service Chatbots, Aug 2024, [preprint](https://www.researchsquare.com/article/rs-4895456/v1)
- Introducing v0.5 of the AI Safety Benchmark from MLCommons, Apr 2024, [arxiv](https://arxiv.org/abs/2404.12241)
- Foundation metrics for evaluating effectiveness of healthcare conversations powered by generative AI Feb 24, [Nature](https://www.nature.com/articles/s41746-024-01074-z.epdf)
- CausalScore: An Automatic Reference-Free Metric for Assessing Response Relevance in Open-Domain Dialogue Systems, Jun 2024, [arxiv](https://arxiv.org/abs/2406.17300)
- Simulated user feedback for the LLM production, [TDS](https://towardsdatascience.com/how-to-make-the-most-out-of-llm-production-data-simulated-user-feedback-843c444febc7)
- How Well Can LLMs Negotiate? NEGOTIATIONARENA Platform and Analysis Feb 2024 [arxiv](https://arxiv.org/abs/2402.05863)
- Rethinking the Evaluation of Dialogue Systems: Effects of User Feedback on Crowdworkers and LLMs, Apr 2024, [arxiv](https://arxiv.org/abs/2404.12994)
- A Two-dimensional Zero-shot Dialogue State Tracking Evaluation Method using GPT-4, Jun 2024, [arxiv](https://arxiv.org/abs/2406.11651)
  
---
### Copilots
- Tutor CoPilot: A Human-AI Approach for Scaling Real-Time Expertise, Stanford, Oct 2024, [arxiv](https://arxiv.org/abs/2410.03017)
- From Interaction to Impact: Towards Safer AI Agents Through Understanding and Evaluating UI Operation Impacts, University of Washington , Apple, Oct 2024, [arxiv](https://arxiv.org/abs/2410.09006)
- Copilot Evaluation Harness: Evaluating LLM-Guided Software Programming Feb 24 [arxiv](https://arxiv.org/abs/2402.14261)
- ELITR-Bench: A Meeting Assistant Benchmark for Long-Context Language Models, Apr 2024, [arxiv](https://arxiv.org/pdf/2403.20262.pdf)
  
---
### Search and Recommendation Engines
- When the First Choice Stays the Same: A Paired Reranking Study on 90 Synthetic Customer Accounts, Dec 2026, Workgrade Benchmarks by Utlyze, [technical report](https://workgrade.org/datasets/note-reranking/workgrade-note-study.pdf), [data and results](https://workgrade.org/datasets/note-reranking/#study)
- Q2D-Web: Evaluating First-Stage Retrievers at Scale, Sep 2026, Perplexity, [blog post](https://www.perplexity.ai/hub/blog/q2d-web)
- WildSEEK: Evaluating Language Models for Information-Seeking, Aug 2026, Stanford, IT University of Copenhagen etc [arxiv](https://arxiv.org/abs/2608.30683)
- As It Was: Aligning LLM Search Evaluation with Historical User Preferences, SIGIR 2026, Jul 2026, [arxiv](https://arxiv.org/abs/2607.01040)
- BrowseComp-Plus: A Fair and Disentangled Evaluation Benchmark for Deep Search Agents, Jul 2026, [ACL 2026](https://aclanthology.org/2026.acl-long.1023/)
- Rethinking Reasoning-Intensive Retrieval: Evaluating and Advancing Retrievers in Agentic Search Systems, Jul 2026, [ACL 2026](https://aclanthology.org/2026.acl-long.1705/)
- AgentSearchBench: A Benchmark for AI Agent Search in the Wild, Apr 2026, [arxiv](https://arxiv.org/abs/2604.22436v1)
- Agentic Search in the Wild: Intents and Trajectory Dynamics from 14M+ Real Search Requests, [SIGIR 2026](https://researchportal.ulisboa.pt/en/publications/agentic-search-in-the-wild-intents-and-trajectory-dynamics-from-1/)
- WideSearch: Benchmarking Agentic Broad Info-Seeking, project page, Apr 2026, [project page at github](https://widesearch-seed.github.io/) [arxiv](https://arxiv.org/abs/2508.07999)
- Evaluating the Search Agent in a Parallel World, Mar 2026, [arxiv](https://arxiv.org/abs/2603.04751)
- DRBench: A Realistic Benchmark for Enterprise Deep Research, ICLR 2026, [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0ba520d93c3df592c83a611961314c98-Abstract-Conference.html)
- SGR-Bench: Benchmarking Search Agents on State-Gated Retrieval, May 2026, [arxiv](https://arxiv.org/abs/2605.22219?)
- Cited but Not Verified: Parsing and Evaluating Source Attribution in LLM Deep Research Agents, May 2026, source verification, [arxiv](https://arxiv.org/abs/2605.06635?)
- AgentIR: Reasoning-Aware Retrieval for Deep Research Agents, Mar 2026, [arxiv](https://arxiv.org/abs/2603.04384?)
- SAGE: Benchmarking and Improving Retrieval for Deep Research Agents, Feb 2026, [arxiv](https://arxiv.org/abs/2602.05975v1)
- ConsintBench: Evaluating Language Models on Real-World Consumer Intent Understanding, Oct 2025, [arxiv](https://arxiv.org/abs/2510.13499)
- Investigating Users' Search Behavior and Outcome with ChatGPT in Learning-oriented Search Tasks, SIGIR-AP 2024, [ACM](https://dl.acm.org/doi/abs/10.1145/3673791.3698406)
- Is ChatGPT Fair for Recommendation? Evaluating Fairness in Large Language Model Recommendation,[RecSys 2023](https://dl.acm.org/doi/abs/10.1145/3604915.3608860)
- Is ChatGPT a Good Recommender? A Preliminary Study Apr 2023 [arxiv](https://arxiv.org/abs/2304.10149)
- IRSC: A Zero-shot Evaluation Benchmark for Information Retrieval through Semantic Comprehension in Retrieval-Augmented Generation Scenarios, Sep 2024, [arxiv](https://arxiv.org/abs/2409.15763)
- LLMRec: Benchmarking Large Language Models on Recommendation Task, Aug 2023, [arxiv](https://arxiv.org/abs/2308.12241)
- OpenP5: Benchmarking Foundation Models for Recommendation, Jun 2023, [researchgate](https://www.researchgate.net/publication/371727972_OpenP5_Benchmarking_Foundation_Models_for_Recommendation)
- Marqo embedding benchmark for eCommerce [at Huggingface](https://huggingface.co/spaces/Marqo/Ecommerce-Embedding-Benchmarks), text to image and category to image tasks 
- LaMP: When Large Language Models Meet Personalization, Apr 2023,  [arxiv](https://arxiv.org/abs/2304.11406)
- Search Engines in an AI Era: The False Promise of Factual and Verifiable Source-Cited Responses, Oct 2024, Salesforce, [arxiv](https://arxiv.org/abs/2410.22349) [Answer Engine (RAG) Evaluation Repository](https://github.com/SalesforceAIResearch/answer-engine-eval)
- BIRCO: A Benchmark of Information Retrieval Tasks with Complex Objectives, Feb 2024, [arxiv](https://arxiv.org/abs/2402.14151)
- Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents, Apr 2023, [arxiv](https://arxiv.org/abs/2304.09542)
-  BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models, Oct 2021, [arxiv](https://arxiv.org/abs/2104.08663)
-  BENCHMARK : LoTTE,  Long-Tail Topic-stratified Evaluation for IR that features 12 domain-specific search tests, spanning StackExchange communities and using queries from GooAQ, [ColBERT repository wth the benchmark data](https://github.com/stanford-futuredata/ColBERT)
- LongEmbed: Extending Embedding Models for Long Context Retrieval, Apr 2024, [arxiv](https://arxiv.org/abs/2404.12096), benchmark for long context tasks, [repository for LongEmbed](https://github.com/dwzhu-pku/LongEmbed)
- Benchmarking and Building Long-Context Retrieval Models with LoCo and M2-BERT, Feb 2024, [arxiv](https://arxiv.org/abs/2402.07440), LoCoV1 benchmark for long context LLM,
-  STARK: Benchmarking LLM Retrieval on Textual and Relational Knowledge Bases, Apr 2024, [arxiv](https://arxiv.org/abs/2404.13207) [code github](https://github.com/snap-stanford/stark)
-  Constitutional AI: Harmlessness from AI Feedback, Sep 2022 [arxiv](https://arxiv.org/abs/2212.08073) (See Appendix B Identifying and Classifying Harmful Conversations, other parts)
- 
---
### Task Utility
- Towards Effective GenAI Multi-Agent Collaboration: Design and Evaluation for Enterprise Applications, Dec 2024, [arxiv](https://arxiv.org/abs/2412.05449)
- Assessing and Verifying Task Utility in LLM-Powered Applications, May 2024, [arxiv](https://arxiv.org/abs/2405.02178)
- Towards better Human-Agent Alignment: Assessing Task Utility in LLM-Powered Applications, Feb 2024, [arxiv](https://arxiv.org/abs/2402.09015)
  
---
## Verticals
### Healthcare and medicine
- MedHELM: Holistic Evaluation of Large Language Models for Medical Tasks, May 2025, [arxiv](https://arxiv.org/abs/2505.23802) published in Nature
- A systematic review of large language model (LLM) evaluations in clinical medicine, Mar 2025, [BMC Medical Informatics and Decision Making ](https://link.springer.com/article/10.1186/s12911-025-02954-4)
- Medical Large Language Model Benchmarks Should Prioritize Construct Validity, Mar 2025, [arxiv](https://arxiv.org/abs/2503.10694)
- A systematic review of large language model (LLM) evaluations in clinical medicine, Mar 2025, [BMC Medical Informatics and Decision Making](https://link.springer.com/article/10.1186/s12911-025-02954-4)
- MedSafetyBench: Evaluating and Improving the Medical Safety of Large Language Models, Dec 2024, [openreview](https://openreview.net/pdf?id=cFyagd2Yh4) [arxiv](https://arxiv.org/abs/2403.03744) [benchmark code and data at github](https://github.com/AI4LIFE-GROUP/med-safety-bench)
- Evaluation of LLMs accuracy and consistency in the registered dietitian exam through prompt engineering and knowledge retrieval, Nature, Jan 2025, [Scientific reporta Nature](https://www.nature.com/articles/s41598-024-85003-w)
- Medical large language models are vulnerable to data-poisoning attacks, Jan 2025, [Nature Medicine](https://www.nature.com/articles/s41591-024-03445-1)
- A dataset and benchmark for hospital course summarization with adapted large language models, Dec 2024, [Journal of the American Medical Informatics Association](https://academic.oup.com/jamia/advance-article-abstract/doi/10.1093/jamia/ocae312/7934937?redirectedFrom=fulltext)
- MedQA-CS: Benchmarking Large Language Models Clinical Skills Using an AI-SCE Framework, Oct 2024, [arxiv](https://arxiv.org/abs/2410.01553)
- A framework for human evaluation of large language models in healthcare derived from literature review, September 2024, [Nature Digital Medicine](https://www.nature.com/articles/s41746-024-01258-7) 
- Evaluation and mitigation of cognitive biases in medical language models, Oct 2024 [Nature](https://www.nature.com/articles/s41746-024-01283-6)
- A Preliminary Study of o1 in Medicine: Are We Closer to an AI Doctor?, Sep 2024, [arxiv](https://arxiv.org/abs/2409.15277) 
- Foundation metrics for evaluating effectiveness of healthcare conversations powered by generative AI Feb 24, [Nature](https://www.nature.com/articles/s41746-024-01074-z.epdf)
- Evaluation and mitigation of the limitations of large language models in clinical decision-making, July 2024, [Nature Medicine](https://www.nature.com/articles/s41591-024-03097-1)
- Evaluating Generative AI Responses to Real-world Drug-Related Questions, June 2024, [Psychiatry Research](https://www.sciencedirect.com/science/article/abs/pii/S0165178124003433)
- MedExQA: Medical Question Answering Benchmark with Multiple Explanations, Jun 2024, [arxiv](https://arxiv.org/abs/2406.06331)
- GPT versus Resident Physicians — A Benchmark Based on Official Board Scores, Apr 2024, [source](https://ai.nejm.org/doi/full/10.1056/AIdbp2300192) [benchmark dataset at github](https://jonathansomer.github.io/nejm-medical-board-exams-qa-benchmark/) for NEJM Medical Board Residency Exams Question Answering Benchmark, or NEJMQA
- Clinical Insights: A Comprehensive Review of Language Models in Medicine, Aug 2024, [arxiv](https://arxiv.org/abs/2408.11735) See table 2 for evaluation
- Health-LLM: Large Language Models for Health Prediction via Wearable Sensor Data Jan 2024 [arxiv](https://arxiv.org/abs/2401.06866)
- Evaluating LLM -- Generated Multimodal Diagnosis from Medical Images and Symptom Analysis, Jan 2024, [arxiv](https://arxiv.org/abs/2402.01730)
- A Comprehensive Survey on Evaluating Large Language Model Applications in the Medical Industry, May 2024, [arxiv](https://arxiv.org/abs/2404.15777)
- Evaluating large language models in medical applications: a survey, May 2024, [arxiv](https://arxiv.org/abs/2405.07468)
- Holistic Evaluation of GPT-4V for Biomedical Imaging, Nov 2023, 205 pages report, [arxiv](https://arxiv.org/abs/2312.05256)
- MedMCQA: A Large-scale Multi-Subject Multi-Choice Dataset for Medical domain Question Answering, 2022, [PMLR](https://proceedings.mlr.press/v174/pal22a.html)
- What Disease does this Patient Have? A Large-scale Open Domain Question Answering Dataset from Medical Exams, MedQA benchmark, Sep 2020, [arxiv](https://arxiv.org/abs/2009.13081)
- PubMedQA: A Dataset for Biomedical Research Question Answering, 2019, [acl](https://aclanthology.org/D19-1259/)
- [Open Medical LLM Leaderboard from HF](https://huggingface.co/blog/leaderboard-medicalllm) [Explanation](https://huggingface.co/blog/leaderboard-medicalllm)
- Evaluating Large Language Models on a Highly-specialized Topic, Radiation Oncology Physics, Apr 2023, [arxiv](https://arxiv.org/abs/2304.01938)
- Assessing the Accuracy of Responses by the Language Model ChatGPT to Questions Regarding Bariatric Surgery, Apr 2023, [pub med](https://pubmed.ncbi.nlm.nih.gov/37106269/)
- Can LLMs like GPT-4 outperform traditional AI tools in dementia diagnosis? Maybe, but not today, Jun 2023, [arxiv](https://arxiv.org/abs/2306.01499)
- Evaluating the use of large language model in identifying top research questions in gastroenterology, Mar 2023, [nature](https://www.nature.com/articles/s41598-023-31412-2)
- Evaluating AI systems under uncertain ground truth: a case study in dermatology, Jul 2023, [arxiv](https://arxiv.org/abs/2307.02191)
- MedDialog: Two Large-scale Medical Dialogue Datasets, Apr 2020, [arxiv](https://arxiv.org/abs/2004.03329)
- An overview of the BIOASQ large-scale biomedical semantic indexing and question answering competition, 2015, [article html](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/s12859-015-0564-6)
- DrugBank 5.0: a major update to the DrugBank database for 2018, 2018, [paper html](https://academic.oup.com/nar/article/46/D1/D1074/4602867)]
- A Dataset for Evaluating Contextualized Representation of Biomedical Concepts in Language Models, May 2024, [nature](https://www.nature.com/articles/s41597-024-03317-w), [dataset](https://github.com/hrouhizadeh/BioWiC)
- MedAlign: A Clinician-Generated Dataset for Instruction Following with Electronic Medical Records, Aug 2023, [arxiv](https://arxiv.org/abs/2308.14089)

---  
### Law
- LegalBench: A Collaboratively Built Benchmark for Measuring Legal Reasoning in Large Language Models, [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/89e44582fd28ddfea1ea4dcb0ebbf4b0-Abstract-Datasets_and_Benchmarks.html)
- LEXTREME: A Multi-Lingual and Multi-Task Benchmark for the Legal Domain, [EMNLP 2023](https://aclanthology.org/2023.findings-emnlp.200/)
- Multi-LexSum: Real-world Summaries of Civil Rights Lawsuits at Multiple Granularities [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/552ef803bef9368c29e53c167de34b55-Abstract-Datasets_and_Benchmarks.html)

---
### Science
- SciΠvot: Benchmarking Principal-Investigator Judgment at Pivotal Moments of Scientific AutoResearch Agents, Oct 2026, [arxiv](https://arxiv.org/abs/2610.21082) [dataset at HuggingFace](https://huggingface.co/datasets/sun1245/SciPIvot)
- Sci-MMR: Benchmarking Multi-Step Evidence-Grounded Scientific Reasoning in Multimodal Agents, [arxiv](https://arxiv.org/abs/2609.11243)
- OpenDiscoveryTrace: Process Traces for Evaluating AI Scientist Workflows, Sep 2026, [arxiv](https://arxiv.org/abs/2609.09203)
- Unveiling the power of language models in chemical research question answering, Jan 2025, [Nature, communication chemistry](https://www.nature.com/articles/s42004-024-01394-x)
- SciRepEval: A Multi-Format Benchmark for Scientific Document Representations, 2022, [arxiv](https://arxiv.org/abs/2211.13308)
- What can Large Language Models do in chemistry? A comprehensive benchmark on eight tasks, NeurIPS 2023, [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/bbb330189ce02be00cf7346167028ab1-Abstract-Datasets_and_Benchmarks.html)
- GPQA: A Graduate-Level Google-Proof Q&A Benchmark, Nov 2023, [arxiv](https://arxiv.org/abs/2311.12022) [gpqa benchmark dataset](https://huggingface.co/datasets/Idavidrein/gpqa)
- MATH Mathematics Aptitude Test of Heuristics, Measuring Mathematical Problem Solving With the MATH Dataset, Nov 2021 [arxiv](https://arxiv.org/abs/2103.03874)

---
### Math
- DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via Reinforcement Learning for Subgoal Decomposition, Apr 2025, ProverBench, a collection of 325 formalized problems, [arxiv](https://arxiv.org/abs/2504.21801)
- Proof or Bluff? Evaluating LLMs on 2025 USA Math Olympiad, Mar 2025, [arxiv](https://arxiv.org/abs/2503.21934)
- How well do large language models perform in arithmetic tasks?, Mar 2023, [arxiv](https://arxiv.org/abs/2304.02015)
- FrontierMath at EpochAI, [FrontierAI page](https://epoch.ai/frontiermath), FrontierMath: A Benchmark for Evaluating Advanced Mathematical Reasoning in AI, Nov 2024,  [arxiv](https://arxiv.org/abs/2411.04872)
-   Cmath: Can your language model pass chinese elementary school math test?, Jun 23, [arxiv](https://arxiv.org/abs/2306.16636)
-   GSM8K [paperwithcode](https://paperswithcode.com/dataset/gsm8k) [repository github](https://github.com/openai/grade-school-math)
-   Adversarial Math Word Problem Generation, Feb 2024 (Findings of EMNLP 2024), AST-based numeric perturbations preserving structure and human difficulty, [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.292/), [arxiv](https://arxiv.org/abs/2402.17916), [code](https://github.com/ruoyuxie/adversarial_mwps_generation)

---
### Financial
- ESGenius: Benchmarking LLMs on Environmental, Social, and Governance (ESG) and Sustainability Knowledge, Nov 2025, [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.739/), [benchmark dataset at HuggingFace](https://huggingface.co/datasets/cy0307/ESGenius)
- MMESGBench: Pioneering Multimodal Understanding and Complex Reasoning Benchmark for ESG Tasks, Jul 2025, [arxiv](https://arxiv.org/abs/2507.18932), [benchmark code and data at github](https://github.com/Zhanglei1103/MMESGBench)
- LLMs Meet Finance: Fine-Tuning Foundation Models for the Open FinLLM Leaderboard, Apr 2025, [arxiv](https://arxiv.org/abs/2504.13125)
- Evaluating LLMs' Mathematical Reasoning in Financial Document Question Answering, Feb 24, [arxiv](https://arxiv.org/abs/2402.11194v2)
- PIXIU: A Large Language Model, Instruction Data and Evaluation Benchmark for Finance, Jun 2023, [arxiv](https://arxiv.org/abs/2306.05443)
- BloombergGPT: A Large Language Model for Finance (see Chapter 5 Evaluation), Mar 2023, [arxiv](https://arxiv.org/abs/2303.17564)
- FinGPT: Instruction Tuning Benchmark for Open-Source Large Language Models in Financial Datasets, Oct 2023, [arxiv](https://arxiv.org/abs/2310.04793)

---  
### Other
- Understanding the Capabilities of Large Language Models for Automated Planning, May 2023, [arxiv](https://arxiv.org/abs/2305.16151)

 --- 
## Other Collections 
- [LLM/VLM Benchmarks by Aman Chadha](https://aman.ai/primers/ai/benchmarks/)
- [Awesome LLMs Evaluation Papers](https://github.com/tjunlp-lab/Awesome-LLMs-Evaluation-Papers), a list of papers mentioned in the [Evaluating Large Language Models: A Comprehensive Survey](https://arxiv.org/pdf/2310.19736), Nov 2023
- [Models and benchmarks: who made the human data](https://expertdataforai.com/models-and-benchmarks/), what the documents of model releases and benchmarks state about the people who wrote, rated or checked their data

---  

## Citation

```
@article{Lopatenko2024CompendiumLLMEvaluation,
  title   = {Compendium of LLM Evaluation methods},
  author  = {Lopatenko, Andrei},
  year    = {2024},
  note    = {\url{https://github.com/alopatenko/LLMEvaluation}}
}
```


old toc
 
- [Reviews and Surveys](#reviews-and-surveys)
- [Leaderboards and Arenas](#leaderboards-and-arenas)
- [Evaluation Software](#evaluation-software)
- [LLM Evaluation articles in tech media and blog posts from companies](#llm-evaluation-articles)
- [Frontier models](#frontier-models)
- [Large benchmarks](#large-benchmarks)
- [Evaluation of evaluation, Evaluation theory, evaluation methods, analysis of evaluation](#evaluation-of-evaluation-evaluation-theory-evaluation-methods-analysis-of-evaluation)
- [Long Comprehensive Studies](#long-comprehensive-studies)
- [HITL (Human in the Loop)](#hitl-human-in-the-loop)
- [LLM as Judge](#llm-as-judge)
- [LLM Evaluation](#llm-evaluation)
    - [Embeddings](#embeddings)
    - [In Context Learning](#in-context-learning)
    - [Hallucinations](#hallucinations)
    - [Question Answering](#question-answering)
    - [Multi Turn](#multi-turn)
    - [Reasoning](#reasoning)
    - [Multi-Lingual](#multi-lingual)
    - [Multi-Modal](#multi-modal)
         - [Audio-Models](#audio-models)
    - [Instruction Following](#instruction-following)
    - [World Models](#world-models)
    - [Ethical AI](#ethical-ai)
    - [Biases](#biases)
    - [Safe AI](#safe-ai)
    - [Cybersecurity](#cybersecurity)
    - [Code Generating LLMs](#code-generating-llms)
    - [Analytics Agents (text to SQL, BI and data analysis)](#analytics-agents-text-to-sql-bi-and-data-analysis)
    - [Summarization](#summarization)
    - [LLM  quality (generic methods: overfitting, redundant layers etc)](#llm--quality-generic-methods-overfitting-redundant-layers-etc)
    - [Inference Performance](#inference-performance)
    - [Agent LLM architectures](#agent-llm-architectures)
    - [AGI Evaluation](#agi-evaluation)
    - [Long Text Generation](#long-text-generation)
    - [Document Understanding](#document-understanding)
    - [Graph Understandings](#graph-understanding)
    - [Reward Models](#reward-models)
    - [Various unclassified tasks](#various-unclassified-tasks)
- [LLM Systems](#llm-systems)
    - [Agentic Systems](#agentic-systems)
    - [RAG Evaluation](#rag-evaluation)
    - [Evaluation Deep Research](#evaluation-deep-research)
    - [Evaluation Agentic Search](#evaluation-agentic-search)
    - [Evaluation Reasoning and RAG](#evaluation-reasoning-and-rag)
    - [Conversational systems](#conversational-systems)
    - [Copilots](#copilots)
    - [Search and Recommendation Engines](#search-and-recommendation-engines)
    - [Task Utility](#task-utility)
  - [Verticals](#verticals)
    - [Healthcare and medicine](#healthcare-and-medicine)
    - [Law](#law)
    - [Science (generic)](#science)
    - [Financial](#financial)
- [Other collections](#other-collections)



