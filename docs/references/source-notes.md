# Checked sources for the final draft

Checked 2026-10-30 by the root reviewer. Use these primary sources, not model-generated bibliography. Cite only claims actually supported; external benchmark values are not our experiment results.

- Assignment: local `Final Project-RAG-2.pdf`, all pages read. Required splits pp.3–4, scoring/oracle pp.4,6–8, report/format/history/deadlines p.5. The group-of-three requirement remains subject to lecturer clarification. No explicit AI policy in this PDF.
- Joshi, Mandar; Choi, Eunsol; Weld, Daniel; Zettlemoyer, Luke. 2017. TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension. ACL 2017, pp.1601–1611. https://aclanthology.org/P17-1147/ . DOI 10.18653/v1/P17-1147. Official page confirms metadata and abstract; read full paper before detailed methodological claims beyond abstract.
- Qwen team / An Yang et al. Qwen2.5 Technical Report. arXiv:2412.15115 (submitted Dec2024, v2 Jan2025). https://arxiv.org/abs/2412.15115 . Official abstract supports instruction-tuned/quantized model family description. Do not ascribe results for 72B to our1.5B.
- Ben Allal, Loubna et al. 2025. SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model. arXiv:2502.02737. https://arxiv.org/abs/2502.02737 . Model family/size from abstract; no claims of local performance before our evaluation.
- SmolLM2 official model card: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/raw/main/README.md . Apache2.0 license, 1.7B English instruction model. Need resolve/pin exact revision before downloading.
- SmolLM2 official config: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/raw/main/config.json . LlamaForCausalLM, max_position_embeddings8192, bfloat16, model_type llama. It supports the planned3072+24 token budget. Consider local4bit conversion from pinned original source, not unverified third-party weights or trust_remote_code.
- ACL format required by assignment: https://2023.aclweb.org/calls/style_and_formatting/ . Follow linked official style files, but coursework page requirement4–6 takes precedence over conference page lengths. Latex template link is available on this page; inspect actual official archive before using.

- Lewis, Patrick et al. 2020. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020; arXiv:2005.11401. https://arxiv.org/abs/2005.11401 . Official abstract and metadata checked: combines parametric generation with retrieved non-parametric evidence. Our frozen sparse-retrieval pipeline is not a reproduction of their jointly fine-tuned dense-retrieval architecture.
- Robertson, Stephen and Hugo Zaragoza. 2009. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval 3(4):333–389. DOI 10.1561/1500000019. Publisher preview https://www.nowpublishers.com/article/DownloadEBook/INR-019 confirms bibliographic metadata; publisher details endpoint returned403. Full-text methodological claims still require inspection.

TF-IDF source and detailed BM25 formula verification remain pending before final bibliography. Do not invent bibliographic fields.
