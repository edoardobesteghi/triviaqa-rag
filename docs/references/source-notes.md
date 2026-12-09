# Sources and data

## Questions, passages and scoring

TriviaQA brings together questions written by trivia enthusiasts and independently retrieved evidence. This project uses the Wikipedia portion of the reading-comprehension release. The course evaluation uses 318 questions from `verified-wikipedia-dev.json`. The prepared Colab inputs include question text, evidence excerpts and answer labels, including the course-test labels in the main bundle. The upstream TriviaQA project identifies Apache 2.0 as the license for its code and data. The University of Washington states that it does not own the copyright in the underlying questions and documents. [Upstream licensing statement](https://github.com/mandarjoshi90/triviaqa#readme) · [Dataset and original download](https://nlp.cs.washington.edu/triviaqa/index.html) · [Joshi et al., ACL 2017](https://aclanthology.org/P17-1147/)

Scores use the official TriviaQA evaluation script. The vendored copy retains its upstream attribution, revision, checksums and Apache license text. [Scorer notice](../../triviaqa_rag/vendor/TRIVIAQA_NOTICE.md)

## Models and methods

| Component | Source |
|---|---|
| BM25 retrieval | [Robertson and Zaragoza, 2009](https://doi.org/10.1561/1500000019) |
| Retrieval-augmented generation | [Lewis et al., 2020](https://arxiv.org/abs/2005.11401) |
| Local readers | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) |
| Fine-tuned reader and bundled tokenizer | [Qwen3-4B-Instruct-2507, pinned revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) |
| Low-rank adaptation and noisy evidence | [QLoRA](https://arxiv.org/abs/2305.14314) · [RAFT](https://arxiv.org/abs/2403.10131) |
| Kev decision model | [Model and runtime used in the experiments](../experiments/04-kev-development/README.md) |

The [report](../report/project-report.pdf) gives the full experimental protocol. Its LaTeX style files come from the ACL 2023 distribution. [Style-file provenance](acl2023/SOURCE.json)
