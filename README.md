<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img src="docs/assets/hero-light.svg" alt="Agentic Code Retrieval System. The question 'Wait longer after each failed attempt' finds three functions: retry_with_backoff, RetryPolicy.execute and RetryPolicy.compute_delay. They are highlighted on small maps of the two files that contain them.">
</picture>

**Ask a question in plain English and get the functions most likely to answer it, with file and line numbers. It runs on your computer and needs no API key.**

The banner is a real search. None of the three functions it found has the question's words in its name.

## Try it

You need Python 3.11 or newer.

```bash
git clone https://github.com/Charon-68/Agentic-Code-Retrieval-System.git
cd Agentic-Code-Retrieval-System
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.week4_hybrid_github.app -q "Where is retry logic implemented?"
```

That searches the small project in `sample_repo/`. The first search also downloads an 80 MB embedding model, once. To search your own code, point it at a folder:

```bash
python -m src.week4_hybrid_github.app --local-dir path/to/your/project
```

Leave out `-q`, as here, to keep asking questions. This is the tool searching its own source code:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/terminal-dark.svg">
  <img src="docs/assets/terminal-light.svg" alt="Terminal output. The question 'turn camelCase names into words' finds the function split_identifiers and its helper add_words in hybrid_retriever.py, and prints their code with line numbers.">
</picture>

## How it works

```mermaid
flowchart TB
    source["A folder or a GitHub repository<br/>github_loader.py"] --> parser["Split into classes and functions<br/>parser.py, tree-sitter"]
    parser --> vector["Search by meaning<br/>embeddings"]
    parser --> keyword["Search by words<br/>BM25"]
    question["Your question"] --> vector
    question --> keyword
    vector --> fusion["Merge the two rankings<br/>reciprocal rank fusion"]
    keyword --> fusion
    fusion --> results["Functions with file and lines"]
    results -. "--synthesize, needs an OpenAI key" .-> answer["Written answer"]
```

- **Whole functions, not slices of text.** Python files are split along their classes and functions, so a result starts and ends where the code does. A class is shown as an outline, and each of its methods is a result of its own.
- **Two searches, one ranking.** Meaning finds `compute_delay` when you ask about waiting. Words find `ERR_CONN_002` when you paste an error code.
- **Names are split into words.** `RetryPolicy` and `retry_with_backoff` also match "retry". On the tuning questions this raised hybrid search from 62.9% to 69.7% right in the top 5.

## Does it find the right function?

Often enough to be useful. The benchmark asks 540 questions about 18 files of Python's standard library. Each question is the first line of a function's docstring, with all docstrings hidden from the search. A result is right when it shows that function.

| Code split into | Search | Right on top | Right in top 5 | Mean reciprocal rank |
|---|---|---:|---:|---:|
| Fixed 500 characters | meaning | 22.0% | 48.9% | 0.334 |
| | words | 16.7% | 40.9% | 0.269 |
| | both | 22.4% | 51.5% | 0.344 |
| **Classes and functions** | meaning | 29.6% | **61.9%** | 0.433 |
| | words | 24.1% | 51.9% | 0.349 |
| | both | **30.7%** | 61.7% | **0.443** |

- **Splitting code by function matters most.** It adds 10 to 13 points in the top 5 with every kind of search.
- **Adding word search to meaning search helps little here**: about one point on top, and nothing in the top 5. These questions are plain English. Word search is there for exact names and error codes, which this benchmark does not test.
- Settings were chosen on 16 other files, and these 18 were scored once. Python 3.11.9, free local model (all-MiniLM-L6-v2).

Repeat it with `python -m scripts.benchmark_retrieval`. It took about 8 minutes on a busy M1 MacBook Air. The raw numbers are in [docs/results/retrieval.json](docs/results/retrieval.json).

## More commands

| Command | What it does | API key |
|---|---|---|
| `python -m src.week4_hybrid_github.app` | Search a folder or a GitHub repository | none |
| `python -m src.week4_hybrid_github.app -q "..." --synthesize` | Search, then write an answer | OpenAI |
| `python -m src.week3_ast_rag.pipeline` | Compare function chunks with fixed-size chunks | none |
| `python -m src.week2_standard_rag.pipeline --mode query --question "..."` | Search a text document | none, or OpenAI for a written answer |
| `python -m src.week2_standard_rag.pipeline --mode evaluate` | Compare chunk sizes | none |
| `python -m src.week1_foundations.experiment --task all` | Prompting experiments | OpenAI |

To add keys, or to search a GitHub repository instead of a folder, copy `.env.example` to `.env` and fill in what you need. With an OpenAI key, search uses OpenAI embeddings, which cost money. Add `--local-embeddings` to stay with the free model.

## A project in weekly steps

This is a learning project for **Summer of Science 2026** (CS20, Generative and Agentic AI) by Shourya Saxena, mentored by Anuj Kushwaha. Each week builds on the one before.

| Week | Topic | Status |
|---|---|---|
| 1 | How language models behave: temperature, few-shot, chain of thought, lost in the middle | Done |
| 2 | Retrieval-augmented generation over documents, with ChromaDB | Done |
| 3 | Splitting code along its syntax tree | Done |
| 4 | Hybrid search over a repository | Done |
| 5 to 8 | An agent that picks its own tools, reads files and answers in several steps | Planned |

So the project is not an agent yet. The files in `src/week5_agent/` are still empty.

## Limits

- Only Python is split into functions. Markdown and text files are searched as plain text, and other languages are skipped.
- The free model reads only the first 256 tokens of a function, so it can miss what happens late in a long one. Word search still covers all of it.
- The index lives in memory and is rebuilt on every start. That takes seconds for a small project and minutes for thousands of functions.
- The benchmark uses Python's own library, which is unusually well written. Expect lower scores on messier code.

## Project layout

```text
src/week1_foundations/     prompting experiments and settings
src/week2_standard_rag/    text chunks, embeddings, ChromaDB
src/week3_ast_rag/         splitting code into classes and functions
src/week4_hybrid_github/   GitHub loader, hybrid search, command line
sample_repo/               small Python project to search
scripts/                   benchmark, and the images on this page
tests/                     run without a key
docs/architecture.md       longer description and plans
```

Run the checks with `pytest` and `ruff check .`

Built with [LlamaIndex](https://github.com/run-llama/llama_index), [ChromaDB](https://github.com/chroma-core/chroma), [tree-sitter](https://tree-sitter.github.io/tree-sitter/) and [bm25s](https://github.com/xhluca/bm25s). Rank fusion follows [Cormack et al., 2009](https://doi.org/10.1145/1571941.1572114). MIT licensed.
