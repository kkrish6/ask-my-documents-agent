# ask-my-documents-agent

A question-answering agent over your own PDFs. It finds the right page, answers with a page citation, and says so when your documents don't contain the answer instead of inventing one.

Everything runs on your laptop: local embeddings, a local model through [Ollama](https://ollama.com), DuckDuckGo and Wikipedia for outside questions. No API key, no paid plan, no cloud account, no Docker.

What makes it an agent rather than a search box:

- it **decides** what to do: search your documents, search the web, ask you a clarifying question, or refuse;
- it **checks its own work**: a refusal gate stops it answering when nothing relevant came back, and every citation in an answer must match a page or URL it was actually given (a bad citation gets one repair attempt, then it refuses);
- it **cites**: answers carry `[handbook.pdf p.2]` style references you can open and check.

## Quickstart

You need Python 3.11+ and Ollama installed from https://ollama.com.

```bash
git clone https://github.com/kkrish6/ask-my-documents-agent.git
cd ask-my-documents-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama pull qwen3.5:4b              # the answering model
ollama pull embeddinggemma          # the embedding model (small)

python 01_ingest.py                 # PDFs -> chunks, page by page
python 02_index.py                  # chunks -> a Chroma collection
python 03_retrieve.py "how many annual leave days do I get?"    # check retrieval first
python 04_answer.py "how many annual leave days do I get?"      # answer with a citation
python 06_agent.py  "how many annual leave days do I get?"      # the agent, with web tools
```

On an 8 GB laptop, use `llama3.2:3b` as the chat model instead of `qwen3.5:4b`:

```bash
ollama pull llama3.2:3b
OLLAMA_MODEL=llama3.2:3b python 06_agent.py "your question"
```

Put your own PDFs in `my_docs/`. That folder is gitignored, so your documents stay on your laptop and never reach GitHub. `01_ingest.py` reads `my_docs/` when it has PDFs in it and falls back to `sample_docs/` otherwise, so the first run works out of the box with the three placeholders I generated. After adding or removing a PDF, re-run `01_ingest.py` and `02_index.py`.

Never move a personal PDF into `sample_docs/`: that folder is committed.

## The seven stages

| File | Stage | Run it when |
| --- | --- | --- |
| `01_ingest.py` | PDFs from `my_docs/` (or `sample_docs/`) to page-aware chunks (`data/chunks.json`) | you add, remove or edit a PDF |
| `02_index.py` | chunks to a Chroma collection (`.chroma/`) | chunks changed, or you changed the embedding model |
| `03_retrieve.py` | raw search results, no model involved | you want to see why an answer went wrong |
| `04_answer.py` | answer from your PDFs only, with a citation | you want the simple version |
| `05_web.py` | the DuckDuckGo tool on its own | you want to check the web tool works |
| `06_agent.py` | two tools, and the agent picks one | this is the real thing |
| `07_eval.py` | score the agent on the 40 questions | after any change to chunk size, k or the prompt |

Supporting modules: `config.py` (all settings), `embed.py` (embedding functions and the Chroma collection), `retrieval.py` (search), `tools.py` (documents, web, Wikipedia), `llm.py` (the Ollama client), `agent.py` (the loop).

Only re-run what changed. `02_index.py` rebuilds the collection from `chunks.json` each time, so the store never holds stale pages; it takes a few seconds on a few dozen pages.

## Asking questions

```bash
python 06_agent.py "what causes the Glue job to run out of memory?" --trace
python 06_agent.py "what is the monthly SLA?" --trace        # show how it decided
python 06_agent.py "how often should panels be cleaned?" --no-web   # documents only
python 03_retrieve.py "notice period" --k 6                  # just the retrieved chunks
```

`06_agent.py` returns one of three things: an answer with citations, a clarifying question, or a refusal.

Add `--no-web` to any agent or eval run that touches a private document: without it, a question the documents cannot answer may be sent to DuckDuckGo.

## How it decides

```
question
  -> plan          model picks: search_documents | search_web | search_wikipedia | clarify | refuse
  -> evidence      the chosen tool runs; every hit gets a citation label
  -> gate          code, not the model: too weak a match means refuse
                   (a weak document hit triggers one web search first)
  -> answer        model writes 1-4 sentences from that evidence only
  -> verify        code: citations must match supplied labels, one repair attempt, else refuse
```

The gate and the citation check are ordinary Python. That is the part worth explaining in an interview: the model can be wrong, so the boundaries are enforced in code.

## Eval

```bash
python 07_eval.py                 # all 40 questions
python 07_eval.py --local         # the 30 document questions
python 07_eval.py --limit 5       # quick check while tuning
python 07_eval.py --selftest      # check the scorer itself, no model needed
```

`questions.json` holds 30 local questions (20 direct, 6 that need two pages, 4 that the PDFs cannot answer) and 10 web questions. A local question counts when the answer is right **and** the citation points at the right page; a must-refuse question counts when the agent refuses; a web question counts when the answer is right **and** it cites a real URL. `07_eval.py` prints the numbers and writes `eval_results.json` and `eval_results.csv` so you can read every answer, not just the score.

The number to quote is **LOCAL FULLY RIGHT**, printed as `x out of 30`. The resume line it prints: "Built a RAG agent over PDFs with local embeddings and page-level citations; fully right x out of 30 eval questions."

The 30 local questions are about the placeholder PDFs. When you swap in your own documents, rewrite them in `questions.json`: one entry per question with the document, the page or pages, and the phrases a correct answer must contain.

## Tests

```bash
python smoke_test.py
```

18 checks, no model and no network: chunking, tokenizer, retrieval through Chroma, the refusal gate, the citation repair, the clarify path.

## How this differs from the plan

The build plan (`ask-my-documents-agent-in-two`) is followed stage by stage: the same seven numbered files, ChromaDB as the store, Ollama with `qwen3.5:4b` and `embeddinggemma`, and `NOT_IN_DOCS` as the refusal token. Three deliberate differences:

- **The agent loop is plain Python, not LangChain `create_agent`.** The plan's stage 6 uses LangChain. Here the loop lives in `agent.py` and the tool choice is one JSON decision from the model. The reason is that the refusal gate and the citation check are the interesting part, and they are only testable when you can see them; a wrapper you cannot debug is worse than a loop you can read. If you want the LangChain version later, `tools.py` already exposes the two tools as plain functions.
- **Folders.** Your PDFs live in `sample_docs/` and generated files in `data/` and `.chroma/`, instead of `data/` for PDFs and `chunks.json` at the repo root.
- **A TF-IDF fallback.** If `embeddinggemma` is not pulled, `02_index.py` builds the same Chroma collection with a small built-in TF-IDF vectorizer, so stages 1 to 3 run before any model download. It matches words, not meaning. The backend is written into `data/index_meta.json`, and retrieval always uses the one that built the index.

## Free, and staying free

Local models, local embeddings, no-key web search. Nothing here bills you. Google AI Studio's free Gemini tier can replace the chat model (the same `chat(system, user)` call in `llm.py`), with two caveats: a daily request limit, and the 40-question eval can eat a day's allowance.

## Limits

- The TF-IDF fallback matches words, not meaning. Pull `embeddinggemma` for semantic retrieval.
- Scanned PDFs with no text layer extract nothing. `01_ingest.py` warns when a page has no text.
- A 4B local model sometimes needs the citation repair, and now and then refuses something it could have answered. A larger model is more reliable and slower.
- The refusal gate catches questions unrelated to your documents. It cannot catch a question that is close to the topic but absent from the text; the four must-refuse questions in the eval are how you measure that.
- DuckDuckGo rate-limits. A failed search is retried once, then reported as no results.
- This is a learning project: one user, local files, no auth, no concurrency.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `Ollama is not reachable` | `ollama serve`, then `ollama pull qwen3.5:4b` |
| `No index yet` | `python 01_ingest.py && python 02_index.py` |
| Refuses a question the PDF answers | lower `MIN_DOC_SCORE` in `config.py` (try 0.05), or pull `embeddinggemma` |
| `web search returned nothing` | DuckDuckGo rate limit; wait a minute |
| Want to rebuild from scratch | delete `data/` and `.chroma/`, then run stages 1 and 2 |
