# ask-my-documents-agent

A question-answering agent over your own PDFs. It finds the relevant pages, answers with page citations, and says so when your documents don't contain the answer instead of making something up.

Everything runs on your laptop: local embeddings, a local model through [Ollama](https://ollama.com), DuckDuckGo and Wikipedia for outside questions. No API key, no paid plan, no cloud account, no Docker.

What makes it an agent rather than a search box:

- it **decides** what to do first: search your documents, search the web, ask you a clarifying question, or refuse;
- it **checks its own work**: a refusal gate stops it answering when nothing relevant was found, and every citation in an answer must match a page or URL it was actually given (a bad citation gets one repair attempt, then it refuses);
- it **cites**: answers carry `[handbook.pdf p.3]` style references you can open and check.

## Quickstart

You need Python 3.10+ and Ollama installed from https://ollama.com.

```bash
git clone https://github.com/kkrish6/ask-my-documents-agent.git
cd ask-my-documents-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama pull llama3.2                                   # the answering model (~2 GB, free)
python ingest.py                                       # 1. PDFs -> page text
python chunk.py                                        # 2. page text -> chunks
python index.py                                        # 3. chunks -> vectors
python answer.py "how many annual leave days do I get?"
```

You should get a short answer with a citation, for example `24 days [nimbus_cloud_handbook.pdf p.2]`.

Optional but better: `ollama pull nomic-embed-text` then `python index.py` again. That switches retrieval from word matching to real sentence embeddings. `index.py` tells you which backend it used.

The three PDFs in `sample_docs/` are placeholders I generated so this runs out of the box. Delete them and drop in your own PDFs, then re-run steps 1 to 3.

## Re-run only what changed

| You changed | Re-run |
| --- | --- |
| A PDF (added, removed, edited) | `ingest.py`, `chunk.py`, `index.py` |
| Chunk size or overlap in `config.py` | `chunk.py`, `index.py` |
| Embedding backend or model | `index.py` |
| Questions in `eval/` | `eval/run_eval.py` |
| Nothing, you just want to ask | `answer.py` |

The pipeline is four small steps on purpose: you can look at `data/extracted.json` and `data/chunks.json` at each stage, and you only pay for the step you actually changed.

## Asking questions

```bash
python answer.py "what causes the Glue job to run out of memory?"
python answer.py "what is the monthly SLA?" --trace        # show how it decided
python answer.py "how often should panels be cleaned?" --no-web   # documents only
python retrieve.py "notice period" --k 5                   # just the retrieved chunks
```

`answer.py` returns one of three things: an answer with citations, a clarifying question, or a refusal.

## Files

| File | What it does |
| --- | --- |
| `config.py` | paths, chunk size, retrieval settings, model names (all overridable by env vars) |
| `ingest.py` | step 1: every PDF in `sample_docs/` to `data/extracted.json`, page by page |
| `chunk.py` | step 2: page text to overlapping chunks in `data/chunks.json` |
| `index.py` | step 3: chunks to vectors in `data/index.npz` (Ollama embeddings, else built-in TF-IDF) |
| `embedding.py` | the two embedding backends |
| `retrieve.py` | step 4: cosine similarity search, usable on its own |
| `tools.py` | the agent's tools: your documents, DuckDuckGo, Wikipedia |
| `llm.py` | the Ollama client, plus a fake model used by the tests |
| `agent.py` | the loop: plan, gather evidence, gate, answer, verify citations |
| `answer.py` | step 5: the command you actually run |
| `smoke_test.py` | 17 offline checks of chunking, retrieval, the gate and citation checks |
| `eval/` | 30 document questions + 10 web questions, and the scorer |
| `scripts/make_sample_pdfs.py` | regenerates the placeholder PDFs |
| `sample_docs/` | where your PDFs go |

## Eval

```bash
python eval/run_eval.py                 # all 40 questions
python eval/run_eval.py --limit 5       # quick check while tuning
python eval/run_eval.py --selftest      # check the scorer itself, no model needed
```

A document question counts as fully right when the answer contains the expected facts **and** the citation points at the right document and page. A web question counts when the answer is right **and** it cites a real URL. Results land in `eval/results.json` and `eval/results.csv` so you can read every answer, not just the score.

The 30 document questions are about the placeholder PDFs. When you swap in your own documents, rewrite `eval/questions_docs.json`: one line per question with the document, page and the phrases a correct answer must contain.

For the resume: "Built a RAG agent over PDFs with local embeddings and page-level citations; fully right x out of 30 eval questions." Run the eval on your own PDFs before you quote a number.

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

## Tests

```bash
python smoke_test.py
```

No model and no network needed. It builds a throwaway index and drives the agent with a scripted fake model, covering the refusal gate, the citation repair and the clarify path.

## Free, and staying free

Local model, local embeddings, no-key web search. Nothing here bills you.

If you would rather not run a local model, `llm.py` is the only piece to swap: it is a single `chat(system, user)` call, so any OpenAI-compatible endpoint fits. Google AI Studio's free Gemini tier works that way, with two caveats: it has a daily request limit, and the 40-question eval can eat a day's allowance, so run the eval in batches. The document pipeline itself never needs a key.

## Limits

- The TF-IDF fallback matches words, not meaning. A question phrased in different words than the PDF can miss; pull `nomic-embed-text` for semantic retrieval.
- Scanned PDFs with no text layer extract nothing. `ingest.py` warns when a page has no text.
- A 1B-3B local model sometimes needs the citation repair, and now and then refuses something it could have answered. A larger model is more reliable; it is also slower.
- DuckDuckGo rate-limits. A failed search is retried once, then reported as no results.
- The eval score is only as meaningful as the questions you write.
- This is a learning project: one user, local files, no auth, no concurrency.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `Ollama is not reachable` | start it with `ollama serve`, then `ollama pull llama3.2` |
| `No index yet` | run `python ingest.py && python chunk.py && python index.py` |
| `chunks.json changed since the index was built` | run `python index.py` |
| Refuses a question the PDF answers | lower `MIN_DOC_SCORE` (try 0.10), or pull `nomic-embed-text` for better retrieval |
| `web search returned nothing` | DuckDuckGo rate limit; wait a minute |
