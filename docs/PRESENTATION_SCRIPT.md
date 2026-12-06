# Presentation script: LLM Observability RAG service

A 10–12 minute walkthrough for an interviewer, a reviewer or a team. Each section says **what to show** and
**what to say**. The live parts use `start.bat` and `demo.bat`, so you don't type commands in front of people.

## Before you present (5 minutes earlier)

1. Double-click **`start.bat`**. Wait for "The project is live". It opens the chat UI, Grafana, the API docs and
   Langfuse.
2. Log in to Grafana (`admin` / the password in `.env`) and to Langfuse, so no login screen interrupts you.
3. Open the GitHub repo in a tab: <https://github.com/earlykisses/llm-obseverbility> (Actions tab, Releases).
4. Open `docs/report/LLM_Observability_Project_Report.pdf` at Figure 2 (deployment diagram) and the retrieval chart.
5. Open a terminal window in the project folder, ready to run `demo.bat --drill`.
6. Groq free tier: the demo uses ~4K tokens. If you ran evals today, the primary model may be out of quota. The
   fallback model then answers (the demo says so), which is itself a good talking point.

## 1. Opening: the problem (1 minute)

**Show:** the README on GitHub (top section and "Results at a glance").

**Say:**
> "Most RAG demos stop at 'it answers a question'. In production the hard questions are different. How often is
> it right, and why is it wrong? What does each answer cost? What happens when a dependency dies? And can someone
> else operate it?
>
> I built a question-answering service over 84 real SEC filings from the FinanceBench benchmark, and engineered it
> like a production service. Every quality, latency, cost and failure behaviour is measured. It runs entirely on
> free model APIs and one laptop GPU."

## 2. Architecture (1.5 minutes)

**Show:** the deployment diagram (report Figure 2), then the request-flow diagram (Figure 4).

**Say:**
> "Everything runs in docker compose. The API is FastAPI on the GPU: it embeds questions with bge-base and reranks
> with a cross-encoder. Qdrant holds 28,560 chunks behind a versioned alias, so re-indexing has no downtime. Redis
> does rate limiting, a response cache and chat history. The LLM is gpt-oss-120b on Groq's free tier, with a
> smaller fallback model.
>
> There are two observability planes. Langfuse shows LLM quality: one trace per question, with token cost and
> scores. Prometheus and Grafana show system health: 13 alert rules, each with a runbook entry.
>
> Every request goes through rate limits, auth and an injection guard, then a cache, then retrieval with a
> relevance gate, and only then the LLM. Outages return 503 with Retry-After, never a fake answer."

## 3. Live demo (4 minutes)

**Do:** in the terminal, run **`demo.bat --drill`** and press Enter between scenes. While each scene runs, say:

| Scene | Say |
|---|---|
| 0 Ready | "Readiness checks every dependency, with timings. This is what a load balancer would use." |
| 1 Real question | "Filtered search, rerank, then the LLM answers from four chunks with page citations. Here's the trace link." *Open it in Langfuse: show the guardrail, retrieve and generate spans, tokens and cost.* |
| 2 Same question | "A second user asks the same thing: it comes from the cache in tens of milliseconds, with zero LLM tokens. The cache key includes the index version, prompt version and model, so a re-index or prompt change can never serve a stale answer." |
| 3 Follow-up | "The follow-up never names Nike. History lives in Redis, server-side, and retrieval carries the company and years over. That was a real bug I found and fixed: before the fix, this answered 'I don't know'." |
| 4 Off-topic | "The relevance gate stops this before any LLM call. Honest, fast and free." |
| 5 Injection | "Blocked by the guardrail; it never reaches the LLM or the cache." |
| 6 Metrics | "The same requests are already counted in Prometheus." *Switch to the Grafana RAG dashboard.* |
| 7 Drill | "Now I'll kill the vector database live. Cached answers still work. The first uncached request detects the outage, and after that every request fails fast with a 503 instead of hanging. When Qdrant comes back, a background probe closes the circuit breaker within about a second." |

**Backup if Wi-Fi or the API fails:** show `docs/results.md` (load test and failure drill tables) and the
sequence diagrams in the report (SSD 1 and SSD 4).

## 4. Results: how I know it works (2 minutes)

**Show:** the retrieval chart (report Figure 7), then the results summary in `docs/results.md`.

**Say:**
> "I measured before optimising. The v0 baseline never hallucinated, but it refused two of three answerable
> questions, so retrieval was the bottleneck, not the LLM.
>
> I compared nine retrieval configurations without spending any LLM tokens. Company and fiscal-year filters plus
> the m3 reranker took the right page reaching the LLM from **29% to 57%**. Hybrid BM25, a smaller reranker and
> chunk headers were measured and rejected. With the same model and prompt, that alone **more than doubled answer
> accuracy, from 22.6% to 50%**, judged by an LLM from a different model family. On the held-out test split it scores **54.5% with 0% hallucination and 97% faithfulness**.
>
> Under load: **0 failures in about 9,900 requests, ~93 requests per second**, with cache hits at 36 ms p95.
>
> The failure drills found real bugs. Docker's DNS takes 4 seconds to fail, and the Redis client retried ten times,
> so one ping took 47 seconds. A Qdrant outage returned 500s after 8 seconds. The circuit breakers fixed all of it:
> now it's a 503 in 10 ms and recovery in 0.6 seconds."

## 5. Engineering practice (1.5 minutes)

**Show:** GitHub → Actions (green runs), then Releases (the snapshot).

**Say:**
> "Every push runs lint, a secret scan and 241 tests. Pull requests that touch retrieval run a quality gate: CI
> restores the exact production index from a checksummed snapshot in a GitHub Release, and runs the real retrieval
> config on CPU in six parallel jobs. CPU results match the GPU question for question, and the gate fails a PR that
> drops recall.
>
> Free-tier quotas shaped the design. Evals check the daily token budget before starting, never fall back to
> another model, and mark a run invalid instead of reporting a misleading number."

## 6. Close (30 seconds)

**Say:**
> "To sum up: measured quality, measured cost, measured failure behaviour, and everything needed for someone else
> to run it. That means dashboards, alerts with runbooks, a 42-page design document and a step-by-step handover
> guide. The latest round replaced a regex injection guard that caught 0% of a public attack set with a measured
> classifier, added a concurrency limit for LLM calls, and cut the image by 2.7 GB. Next is accuracy round 2:
> twelve improvements, each with a measured cost."

## Likely questions, with short answers

| Question | Answer |
|---|---|
| Why not just use a bigger model? | The baseline showed the model was rarely the problem: retrieval put the right page in front of it only 29% of the time. Fixing retrieval nearly doubled that for free. |
| How do you know answers are correct? | FinanceBench has labeled answers and evidence pages. I use an LLM judge from a different model family plus a unit-aware numeric matcher. Unanswerable questions measure hallucination. Tune on dev, report on test. |
| Why Langfuse and Prometheus both? | Different questions. Langfuse: was this answer good, and what did it cost? Prometheus: is the service healthy right now, and should someone be paged? |
| How does the cache avoid stale answers? | The key hashes the question with the physical index version, the prompt version and the model/retrieval config. Change any of them and old entries are never read. Fallback answers are never cached. |
| What happens when Groq is down or out of quota? | Fallback model first. If both fail: 503 + Retry-After, an alert after 5 minutes, and a runbook entry. Evals refuse to start when the budget doesn't fit. |
| Why a circuit breaker instead of timeouts? | The drill showed DNS failures ignore socket timeouts: 4 s per call. The breaker fails instantly while the dependency is down and probes it in the background. |
| How would this scale? | The API is stateless (state is in Redis and Qdrant), so you add replicas behind a load balancer. The measured bottleneck is GPU query embedding, so the next step is batching or a second GPU worker. |
| What would you do differently? | Build the eval harness and the quota guards on day one. A quota-exhausted run once silently mixed two models, which is why evals now never fall back. |
| How much does it cost? | $0 in APIs (free tiers). At Groq list prices an answer is about $0.0003; cost per model is on the Grafana dashboard. |
| How do you stop prompt injection? | Two layers: a regex for obvious phrasings, then a DeBERTa classifier on the GPU (~30–75 ms). I measured it against Meta's Prompt Guard 2: DeBERTa caught 36.7% of a public attack set (the regex caught 0%), with 0 of 180 real questions blocked. Prompt Guard on Groq would add ~0.8 s to every request and hit a daily request cap. |
| Is the data private? | Ports bind to localhost, keys stay in `.env` (secret scan in CI), PII is masked before traces leave the machine, and no question text goes into logs or metrics. |

## After the presentation

Run **`stop.bat`**. All data is kept; `start.bat` brings everything back.
