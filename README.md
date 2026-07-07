# AI Email Suggested-Response System

Given an incoming email, this generates a suggested reply with an LLM and scores how good that reply actually is. Three pieces, all wired together end to end: dataset, generator, accuracy/evaluation.

Built with [Claude Code] as a pair-programming tool. I directed the architecture and every design decision below (dataset composition, generator strategy, rubric weights, validation approach); Claude wrote the implementation and I reviewed and ran it. Details in "AI tool usage" at the bottom.

## Architecture

```
data/build_dataset.py         -> data/dataset.jsonl (email + reference reply pairs, train/test split)
generator/reply_generator.py  -> given a new email, drafts a suggested reply (Claude, RAG few-shot or zero-shot)
eval/metrics.py                -> LLM-as-judge rubric score + TF-IDF lexical baseline
eval/evaluate.py               -> runs the generator over the held-out test split, scores each response, aggregates
eval/validate_metric.py        -> human-in-the-loop check: does the automated metric actually track quality?
run_pipeline.py                -> one command: build (if needed) -> evaluate -> summary
```

## 1. Dataset - what it is and why it's honest

`data/build_dataset.py` produces `data/dataset.jsonl` from two sources, and every record is labeled with where it actually came from (`source` and `reply_source` fields):

**`real_enron_seeded`** (~45 records) - real corporate email bodies pulled from the public [Enron ham/spam dataset](https://github.com/MWiechmann/enron_spam_data) (the "ham"/legitimate subset). These are genuine emails written by real Enron employees, so they bring real topics, real messiness, and a real length distribution - mid-thread fragments, industry jargon, typos, terse one-liners - things a synthetic generator wouldn't naturally think to produce. The reply side of these pairs, though, is LLM-generated, because the public Enron ham/spam dataset doesn't preserve reply threads; it's a flat list of individual emails labeled spam or ham, not reconstructed conversations. The full raw Enron maildir archive does contain real Sent-Items that could be thread-matched into genuine reply pairs, but that's a 443MB download and a header-based thread reconstruction job (`In-Reply-To`/`References`/subject matching), and it didn't seem worth the complexity given the synthetic option below. So to be direct about it: the "ground truth" reply for roughly a third of the dataset is synthetic. It's a plausible reference, not a claim that this is the actual email the recipient sent.

**`synthetic`** (~80 records, 8 categories x 10 each) - both the incoming email and its reply are LLM-generated together, covering scenarios the Enron corpus barely touches: customer support tickets, scheduling, sales follow-up, HR questions, vendor invoices, project status, escalations, general inquiries. Since both sides come from the same prompt, the reply is a coherent, intentional "correct" answer to that specific email, which makes it a useful clean control group and fills out category coverage the real emails can't.

Both sources end up in the same schema and get evaluated the same way. `source` and `category` stay in the eval output so you can break results down per-category or per-source instead of only seeing one aggregate number.

Records are split 80/20 train/test by hashing each record's id, so the split is reproducible without storing extra state anywhere. The train split is only ever used as the retrieval pool for the RAG generator below - the test split never gets shown to the generator as an example, only as the thing it has to respond to cold.

Run it:
```bash
python data/build_dataset.py                 # default: 45 real + 80 synthetic
python data/build_dataset.py --real-n 20 --synthetic-per-category 3   # smaller/cheaper run
```

## 2. Response generator - design and trade-off

`generator/reply_generator.py` is prompting-based, not a fine-tuned model or classifier, and it has two selectable modes so the trade-off between them can actually be measured instead of just asserted:

- **`rag_fewshot`** (default) - TF-IDF retrieval over the train split finds the top-3 most similar past emails, and their real (email, reply) pairs get injected into the prompt as few-shot examples before Claude drafts a reply to the new email.
- **`zero_shot`** - same system prompt and instructions, no retrieved examples. This is the baseline that shows what retrieval is actually buying you.

Why prompting plus retrieval instead of fine-tuning: with a dataset this size (~125 pairs), fine-tuning would almost certainly overfit, and it gives you no way to inspect why a reply came out the way it did. Prompting with retrieved few-shot examples gets most of the "match our house style" benefit fine-tuning would give you, it's basically free to iterate on when you want to change tone or add a category, and every example that influenced a given output is inspectable at generation time. The downside - and the reason `evaluate.py` runs both modes side by side instead of just shipping RAG - is that retrieval quality caps output quality. TF-IDF is a lexical retriever, not a semantic one, so it can miss a similar past email that just happens to use different words. Few-shot examples also cost more tokens and latency per request than zero-shot does.

**Empirical result** (full run, 27 held-out test emails, see `results/summary.json`): RAG few-shot scored a bit higher than zero-shot overall, 84.3% vs 82.6% mean LLM-judge score, after the prompt fixes described below. The gap is modest and not consistent across every category - RAG is well ahead on `escalation_complaint` and `real_enron`, roughly tied or slightly behind on `general_inquiry` and `internal_hr`. My guess is that's TF-IDF being a lexical retriever: on any given query it can pull in a past email that shares vocabulary without sharing actual structure or intent, and that anchors the model on the wrong pattern instead of a helpful one. That's a limitation of TF-IDF specifically, not of retrieval as an idea, and the fix would be swapping in embedding-based retrieval - a reasonable next iteration rather than a reason to drop RAG.

A second, more useful finding came from just reading the generated replies instead of trusting the score. An early version of the generator's system prompt only said to "be concrete and avoid vague filler," and it readily invented specific facts it had no way to know - naming colleagues that didn't exist, stating store hours that directly contradicted the source email, quoting sales pricing out of thin air. The scores still looked fine (86-89%) at the time, mostly because the LLM-judge was occasionally comparing against a missing reference reply (see the dataset bug below) and had nothing to actually contradict. Tightening the prompt to forbid inventing ungrounded facts fixed the dangerous cases but overshot in the other direction: the model started hedging ("let me check and get back to you") even when the replier is obviously the authority on the answer - an HR partner deferring on the company's own leave policy, a PM deferring on their own project status. Mean scores dropped to around 73-76%. The final prompt (`generator/reply_generator.py::SYSTEM_PROMPT`) draws a clearer line: answer decisively on your own turf, hedge only on things genuinely outside your authority, and never contradict a stated fact. That got scores back up to ~83-84% and got rid of the dangerous fabrication. Worth saying plainly - that whole finding started from a tone judgment call on my part, not from a metric moving.

One kind of error survives all of this and isn't going away with better prompting alone: when the correct answer is a specific fact that changed recently and only exists in the reference reply - see `syn_internal_hr_5`, a post-merger PTO cash-out policy the reference reveals but the generator has no way to have seen - a confident, on-topic answer can still be confidently wrong, because the generator is working from its own reasonable-sounding invented specifics rather than the real record. Fixing that for real needs the generator to retrieve actual account or policy data, not just stylistically similar past emails. That's a ceiling of a prompting-only design, not something you can word your way out of.

## 3. Accuracy / evaluation system (the core of this)

### What "accurate" means here

Exact match against the reference reply is the wrong bar. Two replies can use completely different wording and both be equally correct, or use very similar wording while getting a critical fact wrong. So "accurate" here is defined along the dimensions that actually determine whether a suggested reply is worth sending:

| dimension | weight | question |
|---|---|---|
| relevance | 0.35 | does it address what the sender actually asked for? |
| correctness | 0.30 | is it consistent with the reference reply - no invented commitments, no contradicted facts? |
| completeness | 0.20 | does it cover what's needed to act on it, the way the reference does? |
| tone | 0.15 | is the register appropriate? |

Relevance and completeness carry the most weight because a reply that's pleasant but doesn't answer the question, or answers it without the detail needed to act on it, is the most common way this kind of feature actually fails. Tone gets the least weight - it's the dimension modern LLMs get right most reliably, and it's rarely where accuracy actually breaks down.

### Metric(s) and why

The primary metric is an LLM-as-judge rubric (`eval/metrics.py::llm_judge_score`). Claude scores a candidate reply 0-5 on each of the four dimensions above, given the original email and the reference reply as context, and produces a weighted 0-100% score plus a short justification per response. This is the metric actually trying to measure "is this a good reply," and it's what gets reported as each response's accuracy score.

Alongside it, as a baseline, is TF-IDF cosine similarity between the generated and reference reply bodies. This one's really a foil - a cheap lexical-overlap proxy included so the validation step below has something to compare the LLM-judge against, and to show concretely why lexical/exact-match approaches underperform for this kind of task.

### Validating the metric isn't just validating itself

A number that moves when you tweak the prompt isn't evidence it's measuring quality - it could just be measuring "sounds like the reference." `eval/validate_metric.py` is meant to close that loop:

1. `python eval/validate_metric.py sample` pulls a stratified sample (sorted by judge score, evenly spaced) of already-scored responses from `results/eval_results.jsonl` into `results/human_validation_sample.csv`, so the check spans the full quality range instead of clustering near one score.
2. You read each row - original email, reference reply, generated reply - and fill in `human_score` (0-5) yourself, without looking at what the automated metrics said.
3. `python eval/validate_metric.py score` computes the Spearman correlation between your ratings and (a) the LLM-judge score and (b) TF-IDF similarity, and writes `results/validation_report.json`.

If LLM-judge correlates meaningfully better with human judgment than TF-IDF does, that's evidence the primary metric is actually trustworthy rather than just self-consistent. If it doesn't, the script says so out loud (see the warning branch in `cmd_score`) instead of quietly hiding it.

**What actually happened when I ran it**, twice, once per generator version, both times a 15-example stratified sample rated blind to the automated scores:

| round | LLM-judge r (p) | TF-IDF r (p) |
|---|---|---|
| 1st (pre anti-fabrication fix) | 0.475 (0.073) | 0.218 (0.436) |
| 2nd (post prompt fixes, fresh sample) | 0.445 (0.097) | 0.611 (0.016) |

The two rounds disagree on which metric wins, and neither LLM-judge result clears the conventional p < 0.05 bar at n=15. Some of that is a real limit of the check itself rather than noise: in round 2, 7 of the 15 human ratings landed on exactly the same value (4/5). With that much clustering in the "ground truth," a rank correlation over 15 points isn't a very stable instrument - reordering one or two examples would swing either r quite a bit. So no, this validation doesn't hand you a clean statistical verdict either way.

What it does support, once you actually read the disagreement cases instead of just looking at the coefficient: TF-IDF's round-2 "win" traces mostly to cases like `real_12`, where the generated reply ("just confirming this account is set up, no further action needed") is a perfectly reasonable, brief reply that simply doesn't share much vocabulary with the reference. TF-IDF scores it a low 0.135 for that alone, while the LLM-judge gives it 82% - and both my own 3.5/5 rating and the judge's completeness sub-score agree on the actual reason to dock it slightly (a bit thin, not wrong). That's precisely the "lexical match punishes valid rephrasing" problem the LLM-judge was chosen to avoid in the first place, so reading through *why* the metrics disagree still favors the judge even in the round where its raw correlation number came out lower.

So: I'm not going to claim this validation is a clean proof that the LLM-judge is right - the numbers alone don't support that, and saying otherwise would defeat the point of running the check. What it does support is that TF-IDF/lexical similarity isn't a safe stand-in for an accuracy metric (shown concretely here, not just argued), and that getting a statistically solid answer on whether the LLM-judge tracks human judgment would need a bigger, less-clustered, ideally multi-rater sample than 15 examples from one person. That's the honest next step, not a prompt tweak.

One more thing worth saying plainly: this human-rating step is manual and on me. The repo can't fake genuine human judgment, and I didn't cherry-pick or touch up scores to make either round's correlation look better - both rounds are reported above exactly as they came out.

### Reporting

`eval/evaluate.py` writes:
- `results/eval_results.jsonl` - one record per (response, mode): full judge sub-scores, weighted score, TF-IDF similarity, category, source.
- `results/summary.json` - per-mode aggregate (mean/median/stdev of the judge score, mean TF-IDF similarity) plus a per-category breakdown, so a weak category doesn't hide inside a decent-looking overall average.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then edit .env and set ANTHROPIC_API_KEY

# quick smoke test (small dataset, few test examples, cheap/fast)
python data/build_dataset.py --real-n 8 --synthetic-per-category 2
python run_pipeline.py --limit 5

# full run
python run_pipeline.py                       # builds dataset.jsonl if missing, evaluates both modes
python run_pipeline.py --rebuild-dataset      # force-regenerate the dataset first
python run_pipeline.py --modes rag_fewshot    # skip the zero-shot baseline, faster

# validate the accuracy metric against your own judgment
python eval/validate_metric.py sample
#   ... open results/human_validation_sample.csv, fill in human_score ...
python eval/validate_metric.py score
```

Every step here (dataset build, generation, judging) calls the Claude API, so each needs `ANTHROPIC_API_KEY` set via `.env` and costs a small amount of API usage - a full run is roughly 250-300 short calls. The `--limit` flags exist so smoke tests stay cheap.

## Known limitations

- The "real" half of the dataset has a synthetic reply side (see the dataset section above). The honest framing is "real incoming emails, synthetic reference replies," not "real conversations."
- TF-IDF retrieval for RAG is lexical, not semantic, so it can miss a similar past email that describes the same situation in different words. A production version would swap in embedding-based retrieval.
- The human-validation step is one rater (me) rating a ~15-example sample, and in practice it didn't produce a clean, statistically significant answer either way (see the validation section above). It's a real check, honestly reported as inconclusive at this sample size - not a rigorous inter-rater study, and not something to wave around as proof the LLM-judge is correct.
- The generator can still confidently state a wrong specific fact when the correct answer is recent or novel information that only exists in the reference reply and was never available to it (see `syn_internal_hr_5` above). Prompting alone can't close that gap - it needs real retrieval over actual account/policy/project data, not just stylistically similar past emails.

## AI tool usage

The code here - dataset builder, generator, metrics, eval harness, this README - was written by Claude Code in an interactive pair-programming session. I didn't hand-write the implementation. What I was responsible for was directing it and catching what it got wrong.

I set the direction on every design choice up front: Claude API as the LLM, a hybrid dataset (real Enron emails plus synthetic pairs) over pure synthetic or a raw Enron dump, and the rubric weighting for the accuracy metric.

Claude doesn't have an `ANTHROPIC_API_KEY` in its own working environment, so it could only verify the non-API logic directly - dataset parsing, the TF-IDF math, JSON extraction. Every real run - dataset generation, reply generation, LLM-judge scoring - happened on my machine with my own key, which is exactly where two real bugs turned up that dry-run testing had no way to catch: a `temperature` param the model silently rejects, and a response-parsing bug where the model's extended-thinking blocks were being read as the answer instead of the actual text.

After the first full run I read through the actual generated replies rather than just trusting the aggregate score, and the tone felt off to me. That one observation is what led to finding two real problems the numbers alone were hiding: about 7% of dataset records had a silently empty reference reply, and the generator was inventing specific facts - wrong store hours, colleagues who didn't exist - that it had no way to know. Fixing the second issue then surfaced the confident-but-sometimes-wrong vs. honest-but-hedgy trade-off documented in the generator section above. That whole thread started from a tone judgment call, not a metric.

I also did the actual human-validation ratings myself, twice, 15 examples per round, blind to the automated scores - that's genuine human judgment behind those numbers, not simulated.
