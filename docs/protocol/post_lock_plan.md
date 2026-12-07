> Historical record, kept as written during the study (dates DD/MM/YYYY). Paths such as runs/... and configs/...md refer
> to the development repository; in this release the run outputs are in outputs/ (see README.md) and the plan
> documents in docs/protocol/. "Owner" is the study's author.

# Post-lock baselines on benchmark500 (owner's request 30/11/2026, written before any baseline question is run)

benchmark500 was scored on 29/11/2026 (runs/benchmark500_results.md). The owner asked on 30/11 for the baselines needed by the
paper, with both LLMs: no-retrieval + fixed-k, Iter-RetGen + FLARE, Search-R1, TASR / SuRe. These runs come after the lock and
after the v9 results were known. They are **not** part of the registered hypotheses (H1, H2, H3, H3b, v9 − v8), which stay as
scored; every table that shows them says "post-lock, not preregistered". No engine code, prompt or engine configuration is
changed; the v9 / v8 / IRCoT outputs are not rerun.

## Questions, corpus, scoring (same as the decisive test)

- Questions: benchmark500 (configs/samples/{musique,2wiki}_benchmark500.txt for the engine-based runs; for the baseline adapters
  baselines/shared/benchmark500/{musique,2wiki}.jsonl, written by baselines/shared/make_benchmark500_questions.py from IRCoT's
  processed benchmark500 files: musique out 2360bbb850c0260e, 2wiki out b23bd075460b91d9).
- Corpus: each dataset's paragraphs. Engine-based runs use the engine's Qdrant index; the adapters use IRCoT's Elasticsearch BM25
  through IRCoT's retriever server (as on fresh500).
- LLMs: llama3.1:8b-instruct-q8_0 and qwen2.5:7b-instruct-q8_0 (same Ollama, same GPU L4, one request at a time, temperature 0,
  seed 42), selected in the adapters by the environment variable BASELINE_LLM (adapter change of 30/11, recorded in each README).
- Scoring: official EM / F1 with the same gold (MuSiQue answer + aliases; 2Wiki answer + aliases + demonyms) as
  score_benchmark500.py; paired bootstrap 95% CI (10,000, seed 42) and McNemar against v9 for each cell, reported descriptively
  (no new decision rule, no Holm family claimed). Cost: mean prompt tokens, LLM calls, LLM seconds per question.
- Answers are not read before scoring; plumbing is checked on tuning questions (check100 / tasr_calib) first.

## Systems and settings (fixed now)

| system | how it runs | settings |
|---|---|---|
| No-retrieval | engine runner, configs/experiments/noret[_qwen].toml (unchanged since 10/2026) | one call, Self-Ask few-shot examples with their final answers |
| Fixed-k, k = 2 and 4 | engine runner, configs/experiments/fixed_k{2,4}_open_hybrid[_qwen].toml (new: engine_v6_open_hybrid[_qwen] + fixed_hops) | classic Self-Ask (v5 few-shot), exactly k hops, top-5 reranked sentences per hop; the "self_ask" configuration of the trace is the baseline, its single-step branch is excluded from its cost |
| Iter-RetGen | baselines/iterretgen (paper reimplementation, as fresh500) | T = 2, top-5 BM25 paragraphs, 3-shot CoT from the paper |
| FLARE | baselines/flare (official code ec4b06b, as fresh500) | look-ahead 64, θ 0.8, β 0.4, top-2 documents, 8-shot CoT |
| SuRe | baselines/sure (official code 6320590, as fresh500) | N = 10 BM25 passages, K = 2 candidates, zero-shot |
| TASR | baselines/tasr (official code 007d3c3, as fresh500) | five-round traces, AS_m25 rule; calibrator fitted per LLM on baselines/shared/tasr_calib (100 pilot500 questions per dataset, tuning) |
| Search-R1 | to be set up (trained, RL); only Qwen2.5-7B checkpoints exist at 7–8B, so the Llama cell is not applicable | published checkpoint, IRCoT BM25 top-3 paragraphs as its search tool, its own prompt; needs a checkpoint download approved by the owner |

Order on the VM (one method at a time, so time per question is measured cleanly): no-retrieval, fixed-k 2, fixed-k 4,
Iter-RetGen, FLARE, TASR (calibration then benchmark500), SuRe, Search-R1; Llama then Qwen for each; MuSiQue then 2Wiki.
A crash is resumed with the same settings; a bug found during the runs is fixed only if it is a crash or a wrong run setting,
recorded here, and the affected run is redone.

## Amendment 1 (owner 30/11/2026, before any of these runs): two ablations for the paper

| system | how it runs | what it isolates |
|---|---|---|
| Classic Self-Ask, same retrieval | engine runner, configs/experiments/engine_v6_open_hybrid[_qwen].toml (unchanged registered v6 configuration) | the run's "self_ask" configuration is plain Self-Ask (v5 few-shot) with the engine's retrieval; its cascade is engine v6 |
| Logbook with a gate | engine runner, configs/experiments/engine_v9_gate_open_hybrid[_qwen].toml (new: v9 with the single switch unknown_policy = "refuse") | the verifier used as a gate (a used fact not [supported] blocks FINALIZE once, then the Self-Ask answer is withheld) instead of recorded |

Both run after the baselines of the plan, before Search-R1, on benchmark500, both LLMs, both datasets; each configuration is first
run on 2 tuning questions (check100). Reported: EM / F1 of Self-Ask alone and of the cascade, VIRDR, withheld answers, tokens.

## Amendment 2 (owner 30/11/2026, before this run): hidden-status ablation

| system | how it runs | what it isolates |
|---|---|---|
| Logbook with the status hidden | engine runner, configs/experiments/engine_v9_nostatus_open_hybrid[_qwen].toml (v9 + prompt_version = "v8n" + show_fact_status = false) | whether the LLM uses the evidence status: the verifier and the policy are unchanged, only the Facts line shown to the LLM and the prompt (instruction and examples) carry no status labels |

New code (default unchanged): src/engine/hosts/self_ask.py switch show_fact_status (default true) and src/engine/eval/run.py prompt
version "v8n"; prompts configs/prompts/self_ask_v8n_{musique,2wiki}.txt (sha256 0451d85a36aee1b0, 04b8b163a9a0a599) are v8a with the
instruction clause about [supported] and every status label removed. runs/v9_dev/test_v9_switches.py passes with the new code. The code
reaches the VM only after every run of this plan has ended (no code change during a run); 2 tuning questions per configuration and
dataset first, then the v9 test sample, both LLMs, both datasets.

## Amendment 2b (owner 30/11/2026): SuRe dropped

The owner dropped SuRe to save about 7 GPU hours (it does not bear on the main claims). The running chain is not edited: a watcher stops it
when TASR has finished, before any SuRe question is scored, and writes the marker that lets the later chains start. No SuRe result is reported.

## Amendment 3 (owner 30/11/2026, before this run): scale check with a larger LLM

The owner asked to measure a stronger LLM so that the claims do not rest on 7–8B models only. Qwen2.5-14B-Instruct q8_0 (Ollama digest
985c5f25dfe9efc35ddc56609db52f45e66482d3c43da39ee89ab2a9b8c8ffbf, pulled 30/11/2026), MuSiQue part of the v9 test sample only, four
systems: v9 (engine_v9_open_hybrid_qwen14), IRCoT (official code; the instantiated Qwen2.5-7B configuration with the served model
changed, the Qwen2.5 tokenizer being shared across sizes; no new hyperparameter sweep), the gate ablation (engine_v9_gate_open_hybrid_qwen14)
and the hidden-status ablation (engine_v9_nostatus_open_hybrid_qwen14). Runs after amendment 2, 2 tuning questions first (memory check:
the 14B model plus the engine's NLI and reranker on one L4). Reported as a scale check, not part of the registered hypotheses.

## Amendment 4 (owner 30/11/2026, before any extraction call): answer extraction for every baseline

Observed first (Iter-RetGen, scored 30/11 12:25 UTC): with Qwen2.5-7B the paper's 3-shot prompt is not followed (numbered reasoning, only
49/500 MuSiQue generations contain "So the answer is"), so the adapter's last-line fallback gives EM 0.000 while accuracy (gold contained)
is 0.244. The owner chose to add one answer-extraction step for every baseline rather than report the format failure alone.

Rule (baselines/shared/extract_answers.py, sha256 4a35ad915d56af8d, prompt sha256 aeb215a60a0083d5), applied to the saved outputs after a
baseline has finished; no baseline is rerun or changed:
- trigger: the system's answer marker ("answer is") is missing from its generation, or its answer is empty or longer than ten words;
- one call to the baseline's own LLM (chat template, temperature 0, seed 42, at most 40 new tokens) with a fixed prompt that asks for
  the final answer stated in the reasoning, or "unknown";
- the first line, cut at the first sentence end, replaces the answer only if it is non-empty, at most ten words and not "unknown".
Gold answers are never read. Same idea and bound as Logbook's own answer completion (one short call, at most ten words).

Applies to Iter-RetGen, FLARE and Search-R1 (generation text available); TASR and IRCoT are checked when their outputs are in (IRCoT's
locked scoring for the accuracy hypothesis is not changed; an extracted IRCoT, if computed, is secondary). Both numbers are reported:
the system's own answer and the extracted answer; extraction calls are counted in the baseline's cost. The extraction runs on the VM's
Ollama while the chain continues; it only queues behind the running baseline (same model loaded), so the running baseline's answers and
prompt tokens are unaffected, but its LLM seconds during those minutes may be slightly inflated (noted with the timings).

## Amendment 5 (owner 04/12/2026, before any of these runs): Logbook with IRCoT's retriever

Reason: a reviewer of the research report asked whether Logbook's advantage over IRCoT comes from the retriever (IRCoT reads
IRCoT's BM25 paragraphs; Logbook fuses E5 and the same BM25, then reranks sentences). A gold-page coverage count on the saved
test traces (04/12, title level) gave MuSiQue 65.5 / 62.3% for IRCoT against 80.8 / 81.4% for Logbook (Llama / Qwen) and 2Wiki
94.8 / 92.2% against 96.0 / 97.3%, so the evidence the two systems read differs on MuSiQue. The owner chose to run Logbook with
IRCoT's retriever rather than IRCoT with Logbook's (no IRCoT adapter change, no new IRCoT sweep).

| system | how it runs | what it isolates |
|---|---|---|
| Logbook, IRCoT's BM25 | engine runner, configs/experiments/engine_v9_open_bm25[_qwen].toml (sha256 0118fdbc60bc71dc, bedc8192320c0181): the locked engine_v9_open_hybrid[_qwen] with the single change [retrieval] method = "bm25_open" | the first-stage paragraph retriever: IRCoT's Elasticsearch BM25 index and query, its first 50 paragraphs, instead of E5 + BM25 fusion; sentence scoring with E5, the cross-encoder rerank, prompts, verifier, policy and selection are unchanged |

No engine code or prompt changes (bm25_open is an existing retriever path). Questions, corpus, LLMs, Ollama, GPU and scoring as
above; the v9 test sample, both LLMs, both datasets, Llama then Qwen, MuSiQue then 2Wiki. First 2 tuning questions per
configuration and dataset, with the per-hop outputs read (retrieval method in the trace is bm25_open, evidence present) before
the test questions. Reported descriptively against Logbook (hybrid) and IRCoT: EM / F1 of the full system and of the chain alone,
paired bootstrap 95% CI and McNemar, prompt tokens, LLM calls, LLM seconds, and gold-page coverage of the evidence read. No new
decision rule. Reading fixed now: if Logbook with BM25 stays within the interval of Logbook (hybrid) and is not below IRCoT, the
retriever does not explain the comparison; if it falls to IRCoT's level, the paper says the advantage comes from retrieval.

## Amendment 6 (owner 04/12/2026, before any of these runs): traceability-block and verifier ablations

Reason: a strict review of the paper draft (paper-acl27/phan-bien-gat.md, W2) found that the paper describes two pre-stop checks,
a structural one (the answer must be the object of the last answering hop's fact; deterministic, blocks FINALIZE once) and an
evidential one (the NLI status of each fact; recorded, not blocking), but measures only the second (gate and hidden-status
ablations). Two ablations are added so that each component claimed in the paper has a measurement.

| system | how it runs | what it isolates |
|---|---|---|
| Logbook without the traceability block | engine runner, configs/experiments/engine_v9_notrace_open_hybrid[_qwen].toml (sha256 8602d42ec198450b, d1e89c766beeb8b3): the locked engine_v9_open_hybrid[_qwen] with the single change [host.multi] max_missing_refusals = 0 | blocking on the structural check: an untraceable FINALIZE is no longer refused with the Missing line; it is still checked and marked untraceable, so the cascade's traceability fallback (facts3) and the agreement rule are unchanged |
| Logbook without the fact verifier | engine runner, configs/experiments/engine_v9_noverifier_open_hybrid[_qwen].toml (sha256 6e163ff27b2df08c, 44f99215f9e9e160): the hidden-status ablation of amendment 2 (prompt v8n, show_fact_status = false) plus the new switch [host.multi] fact_status = false | the fact verifier as a whole: no evidence status is computed (every fact "not_checked"), so no fact is re-retrieved, no conflicting fact blocks FINALIZE and no answer is withheld for evidence; the hop sentence scoring (supporting sentence), the structural check, the cascade and its answer verifier are unchanged |

New code (default unchanged): src/engine/hosts/self_ask.py switch fact_status (default true; false requires show_fact_status = false
and unknown_policy = "verify", otherwise the host refuses to start), file sha256 1d90693b20df4c07. Tests: the new
runs/v9_dev/test_amendment6_switches.py (sha256 b9fee389ff74d042; scripted LLM, retriever and NLI: the untraceable FINALIZE is
refused under v9 and not under the ablation but still marked untraceable; with fact_status = false no fact NLI, no re-retrieval,
no labels, the answer kept; v9 defaults unchanged; invalid combinations refused) and runs/v9_dev/test_v9_switches.py both pass.
No prompt is new (v8n is amendment 2's).

Questions, corpus, LLMs, Ollama, GPU and scoring as above; the v9 test sample, both LLMs, both datasets; order: traceability
ablation then verifier ablation, Llama then Qwen, MuSiQue then 2Wiki. The code reaches the VM only when no run is active. First
2 tuning questions (check100) per configuration and dataset, with the per-hop outputs read before the test questions (no
"missing_refusal" in the traceability ablation, untraceable answers still marked; every status "not_checked", no Facts labels and
no "verifications" in the verifier ablation). Expected cost about 2.2 GPU hours per configuration and dataset on the L4 (as the
amendment 5 runs), about 18 hours in all. No 14B runs.

Reported descriptively (post-lock, marked as such), each ablation against Logbook (locked v9 run): EM / F1 of the full system and
of the chain alone, paired bootstrap 95% CI (10,000, seed 42), exact McNemar with Holm over the four settings of that ablation,
chain coverage and accuracy on answered questions, prompt tokens, LLM calls, LLM seconds; for the traceability ablation also the
share of chain answers marked untraceable and their EM, and how often the cascade then falls back to single-step; for the verifier
ablation also the difference from the hidden-status ablation (what the verifier's actions add beyond the labels). No new decision
rule. Readings fixed now:
- Traceability block: if removing it lowers EM (full system or chain) with the interval below zero in some setting and no setting
  significantly above, the paper keeps "block on the structural check". If every interval contains zero, the paper says the block's
  effect on accuracy is not detectable on 500 questions, reports what it changes (untraceable answers, calls, fallbacks) and does
  not claim that blocking on it raises accuracy. If removing it raises EM significantly in some setting, the paper says so and
  drops the recommendation to block on it.
- Fact verifier: if EM stays within Logbook's interval in every setting, the paper says the verifier's contribution is the recorded
  status (selective answering by status, Appendix tab:selective), not accuracy, and does not claim the verifier raises EM. If EM
  drops with the interval below zero in some setting, the paper says the verifier also helps accuracy through its actions
  (re-retrieval, refusal of conflicting facts). If EM rises significantly, the paper says the verifier costs accuracy and its value
  is the status alone.

## Amendment 7 (owner 05/12/2026, before any of these numbers were computed): oracle routing over the baselines

Reason: the supervising lecturer suggested a routing mechanism between the baselines. Routing picks, per question, which method
answers it (as Adaptive-RAG does with a trained classifier). Training a router is a new experiment and is not done; this amendment
only measures, from the saved test-sample predictions, how much the baselines complement each other and where Logbook stands.
No model call, no new run, no router fitted, no rule derived from these numbers.

Pools, per setting (2 LLMs x 2 datasets, the v9 test sample, 500 questions each), with the predictions exactly as reported in the
paper's main table (IRCoT after its first-sentence cut; Iter-RetGen and FLARE after amendment 4's answer extraction):
- main-table baselines: no retrieval, TASR, Iter-RetGen, FLARE, IRCoT, and Search-R1 (Qwen only);
- all baselines: the above plus fixed-k=2, fixed-k=4 and plain Self-Ask (same retriever; its Self-Ask answer, as in the ablation table).
Scoring as above (official EM with aliases and demonyms). Reported descriptively (post-lock, marked as such):
- oracle EM of each pool (a question counts if any member is right), with and without Logbook;
- best single baseline per setting and Logbook's EM; the share of the pool oracle's questions that Logbook gets right;
- questions only Logbook gets right, questions some baseline gets right but Logbook does not, and questions no system gets right;
- for each system, the questions only it gets right within the all-baselines pool plus Logbook;
- Logbook's own two-branch oracle (one-pass or chain right) for comparison;
- the same counts split by question type from the gold metadata (MuSiQue: 2, 3, 4 hops from the question id; 2Wiki: its type field),
  description only.
No significance test is claimed for oracle numbers (they are upper bounds, not systems). Reading fixed now: if the main-table
pool oracle exceeds Logbook by a wide margin, the reports say the baselines are complementary and a router over them has headroom
that this study did not test; whatever the size, the reports do not claim that Logbook routes better than a trained router.
Script: runs/v9_dev/score_oracle_routing.py -> runs/oracle_routing_scores.json.

## Amendment 8 (owner 05/12/2026, before the samples are drawn): exploration set and new held-out samples

Reason: to save GPU time and cost, the owner allowed the v9 test sample (benchmark500, both datasets) to be read and used as the
exploration set for work that combines existing methods (following the oracle-routing analysis). A design built on it can no
longer be tested on it, so a new held-out sample per dataset is drawn now, before any such design exists.

Who reads what:
- benchmark500: exploration. Its questions, traces and per-question outcomes may be read. Numbers already reported on it stay as
  they are (the locked v9 test); numbers of any new design on it are development numbers and are labelled so.
- heldout500 (new, configs/samples/<dataset>_heldout500.txt): sealed. Only question ids are written and nothing about its questions
  is printed; it is opened once, for the final test of a design locked beforehand (with its own dated amendment).

MuSiQue (dev, answerable, 2,417 questions). The whole dev set was run and scored in aggregate during development (dev1000,
dev1000b, dev1000c), so "unseen" here means never read, not never run; the reports say so. Excluded:
1. as for benchmark500: IRCoT's demonstrations and dev tuning questions, and questions sharing a single-hop component with a few-shot
   example;
2. benchmark500, final500 (the v8 decisive test, error-analysed) and ircot500 (error-analysed during engine v6);
3. every question found read by runs/v9_dev/scan_read_dev.py (runs/read_dev_scan.json): its full text or its id (original or engine)
   appears in a Claude Code transcript of this project (subagents included), a Codex session, or a human-facing project document;
   or at least half of its words appear in matched 8-word windows (questions printed cut short, and variants sharing a
   sub-question with a printed question). Claude Code projects outside do-an and the desktop agent sessions were checked and hold
   no MuSiQue text;
4. a question whose normalised text equals that of an excluded question; among identical texts left, only the first id is kept.
Quality checks, from the dataset files only: non-empty answer; the number of supporting paragraphs equals the hop count; every
supporting paragraph is in the open corpus (title + text). Failures are excluded and counted.
Draw: 500 questions in the question-type proportions of the whole dev set (the benchmark500 quotas: 2hop 259, 3hop1 117, 3hop2 40,
4hop1 51, 4hop2 13, 4hop3 20), random.Random("42|musique|heldout500|<type>").sample over the sorted pool. No model output, score
or difficulty estimate is used.
Not possible, reported as a limitation: MuSiQue dev builds its questions from a shared pool of single-hop questions. A sample in
which no question shares a single-hop component with benchmark500, or with another sampled question, cannot meet the quotas (a
greedy draw reaches about 340 of 500, nearly all 2-hop). Held-out questions may therefore share a sub-question with exploration
questions. Fixed now: the final test also reports accuracy separately for held-out questions that do and do not share a
single-hop component with benchmark500 (descriptive).

2WikiMultihopQA (dev, 12,576 questions). Excluded: IRCoT's demonstrations and dev tuning questions; every earlier dev sample
(dev1000, dev1000b, dev1000c, ircot500, confirm500, fresh500, final500, benchmark500); questions whose full text or id appears in
the same records (full text only: 2Wiki questions follow templates, so partial windows would flag unrelated questions); duplicates
of excluded texts. Quality checks: non-empty answer; supporting-fact titles present in the question's context; non-empty evidence
triples; supporting paragraphs in the open corpus. Draw: type proportions of the whole dev set, random.Random("42|2wiki|heldout500|<type>").

Lock: ids file and meta (exclusion counts, quality failures, quotas, seeds, sha256 of the ids file and of the scan result).
Limitation stated in the reports: reading outside these records (a question translated or paraphrased in a message, or seen on
screen) cannot be detected. Script: runs/v9_dev/draw_heldout500.py.

## Log

- 30/11/2026: plan written; adapters given BASELINE_LLM; fixed-k open-corpus configs added; benchmark500 question files written.
- 30/11/2026 12:40 UTC: amendment 4 written (answer extraction), before any extraction call.
- 30/11/2026 17:40 UTC: extract_answers.py fixed before any FLARE extraction call (0 calls had been made): FLARE outputs have no "pred"
  field, so the script treated every FLARE answer as empty and would have called the LLM on all 500; it now reads FLARE's own answer
  (text after "answer is" in the first paragraph), exactly as score_postlock.py and FLARE's evaluation do. Rule and prompt unchanged;
  script sha256 4a35ad915d56af8d -> 2ba2657320d80d97 (Iter-RetGen results, which have a "pred" field, are unaffected).
- 02/12/2026 11:17 UTC, amendment 3 (Qwen2.5-14B, MuSiQue): the v9 run stopped at 477/500 on CUDA out-of-memory. Qwen2.5-14B q8_0
  in Ollama holds about 16 GB of the L4's 22 GB, and for 23 questions with long evidence the engine's NLI / reranker needed another
  640–770 MB; a retry failed on the same questions, so the error is deterministic. Treated as a crash under the plan (resume with the
  same settings, record it here). Owner chose (02/12, option A) to finish the questions that run out of memory with the engine models
  that read ENGINE_DEVICE (NLI, reranker) on the CPU; the open retriever's E5 query encoder does not read it and stays on the GPU,
  so retrieval is computed as in the GPU pass; the LLM, prompts, configuration and sample are unchanged. Not chosen:
  num_ctx 8192 (a different LLM setting, rerun of all questions) and scoring 477 questions (drops the long-evidence questions). The
  same rule applies to the gate and hidden-status 14B runs: GPU pass first, the questions left by out-of-memory errors on the CPU.
  Script ~/run_postlock4b.sh on the VM (run_vm14.sh unchanged). Reported with the scale check: which questions ran on the CPU.
- 02/12/2026 12:59 UTC, amendment 3: the v9 14B run finished (500; questions after the out-of-memory stop on the CPU path above).
  IRCoT 14B stopped at its first call: the qwen14 configuration was the instantiated Qwen2.5-7B one unchanged, so its model_name
  ("tokenizer/Qwen2.5-7B-Instruct") did not match the served Qwen2.5-14B-Instruct and IRCoT's own server check refused. A wrong run
  setting, fixed as amendment 3 describes ("served model changed, the Qwen2.5 tokenizer being shared across sizes"): the 7B
  tokenizer files copied to tokenizer/Qwen2.5-14B-Instruct and both model_name entries renamed; nothing else in the configuration
  changed (config sha256 60208e35767f06cb -> 94318fe30a5e3641; old copy ~/runs_vm/postlock/ircot_qwen14_config.before.jsonnet).
  No IRCoT 14B prediction existed before the fix. Resumed with ~/run_postlock4c.sh (IRCoT, then gate and hidden status).
  13:02 UTC: the next start stopped at IRCoT's model-name whitelist (commaqa/models/llm_client_generator.py lists the served models;
  the adapter had added Meta-Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct). "Qwen2.5-14B-Instruct" added in the same way, nothing
  else changed (file sha256 412f97a0013e5d04 -> ba795f6856503b59). Still no IRCoT 14B prediction before the fix; chain restarted.
- 03/12/2026 (22:25-23:15 UTC), amendment 3: IRCoT 14B finished (500 predictions, 22:25). The gate 14B GPU pass then stopped at its
  first question on out-of-memory: the 14B model was still resident in Ollama from IRCoT (18.2 GB, loaded while the GPU was free),
  so the CPU finish took over all 500 questions (~130 s per question). A run setting, not a code or configuration change: that pass
  was stopped after 13 questions (kept; ids in ~/runs_vm/postlock/cpu_path_gate_qwen14_first13.txt), the Ollama model unloaded,
  and ~/run_postlock4d.sh resumed the gate and hidden-status runs with the model unloaded before each GPU pass, so the engine models
  load first as in the Logbook 14B run. Same experiments, settings and option-A CPU finish. IRCoT 14B scored with
  runs/v9_dev/score_ircot_qwen14.py (same cut and scorer as IRCoT 7B; the one call logged at 12:59 is excluded from its cost).
- 03/12/2026, description correction (no change to any run, score or decision rule): v9_design.md section 5 says the MuSiQue
  benchmark500 questions overlap dev1000 by 182. Checked again: MuSiQue's answerable dev set (2,417 questions) is covered by the three
  October dev samples dev1000, dev1000b and dev1000c, so all 500 MuSiQue benchmark500 questions were in one of them (182 + 231 + 87),
  i.e. scored by engines v3/v4. None was run with v9 or used in its design. 2Wiki benchmark500 overlaps no earlier sample. Papers and
  reports state the full overlap.
- 04/12/2026: amendment 5 written (Logbook with IRCoT's BM25), configs engine_v9_open_bm25[_qwen].toml added; no run yet.
- 04/12/2026 04:35–04:43 UTC (L4): tuning check100, 2 questions per config and dataset; per-hop outputs read (retrieval method
  bm25_open+rerank, 5 sentences per hop, statuses, re-retrieval and selection as in Logbook-hybrid; no errors). 04:43 UTC: full
  benchmark500 started, order Llama MuSiQue, Llama 2Wiki, Qwen MuSiQue, Qwen 2Wiki.
- 04/12/2026 (owner, before any amendment 5 result): no reranker-off run. The E5 sentence scoring and the cross-encoder are
  part of Logbook's design (the NLI verifier works on sentences); papers state that amendment 5 equalises the candidate pool
  (IRCoT's index, query and top-50 paragraphs), not the sentence selection, and that the token saving comes partly from it.
- 04/12/2026 06:05 UTC (owner, after seeing interim numbers on 285 of 500 Llama MuSiQue questions): presentation order only.
  The main contrast reported is Logbook-BM25 minus IRCoT (same retriever); Logbook-BM25 minus Logbook-hybrid is secondary (what
  the retriever adds). The pre-fixed reading above is unchanged.
- 04/12/2026 13:29 UTC: amendment 5 runs finished (4 x 500 questions, 0 errors; traces in runs/vm_postlock/
  engine_v9_open_bm25[_qwen]_benchmark500/), scored by runs/v9_dev/score_bm25_retriever.py -> runs/bm25_retriever_scores.json.
  Logbook-BM25 minus IRCoT, EM [95% CI], Holm over 4: Llama MuSiQue -0.2 [-4.8, +4.4] p_Holm 1; Llama 2Wiki +2.4 [-1.6, +6.4]
  0.88; Qwen MuSiQue +11.4 [+7.2, +15.6] 6.7e-7; Qwen 2Wiki +0.4 [-4.4, +5.2] 1. Logbook-BM25 minus Logbook-hybrid: -1.6, +2.2,
  -1.8, -2.0, every interval contains zero (p_Holm 0.66). Prompt tokens 35-47% of IRCoT's. Pre-fixed reading: Logbook-BM25 lies
  within Logbook-hybrid's interval and is not significantly below IRCoT in any setting (lowest point estimate -0.2, Llama
  MuSiQue), so the retriever does not explain the result.
- 04/12/2026: amendment 6 written (traceability-block and verifier ablations); switch fact_status added to self_ask.py (default
  unchanged) with runs/v9_dev/test_amendment6_switches.py; configs engine_v9_notrace_open_hybrid[_qwen].toml and
  engine_v9_noverifier_open_hybrid[_qwen].toml added; both switch tests pass; no run yet.
- 04/12/2026, after amendment 6 was written and before any of its runs (owner asked whether these ablations had run before): checked.
  Not run on any sample with the v9 engine. Post-lock runs so far: plain Self-Ask and gate (amendment 1), hidden status
  (amendment 2), 14B (amendment 3), BM25 retriever (amendment 5). Closest earlier evidence: the v8 development ladder of 25/11
  (configs/v8_dev_changes.md; v7probe50 tuning, 50 questions per dataset, Llama only, cumulative): A1 -> A2 added the
  traceability check and its refusal (2Wiki 0.70 -> 0.70, MuSiQue 0.46 -> 0.48); no run has removed the fact verifier alone.
  Read from the locked Logbook test traces (descriptive, no run): the traceability refusal fired on 39 / 31 / 19 / 9 questions
  (Llama MuSiQue, Llama 2Wiki, Qwen MuSiQue, Qwen 2Wiki); the refused answer is right on 5 / 13 / 2 / 6 of them and the chain's
  answer after the refusal on 7 / 9 / 3 / 4, i.e. stopping instead would move chain EM by about -0.4 / +0.8 / -0.2 / +0.4 points
  (raw refused answer, before answer-form control). Verifier actions in the same traces: conflicting overrides 51 / 23 / 53 / 22,
  withheld answers 60 / 18 / 62 / 21; re-retrieval (148 / 37 / 175 / 49 questions) changes statuses only, never the answer.
  Amendment 6 and its fixed readings are unchanged.
- 04/12/2026, owner chose an offline replay before any amendment 6 run: runs/v9_dev/replay_amendment6.py -> runs/replay_amendment6.json
  (descriptive, no model call). The real Self-Ask host and cascade run with the ablation configs while the LLM, retriever and NLI
  return what the saved traces recorded for the same input (prompt sha256, follow-up, hypothesis); a question needing an input never
  recorded (new prompt, arbiter over different evidence) is undetermined, kept at its saved answer and bounded both ways. Identity
  check: the locked configs over their own traces reproduce 4,000 / 4,000 saved answers (Logbook and hidden status, 4 settings).
  Traceability block off (over Logbook traces), full-system EM change [95% CI], p_Holm over 4: Llama MuSiQue -0.6 [-1.4, 0.0] 1;
  Llama 2Wiki +0.4 [0.0, +1.0] 1; Qwen MuSiQue 0.0 1; Qwen 2Wiki 0.0 1; chain -0.4 / +0.8 / 0.0 / +0.4 (all p_Holm >= 0.5);
  undetermined 12 / 5 / 9 / 1 questions, bounds within [-1.4, +1.4]; prompt tokens -1 to -3%. Reading fixed in amendment 6:
  every interval (Holm) contains zero, so the block's effect on accuracy is not detectable on 500 questions; the paper does not
  claim that blocking on the structural check raises accuracy.
  No fact verifier (over hidden-status traces), full-system EM change vs Logbook: +0.6 [-2.0, +3.2], -1.8 [-3.8, +0.2],
  -1.0 [-3.6, +1.6], -0.6 [-3.0, +1.8], all p_Holm >= 0.54; chain +0.6 / -0.8 / +0.8 / 0.0; against hidden status +0.2 / -0.4 /
  +0.8 / -0.2; undetermined 32 / 7 / 27 / 4 (mostly a new arbiter call), bounds of the full change [+0.2, +6.6], [-2.2, -0.8],
  [-1.8, +3.6], [-0.8, 0.0]; prompt tokens -5 to -11%. Reading fixed in amendment 6 (provisional while the undetermined questions
  are unresolved): EM within Logbook's interval in every setting, so the verifier's contribution is the recorded status, not
  accuracy. Whether to run the GPU runs of amendment 6 is the owner's decision.
- 04/12/2026 (owner asked whether tracing the answer for the selection helps; descriptive replay, no run, not part of amendment 6):
  the cascade's two uses of the traceability check (agreement_pick = "provenance" and fallback = "facts3") replaced by the v8 rules
  (agreement keeps single-step; an unmapped disagreement falls back to single-step), applying engine.hosts.controller.outcome to the
  locked Logbook test traces. Exact: every input is recorded and no new LLM call is needed (identity check 2,000 / 2,000). Full-system
  EM change [95% CI], b/w, exact McNemar p: Llama MuSiQue -1.0 [-3.0, +1.0] 10/15 p 0.42; Llama 2Wiki -3.6 [-5.4, -1.8] 2/20
  p 1.2e-4; Qwen MuSiQue -2.4 [-4.4, -0.6] 5/17 p 0.017; Qwen 2Wiki -8.4 [-11.0, -5.8] 2/44 p 3.1e-11 (Holm over 4: 0.42, 3.6e-4,
  0.034, 1.2e-10). Using the traceability record to choose the answer helps; blocking on it (amendment 6 replay) does not.
- 04/12/2026 14:37–14:44 UTC (L4, new external IP after a VM restart; Qdrant / Elasticsearch restarted with run_vm.sh services after
  a first check failed on connection refused): amendment 6 verifier ablation, tuning check100, 2 questions per config and dataset;
  per-hop outputs read (every status not_checked, no verifications, no labels in the prompt, no errors). Owner chose to run the
  verifier ablation only (the traceability ablation is settled by the replay). Full benchmark500 started, order Llama MuSiQue,
  Llama 2Wiki, Qwen MuSiQue, Qwen 2Wiki.
- 04/12/2026, correction to the previous entry (owner asked whether the selection gain only reflects trusting the chain's answer):
  a second exact replay keeps the v9 rules but treats every Self-Ask answer as traceable ("always prefer Self-Ask" in the same two
  places). Full-system EM change vs Logbook: +0.4 / 0.0 / 0.0 / 0.0 (F1 +0.3 / 0.0 / 0.0 / 0.0). So the traceability test itself
  almost never decides the choice; the gain of the previous entry (EM -1.0 / -3.6 / -2.4 / -8.4 under the v8 rules; F1 -1.6 /
  -1.9 / -1.4 / -5.0) comes from preferring Self-Ask's answer over single-step's on containment agreements and unresolved
  disagreements. The previous entry's last sentence ("using the traceability record to choose the answer helps") is withdrawn.
- 04/12/2026 14:44 – 22:41 UTC (L4): amendment 6 verifier ablation, benchmark500, four settings finished (500 questions each,
  0 errors, every hop status not_checked); traces copied to runs/vm_postlock/engine_v9_noverifier_open_hybrid[_qwen]_benchmark500,
  VM stopped after the copy. Scored 05/12/2026 by runs/v9_dev/score_noverifier.py -> runs/noverifier_scores.json (descriptive,
  post-lock). Full-system EM change vs Logbook [95% CI], b/w, p_Holm over 4: Llama MuSiQue +1.6 [-1.0, +4.2] 26/18 0.87; Llama
  2Wiki -1.6 [-3.8, +0.6] 11/19 0.80; Qwen MuSiQue -1.0 [-3.8, +1.6] 21/26 1; Qwen 2Wiki -0.6 [-2.8, +1.6] 15/18 1. Chain alone
  +2.0 [-0.8, +4.8], -0.6 [-3.2, +2.0], +1.4 [-1.6, +4.4], +0.2 [-2.0, +2.6], all p_Holm >= 0.88. Offline replay (same entry above)
  full +0.6 / -1.8 / -1.0 / -0.6: same sign in every setting, within 1.0 point. Reading fixed in amendment 6: EM within Logbook's
  interval in every setting, so the verifier's contribution is the recorded status, not accuracy; the paper does not claim the
  verifier raises EM. Against the hidden-status ablation (what the verifier's actions add beyond the labels): full +1.2 / -0.2 /
  +0.8 / -0.2 (all p_Holm >= 0.84); chain +3.2 [+1.6, +5.0] 17/1 p_Holm 0.0006, +1.2 [+0.4, +2.2] 6/0 0.06, +2.8 [+1.2, +4.6] 16/2
  0.004, +0.8 [+0.2, +1.6] 4/0 0.13: the verifier's withholding makes the chain abstain on some questions it would answer
  correctly; chain coverage (score_selective.py definition) no verifier 96.0 / 99.6 / 100 / 100 against Logbook 83.6 / 95.8 / 87.6
  / 95.8, EM on answered 31.5 / 65.9 / 31.2 / 62.8 against 33.7 / 69.1 / 34.0 / 65.3. The cascade answers withheld questions with
  the single-step reader, so the full system barely moves. Prompt tokens -5 to -11% (14,650 / 12,092 / 15,208 / 13,398 against
  16,519 / 12,885 / 17,169 / 14,031), LLM calls -0.1 to -0.4 per question.
- 05/12/2026 (descriptive, no run, owner asked what the status is good for): runs/v9_dev/score_signal.py -> runs/signal_scores.json.
  Logbook's answered chain answers split by status and by agreement with the single-step answer (controller.agreement_kind).
  EM verified / unverified: 40.1 / 23.6, 73.0 / 25.6, 46.8 / 20.8, 67.7 / 50.0 (verified share 61 / 92 / 51 / 87%). EM agree /
  disagree: 47.8 / 27.0, 83.6 / 55.5, 53.4 / 27.0, 83.0 / 54.0 (agree share 33 / 48 / 26 / 39%). Within disagreements, verified /
  unverified: 35.2 / 15.8, 60.7 / 14.3, 41.2 / 14.2, 57.2 / 34.1. Agreement is the sharper signal; the status covers more answers
  and still separates right from wrong where the branches disagree. No selection rule is derived from this (descriptive only).
- 05/12/2026: amendment 7 written (oracle routing over the baselines, offline, descriptive); no number computed yet.
- 05/12/2026: amendment 7 computed by runs/v9_dev/score_oracle_routing.py (sha256 66886937b3c3f7e6) -> runs/oracle_routing_scores.json; per-system
  EM matches the paper's main table. Logbook / best single baseline / main-table oracle / all-baselines oracle (EM): Llama MuSiQue
  31.2 / 31.8 (FLARE) / 46.8 / 56.2; Llama 2Wiki 68.4 / 68.2 (IRCoT) / 84.6 / 88.2; Qwen MuSiQue 32.4 / 28.4 (Search-R1) / 42.6 / 47.2;
  Qwen 2Wiki 62.0 / 59.6 (IRCoT, Search-R1) / 82.6 / 85.0. Logbook gets 51-76% of the all-baselines oracle's questions (55-78% of the main-table oracle's); the all-baselines oracle exceeds Logbook by 14.8-25.0 points; questions
  only Logbook gets right 13 / 7 / 30 / 5, questions some baseline gets right and Logbook does not 138 / 106 / 104 / 120. Caveat:
  2Wiki comparison questions have two candidate answers, so a union of nine systems reaches 99-100% there almost by chance.
  Pre-fixed reading: the baselines are complementary and a router over them has headroom this study did not test; no claim that
  Logbook routes better than a trained router.
- 05/12/2026 (owner asked where the reports' "about 11 points" alias effect came from; no source was found): strict scoring added,
  runs/v9_dev/score_strict.py -> runs/strict_scores.json (main answer only vs official answer + aliases, + demonyms for 2Wiki;
  same predictions as the main table; descriptive). Gap for methods with retrieval: 2Wiki 5.2-7.6 points (Logbook 7.2 / 6.8),
  MuSiQue 1.8-4.4 (Logbook 4.4 / 3.8); the order between Logbook and IRCoT is unchanged. Reports now cite these numbers.
- 05/12/2026, amendment 8: held-out samples drawn (runs/v9_dev/draw_heldout500.py). History scan (runs/v9_dev/scan_read_dev.py, 40
  Claude Code transcripts, 59 Codex files, 185 documents): MuSiQue dev 134 questions seen in full text or by id, 93 more by half
  their words; 2Wiki dev 123 seen. MuSiQue heldout500: excluded 1,399 in benchmark500/final500/ircot500, 60 more read, 6 duplicate
  texts, 0 quality failures; pool 952 (4hop2 22 for a quota of 13, 4hop3 28 for 20); 328 of the 500 share a single-hop component
  with benchmark500 and 325 with another sampled question; every question was in dev1000/dev1000b/dev1000c (aggregate scores only).
  sha256 58d8294e3ab6f71a. 2Wiki heldout500: excluded 4,868 in earlier samples, 5 more read; pool 7,703; overlaps no other sample;
  sha256 7ff332ba2c965713. No question text was printed while drawing. Note: during the scan check, 15 MuSiQue dev questions were
  printed in this session to inspect partial matches; the rescan before the draw counted them as read, so they are excluded.
