> Historical record, kept as written during the study (dates DD/MM/YYYY). Paths such as runs/... and configs/...md refer
> to the development repository; in this release the run outputs are in outputs/ (see README.md) and the plan
> documents in docs/protocol/. "Owner" is the study's author.

# Engine v9: design, development plan and acceptance criteria (revision 3 after the expert's second review, 27/11/2026; pending the owner's approval)

Owner, 27/11/2026: "ghi vào báo cáo phát hiện vấn đề này đi, huỷ loại bỏ sạch sẽ các baseline phụ, rút 500 dev mỗi bộ đặt tên
benchmark500, thiết lập v9 cuối cùng khắc phục lỗ hổng". Engine v8 is final500's registered engine and stays unchanged as a
milestone. Revision 2 follows the expert's review (owner, 27/11): C1 keeps the original candidate and has a fallback; C2
separates exact agreement from containment overlap; a factorial ablation separates the effect of each change; cost and flips are
reported in full; benchmark500's status is disclosed. Revision 3 (second review): exact agreement without provenance gets its own
route; C1's validity also uses the existing answer-form check; every agreement decision is logged; check100 is verified disjoint
from every evaluation sample; factorial effects are defined; the items locked before benchmark500 are listed. v9 is the last version of this round of fixes for model-induced failures:
after its decisive test the results are frozen; no further heuristic is added for newly seen errors.

## 1. The hole: model-induced output distribution shift and downstream selection bias (found on final500 with Qwen, after scoring;
research report 7.5)

Changing the LLM changed the output distribution the engine relies on (a parser failure) and, through it, the engine's choice
between branches (a decision-policy failure), in two independent ways:

- A, output-format shift (parser failure). The single-step prompt asks for one reasoning sentence then "So the final answer is: X" on the same
  line; without the marker the whole line is taken as the answer. Missing on final500: Llama 24 / 14 of 500 (MuSiQue / 2Wiki,
  4.8% / 2.8%), Qwen 283 / 209 (56.6% / 41.8%). The answer is then a sentence or a list ("Based on the evidence provided, Amiga
  World was published first.", "Gie, 1970"); first-sentence extraction and the shortening call (more than 10 words) miss it.
- B, downstream selection bias (decision-policy failure). Rule D1's agreement step treats equal answers and containment (one answer inside the other) alike
  and keeps single-step's answer. With Qwen on 2Wiki, 29 + 4 questions that Self-Ask had right were lost this way; the arbiter's
  token-F1 mapping lost 26 more, plausibly through the same long single-step answers.

The hole existed in v6 (Qwen 2Wiki fresh500: 14 agreement losses) but was masked by a weak Self-Ask; v8 was developed and accepted
with Llama only. Not a reasoning failure of Qwen: Self-Ask alone with Qwen equals IRCoT on final500 2Wiki (0.604 vs 0.606).

## 2. Changes (general; no dataset, question-type or answer-convention rule)

### C1 conditional answer completion (output protocol)
`[host.single] answer_completion = true`, `hosts/direct.py`.
- Trigger: the single-step answer line lacks "So the final answer is:". Otherwise nothing changes (no second call).
- Call: the engine appends the marker after the generated line; the same LLM writes the answer (stop at newline, at most 40
  tokens), as Self-Ask's state_final already does. At most one completion call per question.
- Validity (a format check, not a correctness check): the completion is cut at the first prompt marker and to its first sentence
  (the existing answer extraction), and is valid when non-empty, at most 10 words (the existing answer-form limit) and of the
  form the question asks for (answer_rules_v6.form_ok, the existing syntax rules). Valid: the completed answer is used and goes
  through the usual answer-form control. Otherwise: status COMPLETION_FAILED, the original candidate (the whole line, exactly as
  in v8) is kept, never emptied, and no second completion call is made. A kept long candidate can still bias agreement and the
  arbiter: C1 is not assumed to remove all selection bias.
- Logged per question (`single.answer_completion`): raw_single_output, triggered, completion_output, status,
  candidate_before_completion, final_extracted_answer; the call itself is in `single.calls` (kind direct_final_answer).

### C2 provenance-aware agreement selection (selection policy)
`[host] agreement_pick = "provenance"`, `hosts/controller.py` (`agreement_kind`, `provenance_ok`, `disagreement_v6`).
- EXACT_AGREEMENT (equal after normalisation) and Self-Ask's answer traceable and of the asked type: Self-Ask's answer (route
  agreement_exact). EXACT_AGREEMENT without that provenance: the common answer is kept as in v8 (single-step's string) on its own
  route agreement_exact_unproven, without claiming provenance (no arbiter call: equal answers give it nothing to decide).
- CONTAINMENT_OVERLAP (one answer inside the other, whole words; not necessarily the same meaning, e.g. "Washington" /
  "Washington, D.C."): Self-Ask's answer only when it is FACT_TRACEABLE to its terminal fact and ANSWER_TYPE_VALID; otherwise the
  overlap is treated as a disagreement and goes through rule D1's disagreement path unchanged (one branch passes the rules ->
  that branch; both pass -> the arbiter, which is then called; unmapped -> the three-state fallback; none passes -> single-step).
- An unknown fact stays unverified; C2 never upgrades an answer to EVIDENCE_GROUNDED. Containment is a heuristic: every agreement
  decision is logged in `agreement_check` (single_answer, self_ask_answer, agreement_kind, provenance_ok, fact_traceable,
  answer_type_valid, selected_branch, route); right and wrong picks among containment cases are reported against gold.
- Normalisation (locked; the same function as rule D1's agreement since v6, so that v8 stays identical): lower case, every ASCII
  punctuation character replaced by a space, whitespace collapsed; containment on whole words; no Unicode or diacritic folding,
  no fuzzy matching. It differs from the expert's suggestion (NFC, boundary punctuation only) on purpose: changing it would also
  change which questions count as agreeing, a second change inside C2.

Unchanged: Self-Ask, retrieval, NLI and fact verifier, answer rules, arbiter and its mapping, prompts. Defaults keep v5 to v8
identical (checked: v6 and v8 decisions replayed on their pilot500 traces are identical after the change, 500/500 per run;
`runs/v9_dev/test_v9_switches.py` checks every C1 and C2 case with a scripted LLM and synthetic traces, including that a failed
completion keeps the candidate and makes exactly one extra call).

Not done on purpose: no measurement of C1 or C2 on final500 or benchmark500. final500 is a scored test set and is not used to
tune v9; the diagnosis above used it only after scoring and is reported as such.

## 3. Development (tuning data only; both LLMs; same L4 machine and Ollama settings as final500; one run at a time)

Step 1, factorial ablation on check100 (100 tuning questions per dataset; checked disjoint from pilot500, the probe, final500,
ircot500, benchmark500, fresh500 and every earlier dev sample; sha256 musique c706a18c511ea0b8e98a3b1b0960c0e4d1ac94c0bfd9b4a312d762e44b541adc,
2wiki fda0d1a76a8895946ca4362189109d1059805110787f6a3bea66396f3e5f3356): A0 = v8, A1 = v8 + C1, A2 =
v8 + C2, A3 = v8 + C1 + C2 (= v9), with Qwen and with Llama, MuSiQue and 2Wiki; configs `engine_v8_open_hybrid[_qwen]`,
`engine_v9_a1_open_hybrid[_qwen]`, `engine_v9_a2_open_hybrid[_qwen]`, `engine_v9_open_hybrid[_qwen]`. About 8 GPU hours.
Purpose: the effect of each change and their interaction (C1 shortens single-step answers before agreement matching, the
arbiter and its mapping, so it may remove part of what C2 targets). Descriptive, on EM and F1 of the same questions:
E_C1 = ((A1 - A0) + (A3 - A2)) / 2, E_C2 = ((A2 - A0) + (A3 - A1)) / 2, interaction = A3 - A1 - A2 + A0. The configuration taken
to step 2 is v9 (A3) unless the ablation shows that one change does clear harm (not merely a gain of one or two questions for
another configuration), in which case it is dropped and the owner decides; the configuration is never picked for the best score.

Step 2, pilot500: the chosen configuration against v8, both LLMs, both datasets (v8 Llama MuSiQue pilot500 exists from the
frozen run; the others are run). About 16 GPU hours.

Measured in both steps:
- accuracy: cascade EM / F1, single-step and Self-Ask EM; v9 minus v8 with paired bootstrap 95% interval (10,000, seed 42),
  questions v8 right -> v9 wrong and v8 wrong -> v9 right; agreement losses and gains against Self-Ask alone by route;
- C1 (model compatibility): trigger rate (marker missing), CAR = valid completions / triggered calls (format only, not
  accuracy), completion failure rate, EM / F1 of the completed answers, correction rate (candidate before completion wrong by
  gold, completed answer right) and CWR = candidates right by gold before completion and made wrong by it / candidates right by
  gold sent to completion (token F1 change also reported);
- C2 (decision robustness): questions per route (agreement_exact, agreement_exact_unproven, agreement_containment, overlaps
  sent to the disagreement path), right / wrong picks among containment cases, agreement losses and gains against Self-Ask alone;
- cost: prompt tokens per question summed over every call of the pipeline (single-step, its completion, Self-Ask, the arbiter,
  answer shortening), mean, p90 and max; completion tokens mean; LLM calls mean; LLM seconds and wall seconds
  per question; the added calls, tokens and seconds of C1.

## 4. Acceptance criteria for step 2 (written before any v9 run; a tuning gate, not a significance test)

On pilot500, cascade EM of the chosen configuration minus v8:
- with Qwen, the point estimate is not below 0 on either dataset;
- with Llama, the point estimate is not below -1 point on either dataset;
- mean prompt tokens per question (the average over questions, not a per-question limit) at most 18k in all four cells.
The intervals and flips are reported with the point estimates; a small positive estimate is not read as a sure improvement.
If the criteria hold, v9 is frozen and goes to its decisive test; if not, the result is reported and v9 is not tested.

## 5. Decisive test (registered before the first benchmark500 question)

benchmark500 (`configs/samples/{musique,2wiki}_benchmark500.txt`, drawn 27/11/2026 before v9 was designed; sha256 musique
4a156d834aa4175505f65e86562ca1fc1a00afcdbf2022475a984520c42d27a4, 2wiki dd4beab51bcaedcc19b842857be9b6dde0d38b568374cf8bcb830e2f7f6fd0b6).
Locked and recorded before the first benchmark500 question: the engine commit, the sha256 of the v9 configs and prompts, the
Ollama version and settings, the model digests, the NLI / reranker / E5 revisions, the indexes, and the IRCoT inputs built for
benchmark500. No change of any kind after the first question, whatever the result; no v10 to fix errors seen on benchmark500. v9 against IRCoT with both LLMs; H1 / H2 and Holm as in prereg_final500.md; IRCoT
inputs built from the same ids by upstream's processing transform, as for final500. About 20 GPU hours.

| benchmark500 | status (to be stated as such in the paper) |
|---|---|
| MuSiQue | held out from v9 development and drawn before v9 was designed, but from the dev pool that engines v1 to v4 were scored on, with per-question error analysis on some dev samples; final500 and ircot500 excluded (182 of its questions were in dev1000) |
| 2Wiki | a previously unused dev subset (every earlier dev sample and final500 excluded) |

## 6. Positioning

v9 is a robustness improvement of the inference pipeline across LLMs, not a new multi-hop reasoning algorithm: C1 standardises
the answer-termination protocol across LLMs (conditional answer completion); C2 makes the agreement step provenance-aware.
Wording for the paper: "Cross-model robustness is evaluated on two instruction-tuned language models with different
output-format behaviours"; the results show transfer between these two models only, not model-agnosticism across LLM families.
Reported in two parts: model compatibility (C1: marker compliance after completion, completion success, parse failures) and
decision robustness (C2: agreement gains and losses, right and wrong containment picks).

## 7. Changes after revision 3 (recorded as they happen)

- 27/11 12:11: the check100 ablation was cancelled by the owner after 58 questions of A0 (outputs deleted, never scored): the
  owner asked why the single-step answer marker sits on the reasoning line. Source: engine v5's change D (configs/
  plan_engine_v5_prompts.json) copied IRCoT's and OneR's reader format, with one generation stopped at the first newline; nothing
  in the engine needs it (Self-Ask writes each item on its own line), and it was chosen and checked with Llama only.
- Owner's request: test the marker on its own line before any further run. Switch `[host.single] answer_line = "separate"`
  (`hosts/direct.py`): prompts `direct_fewshot_v9_<dataset>.txt`, built from the v5 files by inserting one newline before
  "So the final answer is:" in the 4 examples (nothing else changed; sha256 musique 95587529a0718425..., 2wiki 3eacbf59a4613a5b...);
  generation stops at a blank line, "\nQuestion:" or "\nEvidence:"; the answer is the line after the marker; without the marker
  the reasoning line is kept, as in v8 (C1 may then complete it). This widens v9's scope beyond the expert's "no prompt change",
  at the owner's request; it is measured on both LLMs so that a gain for Qwen does not hide a loss for Llama.
- Single-step format test on check100 (single-step branch alone, host "direct" with the cascade's [host.single] settings; configs
  `engine_v9_single_{same,sep}[_c1]_open_hybrid[_qwen]`): answer_line same / separate x C1 off / on, both LLMs, both datasets.
  Scored with `runs/v9_dev/score_single_format.py`: single-step EM / F1, marker compliance, run-on into a new "Question:",
  completion trigger / validity / corrections / corruptions, answer length, tokens, calls. Its result decides the single-step part
  of v9 (format change, C1, or both) before the factorial ablation is rerun.
- 27/11 12:20 (owner: "chạy song song"): development runs use two parallel workers (`par_vm.sh`, OLLAMA_NUM_PARALLEL=2; the
  second worker starts only if 6.5 GB of GPU memory is free). Batched decoding can change outputs slightly against sequential
  runs, so every configuration compared within a step runs under the same parallel setting (the v8 references are rerun on the
  L4 in parallel rather than taken from earlier runs). The decisive benchmark500 test runs sequentially, as final500.
- 27/11 12:55, batched format test (Qwen only, read before it ended): marker compliance on MuSiQue 38% (same line) -> 71% (own
  line); single-step EM 0.150 / 0.220 / 0.210 (same + C1) / 0.250 (own line + C1); C1 corrupted no right candidate. Then a check
  of the run itself: with OLLAMA_NUM_PARALLEL=2, configurations with identical prompts gave identical first outputs on only about
  half of the questions (MuSiQue 56 / 100 and 49 / 100): batched decoding adds noise of the size of the differences being
  measured. The batched test was stopped and is not used for any decision (copy kept in runs/vm_v9_batched_noisy for reference).
- Run mode from 27/11 13:00: two processes with OLLAMA_NUM_PARALLEL=1 (requests answered one at a time; the pre-final500
  concurrency check showed identical LLM calls in this mode). Each step reports, as a built-in check, the share of identical first
  outputs between configurations with identical prompts.
- Owner's decision (27/11): keep both single-step changes, the answer marker on its own line (S) and C1 as the fallback for the
  answers that still lack the marker ("C1 không phải lúc nào cũng kích hoạt, nên để nó làm cơ chế dự phòng"). v9 = v8 + S + C1 +
  C2. The factorial ablation becomes: A0 = v8, A1 = v8 + S + C1 (configs engine_v9_a1_*), A2 = v8 + C2, A3 = v9; same effects
  and decision rule as section 3. The deterministic single-step check (both LLMs, Llama first: same line, own line, each with and
  without C1) runs first, to show whether S changes Llama.

## 8. After the expert's review of C1, and the freeze of v9's LLM components (27/11/2026)

Expert's review (27/11): C1 continuation completes a conclusion from the first call's own reasoning and is not a verification
("completion-induced answer legitimisation": a wrong reasoning becomes a short, valid-looking answer that can compete with
Self-Ask); abstention must never be shortened into an answer. Tested on check100 (single-step branch alone, deterministic run,
both LLMs; runs/v9_dev/compare_review.py): own line + C1 + abstention preservation; ERAG (evidence-reset answer with an ANSWER /
ABSTAIN label, without the first call's reasoning); answer first (examples without reasoning).

| single-step EM | Qwen MuSiQue | Qwen 2Wiki | Llama MuSiQue | Llama 2Wiki |
|---|---|---|---|---|
| same line (v8) | 0.16 | 0.29 | 0.28 | 0.43 |
| own line | 0.24 | 0.32 | 0.32 | 0.43 |
| own line + C1 | 0.26 | 0.35 | 0.32 | 0.43 |
| own line + C1 + abstention (abstentions; gold not in evidence) | 0.26 (10; 10) | 0.34 (15; 11) | 0.32 (1; 1) | 0.43 (1; 1) |
| own line + ERAG | 0.22 (31; 21) | 0.24 (57; 45) | 0.29 | 0.43 |
| answer first | 0.23 | 0.33 | 0.18 | 0.39 |

Answer first is rejected (Llama -14 and -4 points); ERAG is rejected (over-abstains: 57 of 100 Qwen 2Wiki questions, 12 of them
with the gold answer in the evidence). C1 corrupted no right candidate in any cell. Run-to-run variability measured on identical
configurations in two runs: about 87 % identical first outputs, EM swings of about 3 points on 100 questions; differences below
that are not read.

Abstention preservation (`[host.single] abstain_preserve = true`, `hosts/direct.py` `is_abstention`): the engine's existing
not-found phrases (self_ask.NOT_FOUND_ANSWERS) plus general English forms of "the evidence does not say", matched in the
normalised reply. A reasoning line that is itself a refusal gets no continuation; a refusal in the continuation, or a refusal
candidate after a failed continuation, is kept as no answer from the branch (never shortened). Measured precision against the
proxy "gold answer absent from the 10 evidence sentences": 21 of 25 Qwen abstentions, 2 of 2 Llama.

**Owner's decision (27/11): v9's LLM components are frozen: S (answer marker on its own line) + C1 continuation + abstention
preservation + C2 (provenance-aware agreement). Nothing else is added.** Configs `engine_v9_open_hybrid[_qwen].toml`.

### Ablation on the whole engine (check100, both LLMs, MuSiQue and 2Wiki; written before it is run)

Runs (two processes, OLLAMA_NUM_PARALLEL=1): A0 = v8, A0r = v8 again (configs engine_v8_rerun_*, run-to-run variability),
A1 = v8 + S + C1 + abstention (engine_v9_a1_*), A2 = v8 + C2 (engine_v9_a2_*), A3 = v9. Replayed from the A3 traces, no LLM call:
R1 = Self-Ask alone (its own answer, none when withheld); R2 = trusted fallback (when the cascade would take the single-step
answer as a fallback, routes only_one_passes / none_passes / traceable_or_default, it keeps it only if it passes the rules with
NLI entailment >= 0.99; otherwise Self-Ask's answer if it has one, else the single-step answer).

Reported: EM / F1 / cover-EM per cell; effects E_S+C1, E_C2 and their interaction as in section 3; the A0 - A0r difference as the
noise floor; questions where the single-step answer displaced Self-Ask's choice (cascade picks single-step while Self-Ask had a
traceable answer) and how many were right / wrong; routes; abstentions; cost (prompt tokens mean / p90 / max, calls, seconds).

Decision rules:
- S + C1 + abstention and C2 stay in v9 unless one shows clear harm: its effect pooled over the four cells below minus the noise
  floor (|A0 - A0r| pooled); then the result is reported and the owner decides.
- R2 replaces v9's fallback if, on check100 and then on pilot500, its EM is not lower than A3's by more than 1 point in any of the
  four cells (a simpler, more defensible rule at no cost).
- R1 (dropping the single-step branch) is reported; if it is not lower than A3 by more than 1 point in every cell on both check100
  and pilot500, the result goes to the owner, since dropping the branch changes the engine's framing (early exit).
- Then pilot500 (A0 against the chosen configuration, both LLMs), the acceptance rule of section 4, freeze, benchmark500.

Owner's decision (27/11), standard mode when the single-step branch abstained: route `single_abstained` (hosts/controller.py
disagreement_v6): if the single-step branch refused (answer_state ABSTAIN) and Self-Ask's answer does not pass the rules or was
withheld, the standard mode gives Self-Ask's answer even if unverified (its withheld candidate when it withheld one), since a
refusal after reading 10 evidence sentences means that any answer forced from that branch would be made up; the safe mode
abstains. Self-Ask's answer passing the rules is taken as before (route only_one_passes). v6 and v8 decisions replayed on their
pilot500 traces stay identical (500 / 500); covered by runs/v9_dev/test_v9_switches.py.


## 9. Gate before benchmark500, and v8 in the decisive test (owner, 28/11/2026)

The owner asked whether v9 should first be checked on final500 before benchmark500. Not adopted: v9's changes were designed
from the errors read in the final500 Qwen traces, so final500 would favour v9 and could not show whether it holds on unseen
questions, and a failed check there would invite tuning on it. Owner's choice: "pilot500".
- The only gate before benchmark500 is step 2 (pilot500, both LLMs, both datasets) with the acceptance rule of section 4,
  unchanged. If it fails, the result is reported and benchmark500 is not run.
- v9 is not run on final500 at any point before its decisive test; final500 stays v8's registered result.
- The decisive test on benchmark500 adds v8 (engine_v8_open_hybrid[_qwen], unchanged) with both LLMs, so that v9 is compared
  with v8 on questions neither was developed on. v9 against IRCoT stays the primary hypothesis (H1 / H2, Holm over its four
  cells); v9 against v8 is a secondary comparison reported with the paired 95% bootstrap interval and McNemar, written into the
  registration before the first benchmark500 question. About 30 GPU hours in total instead of 20; run sequentially.

## 10. Pilot500 runs and the Qwen criterion (owner, 28/11/2026, before any v9 pilot500 run)

Owner: "chỉ cần đảm bảo llama không bị hỏng là được còn qwen chỉ chạy với v9 coi giữ được lợi thế sau cải thiện không"; the
criterion below approved ("ok"). This replaces the Qwen line of section 4; nothing else in section 4 changes.
- Runs on the L4 (same parallel setting for every pilot500 run): Llama v8 and the chosen v9 configuration on both datasets (the
  laptop v8 Llama MuSiQue pilot500 run is not reused); Qwen the chosen v9 configuration only, on both datasets. Six runs, about
  12 GPU hours.
- Llama: v9 cascade EM minus v8 not below -1 point on either dataset (unchanged).
- Qwen: Self-Ask is identical in v8 and v9, and the hole showed as the cascade falling below Self-Ask alone (final500 2Wiki
  0.512 against 0.604). On each dataset, v9 cascade EM minus Self-Ask alone (recomputed from the same v9 traces) must not be
  below -1 point. Reported with it: agreement and arbiter losses / gains against Self-Ask alone, marker compliance, C1 counts.
- Mean prompt tokens per question at most 18k in all four cells (unchanged).
- Pilot500 says nothing about the margin over IRCoT (no IRCoT pilot500 run); that is benchmark500's question.

## 11. Ablation result on check100 (28/11/2026) and the decision rules applied

Twenty runs (five configurations x four cells) on the L4. Incident: with two workers, the four Llama MuSiQue runs A0, A0r, A1, A3
stopped on CUDA out-of-memory in the engine process (reranker / NLI) at long-context questions (7, 1, 100 and 2 questions left);
they were resumed from their traces with one worker (Ollama OLLAMA_NUM_PARALLEL=1, so outputs do not depend on the number of
workers). Numbers: runs/report_numbers_v9dev.json (ablation), from runs/vm_v9_ablation.

Cascade EM (A0 v8 / A0r v8 again / A1 + S, C1, abstention / A2 + C2 / A3 v9 / R1 Self-Ask alone / R2 trusted fallback):
- Qwen MuSiQue 0.30 / 0.30 / 0.37 / 0.32 / 0.37 / 0.34 / 0.36; v9 - v8 +7.0 [-1.0, +15.0], 12 / 5
- Qwen 2Wiki 0.67 / 0.67 / 0.67 / 0.72 / 0.71 / 0.74 / 0.71; +4.0 [-1.0, +10.0], 6 / 2
- Llama MuSiQue 0.30 / 0.30 / 0.33 / 0.29 / 0.31 / 0.28 / 0.30; +1.0 [-3.0, +5.0], 3 / 2
- Llama 2Wiki 0.69 / 0.69 / 0.70 / 0.71 / 0.73 / 0.74 / 0.73; +4.0 [0.0, +9.0], 5 / 1
Pooled effects: S + C1 + abstention +2.4, C2 +1.6, interaction -0.8; noise floor |A0 - A0r| 0.0 in every cell. Mean prompt
tokens per question v8 -> v9: 16.5k -> 17.2k, 13.6k -> 13.8k, 16.4k -> 16.4k, 12.5k -> 12.4k.

Decisions by the rules of section 7: both groups stay (no clear harm pooled; C2 is -1.5 in the Llama MuSiQue cell, within one
or two questions); R1 is not put to the owner (3 points below v9 in both MuSiQue cells); R2 is within 1 point of v9 in every
cell, so it is checked again on pilot500 from the v9 traces and replaces the fallback if it holds there. Next: pilot500 as in
section 10, after the owner's go-ahead.

## 12. Complementarity of the two branches: hypothesis H3 (registered before the first benchmark500 question; owner 28/11/2026)

Why. The fallback rule takes the single-step answer when Self-Ask shows that its chain broke: it gives no answer or withholds
one, its answer is not traceable to its terminal fact, or it fails the rules. Owner's argument (28/11): when the chain breaks
midway the answer may have been passed over, and repairing the chain (re-asking, checking every hop) costs further LLM calls,
while the single-step answer is already computed; taking it is the reasonable choice. R2, the opposite rule (trust Self-Ask
unless single-step is near-certain), was tested from the v9 traces and never did better (section 11 and below). The paper's
claim is therefore that the two branches fail in different places and the selection step uses that; to keep it from resting on
a pattern noticed after reading pilot500, it is tested on benchmark500 as registered here.

Exploratory result on pilot500 (development data; all four cells, the fourth added after the runs ended; `runs/v9_dev/complementarity.py`,
`runs/complementarity_pilot500.json`). Discordant questions: (a) single-step right, Self-Ask wrong; (b) Self-Ask right,
single-step wrong. Selection accuracy = share of a + b the cascade gets right.
- Llama MuSiQue: single 0.264, Self-Ask 0.368, cascade 0.420, oracle 0.454; a = 43, b = 95; rescued 27 / 43, kept 93 / 95;
  selection 0.870 [0.812, 0.920] against 0.688 for always-Self-Ask and 0.5 for a coin flip.
- Qwen MuSiQue: 0.186 / 0.348 / 0.386 / 0.414; a = 33, b = 114; rescued 20 / 33, kept 111 / 114; selection 0.891 [0.837, 0.939]
  against 0.776 always-Self-Ask.
- Qwen 2Wiki: 0.358 / 0.720 / 0.720 / 0.752; a = 16, b = 197; rescued 9 / 16, kept 188 / 197; selection 0.925, equal to
  always-Self-Ask (the 9 losses are all arbiter decisions).
- Llama 2Wiki: 0.512 / 0.760 / 0.794 / 0.828; a = 33, b = 157; rescued 24 / 33, kept 150 / 157; selection 0.916 [0.874, 0.953]
  against 0.826 always-Self-Ask (rescues mostly through the arbiter, 16 / 24; gold in single-step evidence 14 / 24).
- Pooled over the four cells: 688 discordant questions, 622 selected right (0.904).
- Mechanism (MuSiQue): the gold answer is in the 10 single-step evidence sentences for 22 / 27 (Llama) and 18 / 20 (Qwen) rescued
  questions; Self-Ask's failure on them: no answer 11 / 13, traceable but wrong 13 / 6, untraceable 3 / 1 (Llama / Qwen).
- Strata (dataset labels): on MuSiQue 3-4-hop questions single-step is the only right branch in a larger share of the discordant
  questions than on 2-hop (Llama 25 / 65 against 18 / 73; Qwen 19 / 54 against 14 / 93); selection accuracy is similar in both.
  Noticed after the fact, so it is a secondary hypothesis below, not a finding.
The coin flip is a weak reference (Self-Ask is right on most discordant questions); the reference that matters is
always-Self-Ask, i.e. cascade EM against Self-Ask alone.

H3 (confirmatory, benchmark500, v9 traces of the decisive test; no extra run). In each of the four cells (Llama / Qwen x MuSiQue
/ 2Wiki), v9 cascade EM minus Self-Ask-alone EM (Self-Ask's own answer from the same traces, none when withheld) is above 0:
paired 95% bootstrap interval (10,000 resamples, seed 42) and McNemar, Holm over the four cells. The complementarity claim is made
only for the cells where it holds; the others are reported as not shown. From pilot500 a positive result is expected on
MuSiQue and not on 2Wiki with Qwen; this is stated in advance.

Secondary, reported in every cell with the same script, unchanged (its sha256 recorded with the other locked items):
- oracle EM and complementarity (oracle minus the better branch); rescue and keep rates; selection accuracy against always-
  Self-Ask, always-single-step and a coin flip (exact binomial);
- mechanism: share of rescued questions whose gold answer is in the single-step evidence; Self-Ask's failure modes; routes of
  rescued and of lost questions;
- H3b, harder questions: on MuSiQue, the share of single-step-only wins among discordant questions, a / (a + b), is higher on
  3-4-hop than on 2-hop questions (MuSiQue's own hop labels), with both LLMs: difference with a 95% bootstrap interval above 0.
  The statement "the branches complement each other most on harder questions" is written only if H3b holds with both LLMs;
  2Wiki question types are reported descriptively (too few discordant questions per type for a test).

## 13. R2 not adopted: owner's decision against the letter of the R2 rule (28/11/2026 09:46 UTC)

Recorded before any v9 Llama 2Wiki pilot500 output exists (v8 Llama 2Wiki at 147 / 500, the v9 run not started) and before
the first benchmark500 question. The rule of section 11 replaces v9's fallback by R2 if R2's EM is not lower than v9's by more
than 1 point in any of the four cells. On the three pilot500 cells finished, R2 minus v9 is -0.6 (Qwen MuSiQue), 0.0 (Qwen
2Wiki) and exactly -1.0 (Llama MuSiQue, 0 questions better, 5 worse, 95% interval [-2.0, -0.2]); on check100 it was 0 to -1.
So the rule could still, by its letter, adopt R2 if the Llama 2Wiki cell stays within 1 point.

The rule's stated purpose was "a simpler, more defensible rule at no cost". R2 has a cost: across the check100 and pilot500
cells it is never better than v9 on any question and worse on 8 pilot500 questions, mostly 3-4-hop questions where Self-Ask's
chain broke and the single-step answer was right (section 12). Owner's decision ("giữ"): keep v9's fallback (facts3) whatever
the Llama 2Wiki R2 result; R2 is reported as a tested alternative, not adopted, and this departure from the rule's wording is
stated in the paper. The decision uses development data only; benchmark500 is untouched.

## 14. Pilot500 result: the gate holds in all four cells (28/11/2026, runs ended 12:43 UTC)

Six runs on the L4 (Llama v8 and v9, Qwen v9; MuSiQue and 2Wiki pilot500, tuning split), no error in any trace. Scored with
`runs/v9_dev/pilot500_gate.py` -> `runs/pilot500_gate.json` (traces in runs/vm_v9_pilot500). Criteria of sections 4 and 10:

| cell | criterion | value [95% CI], better / worse | holds | mean prompt tokens (p90) |
|---|---|---|---|---|
| Llama MuSiQue | v9 - v8 cascade EM >= -1 | +1.6 [-0.4, +3.8], 18 / 10, McNemar p = 0.19 (0.404 -> 0.420) | yes | 16.3k (24.8k); v8 16.3k |
| Llama 2Wiki | v9 - v8 cascade EM >= -1 | +1.0 [-0.8, +2.8], 12 / 7, p = 0.36 (0.784 -> 0.794) | yes | 12.1k (16.9k); v8 12.1k |
| Qwen MuSiQue | v9 cascade - Self-Ask alone >= -1 | +3.8 [+1.8, +5.8], 22 / 3 (0.348 -> 0.386) | yes | 17.0k (25.7k) |
| Qwen 2Wiki | v9 cascade - Self-Ask alone >= -1 | 0.0 [-1.6, +1.6], 9 / 9 (0.720 both) | yes | 13.6k (19.5k) |

Also: Self-Ask is identical in v8 and v9 with Llama (0.368, 0.760), as it should be; the Llama gains come from single-step
(MuSiQue 0.240 -> 0.264; 2Wiki 0.522 -> 0.512) and the selection step. Llama v9 cascade against its own Self-Ask: +5.2
[+3.2, +7.4] and +3.4 [+1.2, +5.6]. Cascade losses against Self-Ask alone come only from arbiter decisions in all four cells
(2, 7, 3, 9); the agreement step loses none (on final500 with v8 and Qwen 2Wiki it lost 33). Marker compliance: Llama 0.98 /
0.99, Qwen 0.68 / 0.67; C1 valid completions 3 / 4, 2 / 2, 79 / 111, 32 / 115. R2 - v9: -1.0, -0.2, -0.6, 0.0 (never a
question better); not adopted (section 13). The Llama v8 MuSiQue rerun reproduces the 25/11 pilot500 number (0.404 against 0.406).

The intervals are reported as they are: the Llama gains over v8 are small and not significant; v9 is accepted because it does not
harm Llama and removes the Qwen selection hole, not because it is shown better than v8. Next: the owner freezes v9; then the
benchmark500 registration items of sections 5, 9, 12 and 13 are locked and recorded before the first question.

Frozen by the owner ("Chốt v9", 28/11/2026 12:54 UTC). Lock record of the decisive test: docs/protocol/lock_record.md.
