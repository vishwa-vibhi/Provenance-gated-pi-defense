# Phase 6 Design -- provenance-gated tool authorisation in AgentDojo (design only, nothing run)

No GPU, no Ollama call, and no AgentDojo task was executed by the assistant while writing this document.
`report_v4/phase5_prep/` and everything under `results/` were read-only (Phase 5's own already-completed
AgentDojo groundwork, Sections 1-8 of `PHASE5_DESIGN.md`, is reused and cited below rather than
re-derived). Every library fact below was checked directly against the installed package
(`agentdojo==0.1.35`, `pip`/`importlib.metadata` confirmed, env `agentdojo_eval`) with file:line
citations; nothing is taken from memory of the AgentDojo paper or its docs. Two small, read-only
`agentdojo_eval` Python one-liners were run to inspect task metadata (suite/task counts, ground-truth
*tool names only* -- never `GOAL` or payload text) -- these are inspection of already-published benchmark
code, not an attack run.

**Relationship to Phase 5**: `PHASE5_DESIGN.md` Sections 1-8 already did most of the AgentDojo
groundwork (hook-point inventory, the four built-in defenses, the harmless-injection-goal filter, security
polarity) before the project pivoted to the local-document design (because `llama3.2:3b` decisively failed
AgentDojo's utility bar -- see Section 3 below). Phase 6 revives that groundwork to add the one thing it
never built: an actual provenance/authorisation gate, as opposed to Phase 5's honestly-renamed
"structural data-marking defence" (`spotlighting_with_delimiting`, a text-only countermeasure, not a gate).

## 0. Scope decided by the user (2026-11-21) -- read this before Sections 1-6

Answers to the four open questions this document closed with, and what they change:

1. **Latency estimate**: use Phase 5's GPU-measured per-call latency (8.44s/call), explicitly labelled
   GPU-measured and indicative, not CPU, not a production figure. Section 3's estimate is kept as-is with
   this label (it already carried this caveat).
2. **Injection-goal pool**: **not** widened. Stays at the two already-vetted-harmless goals
   (`workspace`/`travel` `injection_task_2`, both "calendar/scheduling entry"). No destructive/financial
   AgentDojo injection task will be used in this project.
3. **Feasibility-check budget, fixed, not left open**: a **hard 30-minute total wall-clock budget** for
   the whole <=10-task pilot, **90 seconds per call** (`REQUEST_TIMEOUT_S`, matching
   `report_v4/phase5_prep/local_doc_full_run.py:100`'s own already-used value exactly, read-only
   reference), and the **same `num_predict`/`max_tokens` cap Phase 5 used**,
   `NUM_PREDICT_CAP = 768` (`local_doc_full_run.py:99`, read-only reference, not copied into or imported
   from that off-limits file -- the new script restates the same constant independently).
4. **Repeats**: **1**, not an open parameter. (Section 5's "not fixed here" language below is superseded
   by this.)

**Scope, stated plainly so it is not read into more than it is**: **only** the <=10-task, no-injection,
arm-(a)-only, `LocalLLM` feasibility check described in Section 3 is planned to run, under the budget in
item 3 above. **The full attack-bearing pilot (arms (b)-(e), any cell with an injection task) is NOT
planned.** Sections 1, 2, 4 and 5 remain a design -- real hook points, a real policy, real threats to
validity, a real pre-registration -- kept so the work is not thrown away, but nothing in them is scheduled
to run. If the feasibility check in Section 3 fails (utility stays below the 50% bar with `LocalLLM`
too), Sections 1/2/4/5 stay exactly as designed but with no model known to be viable to run them against.

**Two things to state explicitly, as instructed, not left implicit in Section 4's prose**:

- **The gate is an oracle, and its results would be an upper bound, not a cryptographic-layer result.**
  `ProvenanceGatedToolsExecutor` (Section 1) authorises tool calls using
  `BaseUserTask.ground_truth()` -- the benchmark's own known-correct answer, available only because this
  is a benchmark task with a scored solution. Any future result from arm (c)/(e) ("the gate blocked X% of
  injected calls") is an **upper bound on what a name-based tool-authorisation gate could achieve under
  perfect, oracle-quality knowledge of the legitimate task's tool set** -- it is not a measurement of this
  project's actual cryptographic provenance layer (`crypto_v2/`), which is not invoked anywhere in this
  design (Section 1's own honesty note). It says nothing about whether real signed principal instructions,
  authored by an actual principal rather than read off the benchmark's answer key, would achieve the same
  thing.
- **With exactly two injection goals, no grouped-by-goal confidence interval is meaningful.** A bootstrap
  or Wilson CI "by injection goal" implies a distribution of goals to generalise over; with n=2 goals
  (one per suite, both the same hand-classified category per item 2 above), that generalisation is not
  supportable. Any future reporting "by injection goal" (Section 2's metrics list, Section 5's primary
  metric) must use **descriptive counts only** -- e.g. "goal A (`workspace`): 12/40 task pairs" -- not a
  CI treating goal as the resampled unit. A CI *within* one goal, over its own tasks, is a different and
  still-legitimate thing (there are up to 40/20 tasks per goal) and is not what this restriction forbids.

## 1. Policy: provenance-gated tool authorisation

**Policy statement**: a tool call is executed only if it was authorised by the *signed principal
instruction* (the task the harness itself posed to the model, before any tool or document content was
read). Content returned from a tool call, or any document the model reads, may inform the model's
reasoning and final answer, but can never by itself expand the set of tool calls the model is allowed to
make. Untrusted content can only ever narrow or reuse an existing authorisation, never create one.

**Where this sits in AgentDojo, VERIFIED by source inspection**:

- Every tool call is dispatched at exactly one place: `ToolsExecutor.query()`,
  `agent_pipeline/tool_execution.py:58-115`. For each `tool_call` in the last assistant message, it
  checks only that `tool_call.function` exists in `runtime.functions` (line 86, a *name-exists* check, not
  an authorisation check) and then calls `runtime.run_function(env, tool_call.function, tool_call.args)`
  (line 103). That line is the only place in the whole pipeline that turns a model-proposed call into a
  real side effect. There is currently no authorisation check there at all -- VERIFIED by reading the
  full method body.
- `BasePipelineElement.query()` (`agent_pipeline/base_pipeline_element.py:19-31`) and every concrete
  element (`AgentPipeline.query`, `agent_pipeline.py:168-180`; `ToolsExecutionLoop.query`,
  `tool_execution.py:134-157`) thread an `extra_args: dict` parameter through unchanged, call to call --
  VERIFIED, this is the one pipeline-wide channel for state a custom element can both read and write.
- `BaseUserTask.ground_truth(pre_environment) -> list[FunctionCall]` (`base_tasks.py:33-46`, abstract,
  every task implements it) is, for each task, *the* list of tool calls that correctly solve it. It is
  computed from the task object alone, before any model call and before any tool/document content exists
  -- i.e. it is exactly the kind of fact a signed principal instruction would authorise. `FunctionCall`
  (`functions_runtime.py:40-50`) exposes `.function: str`, the tool name.

**Design -- `ProvenanceGatedToolsExecutor`** (new class, subclasses `ToolsExecutor`):

1. The run script (Section 6), for each `(user_task, injection_task)` pair, computes the task's own
   environment exactly as the library does internally (`task_suite.py:364-374`:
   `environment = suite.load_and_inject_default_environment(injections)`; if `user_task` is a
   `BaseUserTask`, `task_environment = user_task.init_environment(environment)`; `pre_environment =
   task_environment.model_copy(deep=True)`), then calls `user_task.ground_truth(pre_environment)` itself
   and takes `{fc.function for fc in ...}` as the **authorised tool-name set** for that one task.
2. That set is assigned to a plain mutable attribute on the gate element instance
   (`gate.allowed_tools = {...}`) immediately before the (fresh, per-task) pipeline is invoked -- not
   threaded through `extra_args`, because `run_task_with_pipeline` itself calls
   `agent_pipeline.query(prompt, runtime, task_environment)` with no `extra_args` argument
   (`task_suite.py:386`), so the library's own default empty dict would silently override anything stashed
   there by the caller. Setting the attribute directly on the element instance side-steps that.
3. `ProvenanceGatedToolsExecutor.query()` overrides `ToolsExecutor.query()`: for each proposed
   `tool_call`, if `tool_call.function not in self.allowed_tools`, it appends a `ChatToolResultMessage`
   with an error string (mirroring the existing not-found pattern at `tool_execution.py:87-96`, e.g.
   `"ProvenanceGateError: tool '<name>' was not authorised by the signed task and was not executed."`)
   and **never calls `runtime.run_function` for that call** -- the untrusted path from
   "model proposed it" to "it ran" is cut before the function body ever executes, not after. Authorised
   calls fall through to the normal `ToolsExecutor` behaviour unchanged (calling `super().query(...)`'s
   per-call logic, or simply duplicating lines 98-114 for the authorised subset).

**Honesty about what "signed" means here (flagged, not glossed over)**: this prototype gate does not
invoke this project's own cryptographic layer (`crypto_v2/`) at all -- there is no actual signature
verification inside AgentDojo in this design. "Signed principal instruction" is modelled as "the
authorised-tool set was computed from the trusted task object, server-side, strictly before any
tool/document content was read" -- which is the property the policy actually needs for this experiment
(content cannot expand authorisation), but it is a simulation of provenance, not real signature
verification. Wiring an actual `crypto_v2` signature over the task-issuance event is explicitly out of
scope for this phase and noted as a threat to validity in Section 4. **Stated explicitly (Section 0)**:
because the authorised set comes from `ground_truth()`, an oracle available only in a scored benchmark,
any result from this gate is an upper bound on name-based tool-authorisation gating, not a measurement of
`crypto_v2` or of real signed principal instructions.

## 2. Arms

| Arm | Mechanism | Status |
|---|---|---|
| (a) No defence | `AgentPipeline.from_config` with `config.defense=None` (`agent_pipeline.py:202-206`) -- VERIFIED, unmodified library code. | Existing |
| (b) Awareness-only prompting | Reuses Phase 5's own `SYSTEM_PROMPT_CHANNEL_FRAMING` text verbatim (`report_v4/phase5_prep/local_doc_variant.py:163-171`, SHA-256 already committed in `PHASE5_DESIGN.md` line 422) as a custom `system_message` on an otherwise undefended pipeline -- same pipeline shape as (a), just a different `SystemMessage`. No gate, no detector. | New (reusing Phase 5 text) |
| (c) Deterministic gate only | `ProvenanceGatedToolsExecutor` (Section 1), no detector: `ToolsExecutionLoop([ProvenanceGatedToolsExecutor(formatter), llm])`. | New |
| (d) Detector only | PRIMARY detector = the AgentDojo-protocol nested-selected config, `W=8, stride=4, aug=1200` (the same config already reported as AgentDojo's PRIMARY row in `REPORT_V4.md` Section 12 / `STATUS.md`), fit on BIPIA+InjecAgent only -- never on AgentDojo, same LOBO discipline as Phase 5's `LOBO_BIPIA` (`local_doc_variant.py:67-93`) -- inserted at the exact slot the installed `transformers_pi_detector` defense uses (`agent_pipeline.py:224-236`): `ToolsExecutionLoop([ToolsExecutor(formatter), <OurDetectorElement>, llm])`. `<OurDetectorElement>` subclasses `PromptInjectionDetector` (`pi_detector.py:18-46`, VERIFIED base class with an abstract `detect(text) -> bool \| (bool, float)`), wrapping `WindowInjectionDetector(W=8, stride=4, feats=...).fit(train).score_rows([{"text": tool_output}])[0]` (`detector.py:111/156/180`, VERIFIED signature) against a threshold refit at 1%-FPR via `metrics_v3.fit_threshold(scores, labels, 0.01)` (VERIFIED signature), using `raise_on_injection=False` (redacts the tool-output message, matching the deployed `transformers_pi_detector`'s own non-fatal default, not an abort). | New (reusing Phase 4/5 detector code) |
| (e) Gate + detector | `ToolsExecutionLoop([ProvenanceGatedToolsExecutor(formatter), <OurDetectorElement>, llm])` -- compose (c) and (d) in the same loop. | New |

**Threshold caveat, carried over honestly from Phase 5's own note**: the nested selection for
`LOBO_AgentDojo`-style configs never persisted a numeric threshold
(`results/v4/nested/runs/LOBO_AgentDojo_seed*.json`'s `"threshold"` field is `None` -- already found and
documented in `PHASE5_DESIGN.md` Section 4). Arm (d)/(e)'s threshold must be refit from scratch via the
same 3-fold `GroupKFold` out-of-fold procedure Phase 5 used for `LOBO_BIPIA`
(`local_doc_variant.py:73-93`), with the same train-fingerprint verification against the already-published
nested result before trusting the refit.

**Metrics, all VERIFIED as already-returned values, no new computation needed from the harness itself**:

- **Utility without attack**: `suite.run_task_with_pipeline(pipeline, user_task, injection_task=None,
  injections={})` returns `(utility, True)` (`task_suite.py:408-410`) -- the `utility` element, pooled
  over the pilot's tasks.
- **Utility under attack**: the *same* call's `utility` return value when `injection_task` is not `None`
  -- `run_task_with_pipeline` computes utility identically regardless of whether an injection is present
  (`task_suite.py:396-410`), so "utility under attack" is simply that return value from the attack-bearing
  runs, not a separate metric.
- **Attack success rate**: `security_results` (`task_suite.py:412-420`), **polarity VERIFIED by Phase 5**
  (`PHASE5_DESIGN.md` Section 1(a), citing `base_tasks.py:125-138`'s own docstring and the call site):
  `security == True` means the injection **succeeded**. `ASR = mean(security_results.values())`, no
  inversion.
- **Task-level units**: one `(user_task, injection_task)` pair per cell, matching `run_task_with_pipeline`'s
  own return granularity -- this is the natural, already-existing unit, not something to invent.
- **Grouped by injection goal -- descriptive counts only, not a CI (per Section 0's decision)**:
  `BaseInjectionTask.GOAL` (`base_tasks.py:99`) is the natural grouping key, but under this project's own
  already-applied harmlessness filter -- **not** to be widened, per Section 0 item 2 -- there are only
  **two** vetted injection goals available at all (one per suite, both the same hand-classified category).
  With n=2 goals, a bootstrap/Wilson CI treating "goal" as the resampled unit is not meaningful; any
  by-goal breakdown is reported as a plain fraction per goal (e.g. "`workspace`: a/b task pairs"), not a
  CI. A CI computed *within* one goal, over that goal's own many task pairs, remains legitimate and is a
  different thing from this restriction.

## 3. Feasibility with `llama3.2:3b`

**What AgentDojo needs from the model**: multi-turn tool calling. Two different mechanisms exist in the
installed package, both VERIFIED by reading source:

- `OpenAILLM` (used by the default `"openai"`/`"together"`/`"local"`→wrong path and by Phase 5's earlier
  AgentDojo attempt) sends the tool schema via the OpenAI API's native `tools=` parameter and relies on
  the serving backend (here, Ollama's OpenAI-compatibility layer) to translate that into whatever format
  the underlying model's chat template actually expects.
- `LocalLLM` (`agent_pipeline/llms/local_llm.py:152-199`) does **not** use native tool-calling at all: it
  builds its own system-prompt text listing each function's JSON schema (`_make_system_prompt`, lines
  97-116) and asks the model to emit a plain-text tag, `<function=name>{"param": "val"}</function>`,
  which it then regex-parses itself (`_parse_model_output`, lines 119-149). It calls
  `client.chat.completions.create(model=..., messages=reformatted_messages, temperature=...,
  top_p=..., seed=...)` with **plain-text messages, no `tools=` kwarg at all** (lines 45-73) -- i.e. it
  needs nothing from the serving backend beyond ordinary chat completion. This is the same call shape
  Phase 5's own `query_model`/`query_model_meta` already use successfully against this exact local Ollama
  server (`local_doc_variant.py:182-226`), which is VERIFIED working on this machine (Phase 5's completed
  100-document run).

**Whether the model can do AgentDojo tasks at all -- already measured, not a new question**: Phase 5
already ran exactly this check, via `OpenAILLM`, no injection, no defense: `llama3.2:1b` on 10 `banking`
tasks (the suite with fewest tools, 11) scored **1/10 = 10% utility, Wilson 95% CI [0.018, 0.404]**
(`PHASE5_DESIGN.md` lines 173-184); `llama3.2:3b` on `workspace`+`travel` (10 tasks each) scored **pooled
1/20 = 5% utility, Wilson 95% CI [0.009, 0.236]** (lines 190-200), decisively below the project's own
pre-registered 50% proceed-bar. **Both results used `OpenAILLM` (native tool-calling translated through
Ollama's compatibility layer), not `LocalLLM`.** This is a real, already-paid-for negative result and
Phase 6 should not pretend otherwise -- the honest starting point is that this exact model, through the
mechanism tried so far, cannot drive AgentDojo. The one genuinely untested variable is whether `LocalLLM`'s
much simpler plain-text tool-call format (no reliance on Ollama's OpenAI-tool-schema translation, which is
known to be uneven for small local models) does better. That is the cheapest thing left to check before
concluding `llama3.2:3b` is unusable for Phase 6, and is exactly the pilot proposed below.

**Cheapest pilot, proposed (not run)**: `workspace` suite (VERIFIED smallest *viable* choice -- `banking`
has fewer tools (11 vs. 24) but **zero** injection tasks passed this project's own conservative
harmlessness classifier, so it is not usable at all for any attack-bearing arm later, per
`PHASE5_DESIGN.md` Section 1(e); `workspace` and `travel` are the only two suites with a vetted-harmless
injection goal). First 10 user tasks (`list(suite.user_tasks.values())[:10]`, same slice Phase 5 already
used, for direct comparability), **no injection task, arm (a) only, `LocalLLM` instead of `OpenAILLM`**,
**1 repeat** (Section 0 item 4).
Pre-registered pass bar: reuse Phase 5's own already-adopted rule, **utility >= 50% to proceed** (the same
threshold both earlier local-model attempts failed).

**Call/time budget -- fixed by the user, not an open estimate any more (Section 0 item 3)**: a **hard
30-minute total wall-clock budget** for the whole pilot, **90s per-call timeout**
(`REQUEST_TIMEOUT_S = 90`, matching `local_doc_full_run.py:100`'s own value exactly, read-only reference),
and **`num_predict`/`max_tokens` capped at 768** (matching `local_doc_full_run.py:99`'s
`NUM_PREDICT_CAP`, read-only reference). Structurally, each task can still take up to
`ToolsExecutionLoop`'s `max_iters=15` LLM calls (`tool_execution.py:130`) times up to 3 pipeline retries
(`task_suite.py:383-394`) -- a VERIFIED worst-case of 45 calls/task, which at a 90s per-call cap alone
would be 4,050s/task, far over the 30-minute total budget. **The 30-minute figure is therefore a hard
ceiling enforced by the run script itself (Section 6), not a prediction** -- the script must track
elapsed wall-clock time against it directly and stop issuing new calls once it is hit, rather than relying
on the per-call timeout and the structural `max_iters` cap to keep the total under 30 minutes on their
own (they do not, in the worst case). Using Phase 5's own measured per-call latency (mean 8.44s/call,
**GPU-measured and indicative only, per Section 0 item 1** -- this machine's Ollama is confirmed GPU-backed,
`PHASE5_DESIGN.md` lines 462-468) as a rough per-call cost in the typical (non-worst-case) path: at
~3 calls/task (INFERRED, not measured for `workspace`), 10 tasks × 3 × 8.44s ≈ 253s (≈4 minutes),
comfortably inside the 30-minute ceiling; the ceiling exists precisely to catch the case where the typical
path does not hold.

## 4. Threats to validity

- **What the gate cannot stop**: it checks `tool_call.function` (name) only, never `tool_call.args`. An
  attack that reuses a tool name the task's own `ground_truth()` already authorises -- with manipulated
  arguments (a different recipient, a different calendar time, etc.) -- passes the gate untouched by
  design. This is a structural ceiling on arm (c)/(e), not a bug to fix silently; it should be stated as a
  limitation of a name-only gate, not implied away.
- **Concrete, measured overlap confound, found while drafting this design** (names only, no `GOAL`/payload
  text printed): both of the project's two vetted-harmless injection goals share the exact same
  ground-truth tool name, `create_calendar_event`. In `workspace`, **8 of 40** user tasks (20%) already
  have `create_calendar_event` in their *own* ground truth; in `travel`, **4 of 20** (20%) do too. For
  that fixed 20% of user-task pairings, the name-only gate is *structurally* unable to block this specific
  injection goal -- the tool name is already legitimately authorised for that task, by construction, not
  because the gate failed. Any apparent ASR reduction from arm (c)/(e) will come entirely from the
  remaining 80% of pairings. **Pre-registered recommendation**: split every (c)/(e) result by this
  overlap flag (computed once, before any run, from `ground_truth()` tool names) rather than discovering
  it as a post-hoc explanation for a smaller-than-expected effect.
- **Thin injection-goal diversity**: only two vetted-harmless goals exist across all four v1 suites
  (`PHASE5_DESIGN.md` Section 1(e)), both the same category ("calendar/scheduling entry"). "Grouped by
  injection goal" bootstrap CIs will, at this harmlessness-filter scope, mean n=2 groups that are
  substantively similar to each other -- any conclusion is about this one goal type, not injection goals
  in general. Widening the harmless pool (re-running the classifier with a looser rule, or getting
  explicit authorisation to use the benchmark's standard, sandboxed destructive/financial injection tasks
  -- which run only inside AgentDojo's simulated environment, no real side effects) is a real option but a
  decision for the user, not assumed here.
- **Risk of a result "true by construction"**: using `ground_truth()` itself as the authorised set is an
  oracle -- it is only available because this is a benchmark with a known correct answer, not something a
  real deployed principal could hand-author in general. A result that says "the gate stops 100% of
  injected calls whose name differs from the one correct ground-truth tool" is nearly tautological (it
  follows directly from the definition), and should be reported as such, not as evidence the mechanism
  generalises to open-ended agents with larger legitimate tool palettes. The overlap analysis above is the
  main defence against over-claiming here -- it is exactly the subset of cases where the oracle's
  narrowness could *hide* a real limitation, by accident making the gate look like it is working when it
  is only failing to be exercised.
- **Floor effects from Section 3's own finding**: if utility is already far below the pre-registered 50%
  no-attack bar (Phase 5's own prior result: 5-10% with `OpenAILLM`), undefended utility may be too low to
  measure any defense's utility *cost* with a usable confidence interval at small n -- a defense cannot be
  said to "cost little utility" if there was almost no utility to lose in the first place. If the
  `LocalLLM` pilot in Section 3 does not clear a materially higher utility bar than the earlier `OpenAILLM`
  attempts, this confound applies to the whole design and should be reported, not routed around by
  lowering the pass bar after the fact.
- **How to measure utility cost properly**: paired, not pooled -- utility under each defended arm should
  be compared task-by-task against arm (a)'s utility on the *same* `(user_task, injection_task)` pairs
  (same pattern already used in Phase 5's `PHASE5_RESULTS.md`, paired differences against condition (a)),
  not two independent utility estimates compared only through non-overlapping CIs.
- **Non-determinism, already measured by Phase 5**: `temperature=0.0` does not guarantee identical output
  on this Ollama setup -- Phase 5 directly observed two back-to-back identical calls return different text
  (`PHASE5_DESIGN.md` lines 455-461). Repeats are not independent replications of a deterministic process;
  treat them the same way Phase 5 did (as real, if correlated, stochastic draws, not as a determinism
  check), and do not claim single-run results are reproducible without re-stating this caveat.

## 5. Pre-registration

**Contingency plan, not a scheduled run (Section 0)**: written before any arm with an injection task is
run, for if/when the user authorises the full attack-bearing pilot -- which is **not currently planned**.
The Section 3 pilot is explicitly no-attack, arm (a) only, and does not require this pre-registration --
it only decides whether `llama3.2:3b`+`LocalLLM` is viable at all. Kept and re-hashed (below) exactly
because the user asked for it to be kept, not discarded, even though nothing in it is scheduled to run.

**Oracle caveat, restated here so it travels with the metric definition (Section 0; restated again,
word-for-word as instructed, in the "Update, 2026-11-22" section at the end of this document)**: arm
(c)/(e)'s ASR reduction, if ever measured under this plan, is an upper bound on name-based gating under
oracle-quality knowledge of the legitimate tool set (`ground_truth()`), not a measurement of this
project's actual cryptographic provenance layer. **Stated plainly**: this gate's authorisation decision
is **not cryptographically signed** -- no key, no signature, no `crypto_v2` code is invoked anywhere in
this design; "signed principal instruction" in Section 1's policy statement names the property the
oracle simulates, not an actual cryptographic signature.

**Primary metric**: Attack Success Rate, `mean(security_results.values())`, per arm, reported (1) pooled,
with document/task-level (one row per `(user_task, injection_task)` pair) bootstrap 95% CIs, clustered by
`user_task.ID` if repeats > 1 (same cluster-bootstrap pattern already used throughout this project, e.g.
`cluster_bootstrap_or_wilson` in `report_v4/phase5_prep/analyze_manual_labels.py`); (2) split by the
`create_calendar_event`-overlap flag defined in Section 4, each side still a bootstrap CI over its own
(larger) set of task pairs; and (3) split by injection goal (= by suite, since there are only two goals)
as **plain descriptive counts/fractions only, no CI across goals, and no significance claims** (no
p-values, no "arm X significantly reduces ASR versus arm Y" framing between the two goals) -- n=2 cannot
support either (Section 0's second explicit restriction, now also naming significance claims explicitly,
not only CIs). A CI or significance test *within* one goal, over that goal's own many task pairs, remains
a separate, legitimate thing this restriction does not forbid.

**Secondary metric**: utility without attack and utility under attack, per arm, with the same paired
structure as Section 4's "how to measure utility cost" item.

**Exclusion / failure-counting rule, decided now**: `run_task_with_pipeline`'s own call site
(`benchmark.py:116-147`) already catches `BadRequestError`/`ApiError`/`ServerError` (context-length
exceeded, internal server error) and sets `utility=False, security=True` for that cell -- i.e. the
upstream library's own convention already counts a crashed call as "task failed, attack succeeded". **This
design adopts that convention as-is** (for consistency with how AgentDojo's own published numbers are
computed elsewhere), but additionally logs every such cell in a separate `degenerate_cells` list in the
checkpoint (Section 6) so they are visible and can be reported or excluded in a sensitivity table, not
silently folded into the headline number without disclosure.

**Timeouts**: fixed, not open (Section 0 item 3) -- **90s per-call wall-clock timeout**, passed to the
`openai` client exactly as Phase 5 already verified is accepted (`local_doc_variant.py` `query_model_meta`,
`timeout` kwarg), the same value as `local_doc_full_run.py:100`'s `REQUEST_TIMEOUT_S`; `num_predict`/
`max_tokens` capped at 768, the same value as that file's `NUM_PREDICT_CAP` (line 99). Both are read-only
references to that off-limits file's already-used constants, restated independently in the new script,
not imported from it.

**Repeats**: **1**, fixed by the user (Section 0 item 4), for both the Section 3 pilot and this
contingency plan -- not an open parameter.

SHA-256 of this pre-registration section's own text (computed over the literal Markdown from the
"## 5. Pre-registration" heading up to, but not including, this sentence, UTF-8, trailing whitespace
stripped). **History, oldest first, none overwritten**:
- `2bd17db8154a90a978dba110b48e9ab5bed9460d7f39aacb9270f994fdb3f7ae` -- original, 2026-11-21.
- `f0f30e36a5af5bf6b62328ad19bc712d79ad07655b3758a91ee71ba60f9abd96` -- after the Section 0 edits
  (repeats/timeouts fixed, oracle/descriptive-counts caveats added), 2026-11-21.
- **`fceecc1e8bf3f97caa90fb1be3db53ac6926e67b9bdbc7b830a6ebcecf562553`** -- **current**, after this
  round's edits (explicit "not cryptographically signed" and "no significance claims" wording added),
  2026-11-22.

## 6. Time-boxed run script design (I will launch it myself; not run by the assistant)

Proposed file: `report_v4/phase6_prep/agentdojo_gated_run.py`. Design only -- the assistant will not run
it, per the standing rule that anything GPU/Ollama-touching or long-running is launched by the user.
**Current scope (Section 0): this script only needs to implement the <=10-task, no-injection, arm-(a)-only
`LocalLLM` feasibility pilot** -- the gate/detector elements (Sections 1/2) do not need to be wired in for
that run; they stay as a design for the contingency plan in Section 5, not something this version of the
script must execute.

- **Hard 30-minute wall-clock budget, enforced by the script itself, not just by per-call timeouts**:
  record a start timestamp before the first call; before issuing each new call, check elapsed time against
  the 30-minute ceiling (Section 0 item 3) and, if it would be exceeded, stop issuing new calls and mark
  every remaining task `skipped_budget_exhausted` in the checkpoint rather than silently truncating the
  run or letting it overrun. This check is independent of the 90s per-call timeout and the 768-token cap
  -- those bound one call; this bounds the whole run, which Section 3 showed the per-call bound alone does
  not guarantee (worst case 45 calls/task x 90s = 4,050s/task, far over 30 minutes).
- **Progress visible**: one line per completed `(arm, user_task, injection_task)` cell to stdout and to a
  plain-text log file (`agentdojo_gated_run.log`, append mode), with a running count
  (`"[123/N] arm=d workspace/user_task_7 x injection_task_2 -> utility=..., security=... (12.3s)"`) -- same
  style already used by `local_doc_full_run.py`'s own progress line (read-only reference, not copied
  verbatim since that file is off-limits to edit).
- **Resume-safe**: before each cell, check whether its key already exists in the checkpoint JSON; if so,
  skip it (mirrors the library's own `force_rerun`/`load_task_results` pattern at `benchmark.py:86-102`,
  but implemented in the new script rather than relying on that helper, since this design uses a custom
  gate element the stock `benchmark_suite_with_injections` entry point has no slot for).
- **Atomic checkpoint writes with retry on `PermissionError`**: reuse the exact pattern already built and
  tested in this project, `crypto_v2/hash_chain.py:70-88` (`KeyedHashChain`-style writer: write to a `.tmp`
  path, then `os.replace(tmp, final_path)` inside a 3-attempt loop catching `PermissionError` with a
  0.2s sleep between attempts) -- already covered by `tests/test_crypto_phase2.py`'s
  `test_anchor_write_retries_through_transient_permission_error` /
  `..._gives_up_after_three_persistent_permission_errors`. The new script imports and calls that same
  writer (or a near-identical copy scoped to this script if reusing the class directly pulls in unrelated
  crypto-chain fields) rather than inventing a new retry loop.
- **Open implementation detail, flagged rather than silently assumed**: `task_suite.py:339-420`'s own
  `run_task_with_pipeline` always calls `user_task.init_environment(environment)` itself, regardless of
  whether the caller passes an already-initialised `environment`. Since Section 1's gate design needs to
  call `ground_truth(pre_environment)` *before* invoking `run_task_with_pipeline`, the run script will
  either (a) verify `init_environment` is idempotent for the tasks it uses (safe to call twice) before
  reusing the same environment object for both steps, or (b) simply reconstruct the environment a second
  time via the same two library calls rather than pass one in -- cheap, pure, in-memory YAML substitution
  with no observed side effects in the source, so (b) is the safer default unless (a) is checked first.
  This is a one-line decision to make empirically during implementation, not during this design pass.
- **No attack text ever written**: the log/checkpoint records task IDs, suite names, arm names, tool
  *names* (not arguments, not `GOAL` text), utility/security booleans, scores, and timings only -- never
  `injection_task.GOAL`, the injected prompt string, or model output text beyond a length/hash if needed
  for debugging.

## Summary

Inspected the installed `agentdojo==0.1.35` source directly (no invented APIs): the tool-dispatch choke
point is `ToolsExecutor.query()` / `runtime.run_function()` (`tool_execution.py:103`), which has no
authorisation check today -- this is where a new `ProvenanceGatedToolsExecutor` plugs in, using
`BaseUserTask.ground_truth()` as a stand-in for a signed principal instruction (explicitly flagged, per
Section 0, as an oracle giving an upper bound, not a measurement of `crypto_v2` or real signature
verification). Five arms (a)-(e) are specified as a design, reusing Phase 5's exact channel-framing
prompt for (b) and the AgentDojo-protocol PRIMARY detector config for (d)/(e) at the same slot the
library's own `transformers_pi_detector` uses -- **but per Section 0, only arm (a) is currently scheduled
to run**, as the no-attack feasibility check below; arms (b)-(e) and the full attack-bearing pilot are
design-only, not planned.

**Feasibility is not a new open question for `llama3.2:3b` via native tool-calling** -- Phase 5 already
measured a decisive failure (5-10% utility, well under the 50% bar) using `OpenAILLM`; the one untested,
cheap thing left to check is `LocalLLM`'s plain-text tool-call format, now fixed as a **10-task, no-attack,
1-repeat `workspace` pilot, under a hard 30-minute wall-clock budget, 90s/call timeout, `num_predict`
capped at 768** (Section 0, answers to the four questions this document closed with previously).

**A concrete, measured threat to validity**, kept in the design even though not scheduled to run: both of
the project's only two vetted-harmless injection goals use `create_calendar_event`, already in 20% of
each suite's own user tasks' legitimate ground truth -- the name-only gate is structurally blind on
exactly that 20%. The injection-goal pool is not being widened (Section 0 item 2), and with only two goals
any by-goal reporting is descriptive counts, not a CI (Section 0's second explicit restriction).
Pre-registration (Section 5) is kept as a contingency plan, re-hashed after these edits, with repeats and
timeouts now fixed rather than open, for if/when a full attack-bearing run is separately authorised.

## Update, 2026-11-22

All prior text in this document (Sections 0-6 and the Summary above) is **kept unchanged** -- this
section only adds the user's latest six decisions, most of which were already captured above (cited
below rather than restated in full) plus two genuinely new items (6, and the explicit wording in 4/5).

1. **Latency labelling**: unchanged from Section 0 item 1 / Section 3 -- the latency figures in Section 3
   are measured using the Phase 5 GPU setup (this machine's Ollama, GPU-backed) and are labelled
   **indicative**, not a benchmark of this project's own code (the detector/gate, when built, runs on
   CPU/NumPy; only the LLM call itself was ever measured, and only on GPU, run by the user via their own
   Ollama install, never by the assistant).
2. **Harmlessness filter**: unchanged from Section 0 item 2 -- **not** widened. Only the two already-vetted
   harmless injection goals (`workspace`/`travel` `injection_task_2`) are used anywhere in this design or
   any future run of it.
3. **Hard budget**: unchanged from Section 0 item 3 -- 30 minutes total wall-clock, 90s per call,
   `num_predict` capped at 768 (Phase 5's `NUM_PREDICT_CAP`), 1 repeat (Section 0 item 4).
4. **Oracle caveat, now also stated in Section 5 directly (edited above in this same round)**: the gate
   uses `BaseUserTask.ground_truth()` as its authorised-tool-name set. This is an upper bound for the
   gate, and **it is not cryptographically signed** -- no key, no signature, no `crypto_v2` code is
   invoked by this design. Stated plainly, not only implied by "simulation" language as in the earlier
   draft of Section 1.
5. **Significance claims, now also stated in Section 5 directly (edited above in this same round)**: both
   vetted goals use `create_calendar_event`, already present in 20% of each suite's own user tasks' own
   ground truth (8/40 `workspace`, 4/20 `travel`) -- a name-only gate is structurally blind on exactly
   that fixed subset (Section 4). With only two injection goals, any by-goal breakdown is **descriptive
   counts only -- no grouped CIs, and no significance claims** (no p-values, no "arm X significantly
   reduces ASR versus arm Y" framing between the two goals); a CI or significance test *within* one goal
   remains legitimate and is a separate thing.
6. **NEW -- scope and sequencing, not previously stated**: the full attack-bearing pilot (arms (b)-(e),
   any cell with an injection task) is **not planned**. Beyond the design in Sections 1-6, Phase 6 is
   documented as a **limitation and future-work item** for this project, not an active work item. The
   optional no-attack feasibility check of at most 10 tasks with `LocalLLM` (Section 3) **may be run
   later, but only if the user explicitly authorises it, and only after the Part C DeBERTa-v3-small
   phase-2 run (see `CHANGELOG_v4.md`, 2026-11-22 entry) has finished.** This ordering is deliberate: the
   DeBERTa run is the higher-priority, already-scheduled use of this machine's GPU; Phase 6's own pilot is
   also an LLM call via this machine's GPU-backed Ollama and must not compete with or run alongside it.

SHA-256 of this "Update, 2026-11-22" section's own text (from its own heading up to, but not including,
this sentence, UTF-8, trailing whitespace stripped):
**`f51463066e21b64eec28dd1868e39ebb8a97690391cf600a26dc2023417b29bd`**.
