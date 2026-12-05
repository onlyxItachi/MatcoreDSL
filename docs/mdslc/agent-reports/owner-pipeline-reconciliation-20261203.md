# Owner pipeline/context reconciliation — 2026-12-03

Scope: architecture archaeology, instruction/memory reconciliation and a bounded
implementation proposal. No compiler edits, builds, benchmarks, new execution,
default changes, toolchain changes or pending-repair merges.

Decision: [owner compiler-pipeline direction](../OWNER_COMPILER_PIPELINE_DIRECTION_V1.md).
This report records observations and limits, not an assertion that every possible
memory store or old worktree was rewritten.

## Repository and historical evidence

- Canonical local HEAD and live GitHub main: `457148fbc7813fa3f89f9add203e96c4cbca3f27`,
  clean; PR #135. Open #136/#137/#138 remain separate. #136 run `47037493122`
  was observed queued, attempt 1; this task does not retry/cancel/merge it.
- Reused clean, detached worktree
  `/home/hamza-usta/mdslc-work/issue-hunt-20261112/exact-gpu-tool-versions`,
  previously `04bc79ab48d1fbd1f621c0238164d66273e3754c`; created
  `docs/mdslc-owner-pipeline-direction-v1` from canonical main. No new worktree,
  build, cleanup, rewrite or modification to the pending #138 worktree.
- Read repo AGENTS, current-state/roadmaps, ADR-0009, corpus reconciliation,
  admission/resource/foundation records, current emitter/compiler/witness source,
  legacy root lowering/Transform/JIT ownership and relevant tests. Independent
  history lane used git log/show/blame and GitHub PR #18/#19/#29/#35/#42/#48/#59/
  #78/#80/#85/#86 plus related issues. Links and source anchors are in the decision.
- Corpus evidence was read from its committed reconciliation; no whole-corpus
  regeneration or rehash of external artifacts is claimed. The earlier audit
  already distinguishes observed/inferred/architectural statements and disconnected
  specimens. This decision makes no new corpus/performance qualification.
- Source confirms that `inspection_only_no_execution` belongs to the immutable
  admission witness. C++ orchestration is the current executable mechanism.
  The history explicitly anticipates later legal derived lowering; no evidence
  of a permanent owner ban was found. Recorded approval is not confused with a
  verbatim private conversation or an owner's account authoring an agent PR.

## Persistent sources: inspected and updated

| Surface | Observation and action |
| --- | --- |
| Repository `AGENTS.md` | Added dated owner precedence and pipeline/target distinction; scoped old MLIR/orchestration statements to the current route. Kept all source/runtime/ABI/artifact and qualification requirements. |
| Repository orientation | Updated README, CURRENT_STATE, ROADMAP, PERFORMANCE_EVIDENCE_ROADMAP, REGION_COMPILER. Added decision/history/roadmap/experiment document. Corrected stale current checkpoint to actual PR #135, without asserting pending merges. |
| Historical ADR-0009 and CPU foundation checkpoint | Added dated scope/supersession pointers. Preserved historical body, code, marker, verifiers, receipts and original decisions. Other historical reports remain evidence behind those pointers. |
| Global `/home/hamza-usta/.codex/AGENTS.md` | Previously empty. Added a strictly MDSLC-only routing section so stale worktrees/current main can find the approved direction even before repository docs merge. No rule for unrelated projects, model/settings/permissions change or blanket override of platform instructions. |
| Codex generated memory | Searched `MEMORY.md` MDSLC entry and read its directly linked bounded-repairs recap. Historical 2026-11-26 state is stale, not erased. `memory_summary.md` was already injected; not reread or edited. No generated registry/summary/session/database edit. |
| Supported memory update note | Added `/home/hamza-usta/.codex/memories/extensions/ad_hoc/notes/2026-12-03T17-32-13Z-mdslc-owner-pipeline-direction.md` under the explicitly supplied update mechanism. Owner directly requested this persistence. It identifies superseded interpretations, preserved contracts, review-branch location and live-state verification requirement. |
| Local saved continuation | Read `/var/tmp/mdslc-issue118.D4YlWOg6/RESUME.md`; left it byte-identical (SHA-256 `54881db966c88b2a9c6b431d5923624ad58a1945a19d9b5df1ad500ee6b649c1`). Added adjacent `OWNER_DIRECTION_2026-12-03.md` identifying new direction and occupied worktree A. Original frozen receipts and ACTIVE_HANDOFF remain unchanged. |
| Dedicated MDSLC Hermes copy | Read `.hermes.md`, `.hermes-local/START.md`, TASKS and MDSLC workspace-registry entry. Added dated routing addenda to the first two only; snapshot source and old readiness evidence unchanged. No unrelated Hermes memory/registry rewrite or index manipulation. |
| Old branches/worktrees | Inventoried refs/worktree metadata, not every file in every historical checkout. Do not mass-edit their AGENTS files; global MDSLC-only routing and dated repository decision provide the correction. Existing dirty/user work is preserved. |

The MDSLC-only global route references the supported note; the note points to the
tracked decision on the review branch until it is present in canonical main.
No architecture rule relies solely on eventual memory consolidation.

## Codex mechanisms actually inspected

- Installed `codex-cli 0.173.0`; `--help` exposes normal exec/review/resume and
  feature/config interfaces, not a memory-index refresh subcommand.
- `codex features list`: `memories` stable/true, external-agent-memory import
  false. Global config inspected only for relevant nonsecret setting names;
  no explicit memory version setting found. Existing v1 `memories/` is present;
  `memories_v2/`, global AGENTS.override and repository `.codex/` absent at check.
- Current tool inventory exposes Codex `list_threads`/`read_thread`, not a
  callable memory-consolidation or repo-RAG refresh API. Those read-only tools
  located the MDSLC thread `019f7a88-6e20-7eb0-a3aa-9ae34d834f3e` and read recent
  turns; the response is paginated/truncated, not complete historical recall.
  No unrelated thread body was opened and no session record was modified.
- MCP resource templates returned empty. Resource inventory returned a truncated
  skill/resource listing; it is not a basis for claiming every server/index was
  inspected. No documented MDSLC index update endpoint was discovered.
- Used the OpenAI documentation skill and its supported manual fetcher; manual
  refreshed under `/tmp/openai-docs-cache`. This refreshes documentation, **not
  project memory**. [Official AGENTS guidance](https://learn.chatgpt.com/docs/agent-configuration/agents-md)
  makes project instructions durable; [memory documentation](https://learn.chatgpt.com/docs/customization/memories)
  describes background generation, per-chat `/memories` controls and generated
  stores. These controls are not a synchronous index-rebuild acknowledgement.

## Retrieval validation and limitations

The updated note and all routing documents were read back. The running TUI
subsequently delivered the new global MDSLC-only AGENTS section into this
conversation as an instruction update. This is direct evidence of that active
instruction routing, not proof that background memory consolidation completed.
No undocumented database access, configuration toggle, reindex claim or forged
session-summary update was used.

Future automatic injection of the new memory note, remote/cloud stores, complete
archived-thread recall and Hermes background indexing are not verified. A
fresh-context `gpt-6.2-astra`/`ultra` reviewer independently followed global AGENTS
to the new note and repository decision, compared canonical/review guidance and
recovered all six distinctions: authority, proposed status, immutable witness,
transformable execution, pipeline/target separation and performance/correctness.
It also recovered the bounded next experiment without being given those answers
in its task. Plain file search/readback validates that source consistency; it
cannot certify a hidden retrieval index.

## Independent challenge and document-only validation

Two separately configured `gpt-6.2-astra`/`ultra` lanes inspected history and
implementation independently. Neither ran builds or wrote source. Their review
corrected these concrete planning errors/ambiguities:

- A future non-MLIR backend need not instantiate the current concrete MLIR
  witness; it must preserve authenticated source/semantic evidence.
- FP setup/control failure may return checked status, but inability to restore
  mandatory FP state terminates under the present runtime law.
- Strong synchronous host publication is a current adapter guarantee, not a
  universal transaction guarantee for future external resources.
- B0 (real MLIR orchestration) is not complete B1 (actual structured bodies
  lowering into the executed artifact). Shared prebuilt kernels beside a shadow
  mathematical module do not meet B1.
- Semantic single-use is not raw `hasOneUse()` on a graph with separate check
  and compute operands. FP scope/DSO isolation survives outlining and inlining.

No fresh compiler execution, sanitizer, performance or hardware result follows
from this documentation work. Pending PR check results are not qualification
of these edits. No implementation/default change or merge of a language pivot.

Final independent architecture review accepted the updated decision, with no
blocking finding. The history review accepted the chronology and requested clearer
PR #48 labeling and future non-MLIR witness independence; both were incorporated.
The fresh-context review and final architecture review independently identified
README's ambiguous “new route” antecedent; it now explicitly identifies the
currently implemented hybrid route and distinguishes bounded from general fusion.
Concurrency never exceeded two delegated reviewers; the fresh-context lane ran
after the history lane completed. These are independent agent reviews, not hosted
maintainer approvals or a controlled model-quality comparison.

Document-only checks: `git diff --check` passed; repository hygiene passed;
71 local Markdown file links resolved (fragment anchors not exhaustively checked);
CURRENT_STATE's architecture block is 20 lines; global plus repository AGENTS
were 25,807 bytes before the final wording-only README fix, below the documented
default 32 KiB discovery budget. No nested compiler/docs AGENTS or global override
was found. `git diff --name-only -- compiler src include CMakeLists.txt .github`
was empty. Original RESUME hash and canonical clean main were rechecked.
