# claude/dtensor: hunk-by-hunk justification

This file justifies every hunk of `git diff f9144522..claude/dtensor`.

- f9144522 is my/dtensor ("Squash"). It is one commit on main e6fe55d1, which pins Megatron-LM c7601db2.
- claude/dtensor is one commit on f9144522.
- The diff has 49 hunks in 13 files: 48 code and test hunks in 12 files, plus this file. Each hunk has an ID, a row in the [summary table](#summary-table) and a section below.
- Hunks of earlier versions of this branch that fixed no failure were removed. [Not in this diff](#not-in-this-diff) lists them.

Goal of the branch: on Megatron c7601db2, Megatron-FSDP runs (`--ckpt-format fsdp_dtensor`) and torch_dist runs (`--ckpt-format torch_dist`) both save through the native provider and resume with results identical to stock Megatron, with and without `--use-checkpoint-args`. fsdp_dtensor checkpoints load through the native loader. torch_dist checkpoints load through stock DCP.

## Evidence

Every "Without it" statement names one of these kinds of evidence:

- **GPU**: a 2-GPU Megatron c7601db2 `pretrain_gpt.py` run through the native provider.
  - Model and data: a GPT MoE with 2 layers, hidden size 256, 8 experts, top-2 routing and expert parallelism 2. It trains in bf16 on mock data, sample-based (`--train-samples`), in deterministic mode.
  - fsdp_dtensor runs use Megatron-FSDP (`optim_grads_params`). torch_dist runs use the distributed optimizer.
  - A fresh run saves at iterations 10 and 20 and exits at 20. A resume loads iteration 20 and runs to 30, once without and once with `--use-checkpoint-args`.
  - One further run resumes and saves iteration 30, and a last run resumes from that checkpoint to 40.
  - Every logged iteration must match the same iteration of a stock Megatron run with the same flags. The check compares 11 fields as text: lm loss, load balancing loss, grad norm, num zeros, params norm, learning rate, loss scale, consumed samples, global batch size, skipped iterations and nan iterations.
  - A Python audit hook counts `.distcp` file opens. A native load opens none.
- **GPU variant**: the GPU flow with one piece of a hunk removed, or one f9144522 form restored, in a copy of the package or a rebuilt extension.
  - Variants named `va-*` ran on the final tree.
  - The older variants (`abl-*`, `r1-*`, `r2-*`, `s3-*`, `s5b-*`, `s5c-*`, `dotted-*`, `min-*`, `c76-native-*`) ran on earlier versions of this branch. The code each one tests is unchanged since.
- **Revert**: the final tree with exactly one hunk reverted.
  - The C++ units the hunk touches are rebuilt, then the tests that cover the file run.
  - All 48 code and test hunks were reverted this way, plus an unmodified control, which passes.
- **Mutation**: the final tree with one piece removed or changed inside a hunk, followed by the tests that cover it.
- **Probe**: a short script or test written for one question, run against the final package.
- **Base**: the whole f9144522 tree, built and run with the same tests.

Logs are under `/home/coder/workspace/build/claude-dtensor`:

- GPU runs: `e2e/work/<run>/ranks/*/attempt_0/<rank>/stderr.log`.
  - Summaries: `e2e/chain_prune.log` (final tree), `e2e/chain_args_variants.log` (`va-*`), `e2e/chain_final.log` and `e2e/chain_save_variants.log` (older variants).
- Reverts: `ablate/runs/<path with / as _>-<n>/test-*.log`, with the results in `ablate/results.json`. The load.py and TL1 reverts were rerun with the final test; their results are in `ablate/results-only.json`.
- Mutations and probes: `ablate/mutations/<name>/test-*.log`, with the results in `ablate/mutations.json`, and `ablate/probe-install-call.log`.

## Background

### How Megatron c7601db2 chooses a loader

`_get_checkpoint_format` (megatron/training/checkpointing.py:2344-2362) decides per directory, in this order:

1. A valid `metadata.json` (`check_is_distributed_checkpoint`, megatron/core/dist_checkpointing/core.py:37-46) means torch_dist.
2. `mp_rank_0*` files mean legacy torch.
3. `.metadata` means torch_dcp, or fsdp_dtensor when the run uses Megatron-FSDP.

The native writer always writes `.metadata`. So `metadata.json` is the only thing that tells Megatron a native checkpoint is torch_dist. torch_dist checkpoints need it, and fsdp_dtensor checkpoints must not have it.

- **fsdp_dtensor.** The full load preprocesses the template with the transformer config (2532). It then calls `dcp.load_state_dict` with a `FileSystemReader` and a `DefaultLoadPlanner(allow_partial_load=...)` (2573-2576).
  - The load is strict by default: `allow_partial_load = not strict_fsdp_dtensor_load` (2555), and `strict_fsdp_dtensor_load` defaults to true (training_config.py:760).
  - Only a partial load first runs `validate_fsdp_dtensor_model_load` (2566), which rejects `model.` keys that `.metadata` lacks.
- **torch_dist.** `load_common_state_dict` calls `dcp.load({'common_state/shard_0_1': BytesIO()}, storage_reader=..., no_dist=True)`. It passes no planner and then `torch.load`s the BytesIO (megatron/core/dist_checkpointing/serialization.py:240-251).
  - The sharded tensors load through Megatron's torch_dist strategy.

The load hook (megatron/load.py) wraps `dcp.load` and `dcp.load_state_dict`.

- A filesystem read of a directory that has `.metadata` and no `metadata.json` fills the caller's dict natively.
- Every other call goes to stock DCP.

### How Megatron reads the saved arguments

- **Saving.** `generate_state_dict` puts the run's arguments, an `argparse.Namespace`, under `args` (checkpointing.py:1865-1871).
  - Stock DCP writes every non-tensor value as one byte entry made with `torch.save` (torch/distributed/checkpoint/filesystem.py:346 in torch 2.15).
  - Its default load planner puts `torch.load(..., weights_only=False)` of that entry in the caller's dict (default_planner.py:383-392).
  - So stock stores `args` as one pickled entry, and a load replaces the caller's `args` with a new Namespace.
- **Every fsdp_dtensor resume** starts with a rank-0 probe (`_load_base_checkpoint(..., rank0=True)`, 3044-3052). The probe calls `dcp.load({'args': None, 'iteration': None, 'checkpoint_version': None}, checkpoint_id=...)` (2520-2523).
  - `ckpt_args = state_dict.get('args') or types.SimpleNamespace()` (3094) goes to `_saved_checkpoint_policy` (3098) and to `_maybe_setup_gpt_to_hybrid_load` (3117-3124), which calls `vars(ckpt_args)` (2827).
  - So the probe must return a Namespace for `args`.
- **`--use-checkpoint-args`** runs the same probe from `load_args_from_checkpoint` (2610-2614).
  - It runs before the arguments are validated, and copies every saved value into the live arguments, logging `Setting <name> to <value> from checkpoint`.
  - It reads `checkpoint_version` (2626) and compares it with 3.0 (2777).
- **The full load's template** holds the run's own arguments, from `generate_state_dict` with the fsdp_dtensor format (3488-3498). After the load, `check_checkpoint_args` compares the loaded `args` with the run's (3599-3612).

### The three-pass native load

`model_state.load_checkpoint(path, state_dict, allow_partial_load)` (src/python/bindings.cpp:1032-1040) calls `LoadPythonCheckpoint` (920-930):

1. **Plan.** The existing save walker (`RegisterStateDictRecr`) walks the caller's dict with a `LoadAccessor`.
   - It records only containers and tensor requests. A tensor request holds the template tensor's dtype, global shape and local shard.
   - Each record sits at its FQN, split on dots the way the reader splits it.
2. **Read.** `checkpoint::distcp::ReadCheckpoint(path, tree, allowPartial)` reads `.metadata` and the `.distcp` files.
   - It gives every tensor request a CPU buffer in the checkpoint dtype.
   - A missing requested tensor raises an error. In a partial load the request is emptied instead.
   - It adds every non-tensor entry (scalars, byte blobs) to the tree.
3. **Restore.** The walker walks the dict again with a restoring `LoadAccessor`. Each leaf finds its node by FQN and assigns `slot = decoder(node, current value)`.

Each walker leaf call passes two things:

- its slot: the container and key (dict and key, inner list and index, or a namespace's `__dict__` and field name);
- the decoder that inverts the encoder it uses.

The save accessor ignores both, so saving is unchanged. The walker's type checks and branch order are also unchanged. This is the design approved on 2026-12-05: one slot plus a decoder per encoder.

## Results on the final tree

### GPU runs

"Mismatches" counts logged values that differ from the stock run's value at the same iteration. "`.distcp` opens" counts Python opens of `.distcp` files during the load, per rank. Zero opens means the native loader read the checkpoint.

| Run | Format | Load | Iterations | Mismatches vs stock | `.distcp` opens |
|---|---|---|---|---|---|
| pr-fsdp-fresh20 | fsdp_dtensor | — | 1-20 | 0 | — |
| pr-fsdp-resume30 | fsdp_dtensor | iteration 20 | 21-30 | 0 | 0, 0 |
| pr-fsdp-cpargs-resume30 | fsdp_dtensor | iteration 20, `--use-checkpoint-args` | 21-30 | 0 | 0, 0 |
| pr-fsdp-resume30-save | fsdp_dtensor | iteration 20, then saves iteration 30 | 21-30 | 0 | 0, 0 |
| pr-fsdp-resume40 | fsdp_dtensor | that iteration-30 checkpoint | 31-40 | 0 | 0, 0 |
| pr-td-fresh20 | torch_dist | — | 1-20 | 0 | — |
| pr-td-resume30 | torch_dist | iteration 20 | 21-30 | 0 | 5, 4 (stock DCP) |
| pr-td-cpargs-resume30 | torch_dist | iteration 20, `--use-checkpoint-args` | 21-30 | 0 | 6, 5 (stock DCP) |

- **Stock references.**
  - c76-stock-fresh30 is the reference for the first three fsdp_dtensor rows, and c76-td-stock-fresh30 for the torch_dist rows.
  - c76-stock-fresh40 is the reference for pr-fsdp-resume30-save and pr-fsdp-resume40. It matches c76-stock-fresh30 on iterations 1-30, so stock runs repeat exactly.
- **`--use-checkpoint-args`.** Both runs log 47 `Setting <name> to <value> from checkpoint` lines on rank 0.
  - The same resume on the previous tip of this branch (8440871b, run old-fsdp-cpargs-resume30, loading its own checkpoint) fails on both ranks with `RuntimeError: Checkpoint string sequence is truncated` at `args.moe_router_load_balancing_type`. LD2 (c) and SV4 (c) fix it.
- **Checkpoint files** at iteration 20:
  - fsdp_dtensor: `.metadata`, `__0_0.distcp`, `__1_0.distcp`, `train_state.pt`.
  - torch_dist: the same files plus `metadata.json`.
- **Stored entries, against a stock fsdp_dtensor save** (c76-stock-save10, iteration 10):
  - Both checkpoints hold 185 tensors.
  - 183 match in key, shape and dtype, including all 61 `model.` weights.
  - The other two are the RNG tensors. The native checkpoint names them `rng_state.(0, 0).[list]#0.*` and stock names them `rng_state.(0, 0).0.*`. The `[list]#` naming comes from main's walker, and the native loader reads it.
  - Both store the arguments as one byte entry named `args`.

### CPU tests and checks

- **Full serial ctest** on the final build: 292 tests, covering the Catch cases, `tests/test_dcp_load.py`, and every integration test in its own process (including `tests/test_native_load.py` and `tests/test_native_common_state.py`).
  - 290 passed.
  - `save_then_round_trip_validate` is skipped, because its registry fixture is absent from this build.
  - `package_debug_import` fails because of the devbox image.
    - debug.py, which this branch does not change, imports `megatron.core`.
    - In this image that resolves to a CUDA-built Megatron, and the CPU-only test torch raises `AssertionError: Torch not compiled with CUDA enabled`.
    - With the build directory on `PYTHONPATH`, whose `sitecustomize.py` hides that Megatron, the test passes.
  - TL1 gained its last three checks after this run. Its ctest case passes on the final file.
- **pytest, non-integration tests.**
  - `tests/test_megatron_save.py`: 69 passed. Its integration tests run under ctest.
  - `tests/test_megatron_integration.py`: 20 passed.
- **ruff.**
  - `ruff check --no-fix` on the seven changed Python files reports no finding that f9144522's copies lack. This holds in the worktree and in a checkout named `nvrx_checkpointing`, where import sorting treats the package as first-party (18 findings in both trees).
  - `ruff format --check` would change only `tests/test_dcp_load.py`, by the same 18 lines as f9144522's copy.
- **Format and whitespace.** `git clang-format-23` against f9144522 and `git diff --check` report nothing.
- **clang-tidy** (CI does not run it). The final tree has 9 findings in binding.h, bindings.cpp and torch_bindings.cpp, all on lines that f9144522 already has. f9144522 has 11. No added line has a finding.

## Summary table

| ID | Location | Change | Without it | Evidence |
|---|---|---|---|---|
| IN1 | megatron/integration.py:61 | Call the load-hook installer without arguments | TypeError at startup of every native run | Probe |
| LD1 | megatron/load.py:9-14 (f9144522 9, 20, 23 removed) | Import `io` and `torch`. Drop the imports and context variable of the removed template. | NameError in the hook | Revert |
| LD2 | megatron/load.py:45-61 (f9144522 46-89 replaced) | Send `metadata.json` directories to stock DCP. Load through a model-state root. Load `args` as one pickled entry. Drop the template wrapper. | AttributeError on every native load. EOFError on the torch_dist resume. TypeError on every fsdp_dtensor resume. | GPU, GPU variant, Revert, Mutation |
| SV1 | megatron/save.py:20 | Import Megatron's `save_config` and `CheckpointingConfig` | NameError at the first torch_dist save | Revert |
| SV2 | megatron/save.py:159 | Register the torch_dist common state as `bytes` | The common state is silently dropped. The resume fails with "Missing key ... common_state/shard_0_1". | GPU variant |
| SV3 | megatron/save.py:172-173 | The torch_dist finalize writes `metadata.json` | Megatron detects torch_dcp and the resume fails | GPU variant, Revert |
| SV4 | megatron/save.py:295-315 | Use the run's format for `generate_state_dict`. Pass the transformer config to preprocess. Pickle `args`. Save train state for both formats. | AttributeError at the first fsdp_dtensor save. The resume fails without the train state, and without a pickled `args`. | GPU, GPU variant, Revert, Mutation |
| CT1 | src/benchmark/ckpttest.cpp:1213 | Expect no `metadata.json` | Catch failure | Revert |
| CT2 | src/benchmark/ckpttest.cpp:1366 (f9144522 1367 removed) | Drop the `metadata.json` expectation | Catch failure | Revert |
| DC1 | src/checkpoint/distcp.cpp:1288 (f9144522 1289-1313 removed) | The daemon stops writing `metadata.json` | The fsdp_dtensor resume is read as torch_dist and fails | GPU variant, Revert |
| BH1 | src/python/binding.h:48-56 | `PySlot`, `PyDecoder` | Does not compile | Revert |
| BH2 | src/python/binding.h:64-66 | Virtual `Loading()` and `Restore()` with save defaults | Does not compile | Revert |
| BH3 | src/python/binding.h:86-100 | `RegisterState` overload with slot and decoder. Torch dispatcher takes the slot. | Does not compile | Revert |
| BC1 | src/python/bindings.cpp:4 | Include `distcp.h` | Does not compile | Revert |
| BC2 | src/python/bindings.cpp:390-393 | Strings saved as UTF-8 | Every saved string loses half its bytes | Revert |
| BC3 | src/python/bindings.cpp:413-420 | String lists saved length-prefixed | String lists cannot be split on load | Revert |
| BC4 | src/python/bindings.cpp:452-459 | NumPy cached Gaussian saved as double | The restored NumPy key array is wrong | Revert |
| BC5 | src/python/bindings.cpp:478-598 | One decoder per encoder | Does not compile | Revert |
| BC6 | src/python/bindings.cpp:652-660 | Leaf slot parameter. None leaves load from the checkpoint. | None placeholders stay None, and `args` cannot be unpickled | Revert, Mutation |
| BC7 | src/python/bindings.cpp:670-707 | Scalar, string, bytes, enum, tuple and slice leaves pass slot and decoder | Those leaves keep template values | Revert |
| BC8 | src/python/bindings.cpp:717-729 | List leaves pass slot and decoder | Lists keep template values | Revert |
| BC9 | src/python/bindings.cpp:757-764 | Nested-list elements get the inner list as their slot | Does not compile. With the outer slot: TypeError. | Revert, Mutation |
| BC10 | src/python/bindings.cpp:775 | Torch dispatcher gets the slot | Does not compile | Revert |
| BC11 | src/python/bindings.cpp:830-831 | Dict items get the slot | Does not compile | Revert |
| BC12 | src/python/bindings.cpp:867-930 | `LoadAccessor` and the three-pass load | The load reads nothing. Without the invalid-parent check: segfault. | Revert, Mutation, Probe |
| TB1 | src/python/torch_bindings.cpp:891-892 | A dotted tensor name is a full FQN only at the root | Megatron-FSDP keys lose the `model.` prefix, and the resume fails | Revert, GPU variant |
| TB2 | src/python/torch_bindings.cpp:1042-1077 | Torch dtype, Generator and tensor decoders. Load dispatch. | Does not compile. Empty local shards raise ValueError on the Megatron-FSDP resume. | Revert, Mutation, GPU variant |
| TB3 | src/python/torch_bindings.cpp:1095 | dtype leaves pass slot and decoder | dtypes keep template values | Revert |
| TB4 | src/python/torch_bindings.cpp:1119 | Generator leaves pass slot and decoder | Generators keep their state | Revert |
| TB5 | src/python/torch_bindings.cpp:1134 | Tensor-request helper takes node and slot | Does not compile | Revert |
| TB6 | src/python/torch_bindings.cpp:1151 | The tensor request registers under its parent with the decoder | Tensors are not filled | Revert, Mutation |
| TD1 | tests/test_dcp_load.py:18 (f9144522 19 removed) | Drop the unused `json` import | ruff F401 | Revert |
| TD2 | tests/test_dcp_load.py:330 | 0-dim template for the 0-dim scalar | "Size mismatch ... torch.Size([]) ... torch.Size([1])" (also fails on f9144522) | Revert, Base |
| TD3 | tests/test_dcp_load.py:339 | Compare the 0-dim scalar as saved | Shape assertion fails | Revert |
| TD4 | tests/test_dcp_load.py:356 | Expect no `metadata.json` | NameError | Revert |
| TS1 | tests/test_megatron_save.py:57-60 | Stub `preprocess_fsdp_dtensor_state_dict`. Run config gets `model.transformer`. | ImportError for the whole module (also on f9144522) | Revert, Base |
| TS2 | tests/test_megatron_save.py:86-90 | Stub `megatron.core.dist_checkpointing.core` | ModuleNotFoundError for the whole module | Revert |
| TS3 | tests/test_megatron_save.py:781-788 | Parametrize the train-state test by format | NameError | Revert |
| TS4 | tests/test_megatron_save.py:812-813 | Apply the format parameter. The stub state holds `args`. | The fsdp_dtensor case silently tests torch_dist | Revert, Mutation |
| TS5 | tests/test_megatron_save.py:823 | Pass a model list | TypeError (`model[0]`) | Revert |
| TS6 | tests/test_megatron_save.py:1135 | Expect the `ckpt_format` keyword | Assertion fails (stale on f9144522) | Revert |
| TS7 | tests/test_megatron_save.py:1167-1205 | New test of the fsdp_dtensor save calls | SV4 regressions go unnoticed | Revert of SV4, Mutation |
| TS8 | tests/test_megatron_save.py:1243-1245 | Stub accepts `ckpt_format` | TypeError (stale on f9144522) | Revert |
| TS9 | tests/test_megatron_save.py:1617-1630 | Check the `metadata.json` finalize per format | The SV3 regression goes unnoticed | Revert of SV3 |
| TC1 | tests/test_native_common_state.py:7 (f9144522 8 removed) | Drop the unused `json` import | ruff F401 | Revert |
| TC2 | tests/test_native_common_state.py:161 | Wait for `.metadata` only | TimeoutError | Revert |
| TC3 | tests/test_native_common_state.py:173 | Expect no `metadata.json` | NameError | Revert |
| TL1 | tests/test_native_load.py:1-138 | New test of the native load and the load hook | No test of the native load | Reverts and mutations of LD, BC and TB hunks |
| DM1 | diff.md | This file | — | — |

## Production hunks

### megatron/integration.py

#### IN1 (integration.py:61)

**Change.** Calls `install_dictionary_load()` without arguments. f9144522 passed Megatron's checkpointing module.

**Why.** LD2 (d) removes the installer's module parameter.

**Without it.**

- Probe (`probe-install-call.log`): calling the installer with a module raises `TypeError: install() takes 0 positional arguments but 1 was given`.
- In Megatron this line runs at startup whenever `megatron.training.checkpointing` is loaded and has `FileSystemReader` (integration.py:57-61), as in every GPU run. Every native run would fail there.
- Revert: unit tests pass, because their fake Megatron has no checkpointing module with `FileSystemReader`, so the line never runs.

### megatron/load.py

#### LD1 (load.py:9-14)

**Change.**

- Imports `io` and `torch`, which LD2 (c) uses to unpickle `args`.
- Removes the `ContextVar` and `ModuleType` imports and the `_BOOTSTRAP_TEMPLATE` context variable. Only the code that LD2 (c) and (d) remove used them.

**Without it.** Revert: the native load test fails with `NameError: name 'torch' is not defined`. Ruff reports F821 for `io` and `torch`, and F401 for `ModuleType`.

#### LD2 (load.py:45-61)

**Change.** This one hunk makes four changes:

- (a) Line 45 sends every read of a directory with `metadata.json` to stock DCP. f9144522 did that only when a planner was passed and it was not DCP's default planner.
- (b) Lines 51-53 load through a model-state root: `create_root(0, rank, world_size, [], world_size).load_checkpoint(directory, state, allow_partial_load)`. f9144522 called a module-level `checkpoint.load_checkpoint(..., rank=, world_size=, allow_partial_load=)`.
- (c) Lines 48-49 and 54-55: when the caller's dict has `args`, the hook sets it to None before the load and unpickles the loaded bytes after it (`torch.load(io.BytesIO(...), weights_only=False)`).
  - f9144522 instead put the live arguments into the probe's `args: None` placeholder, as a template for decoding saved fields.
- (d) `install()` (61) no longer takes Megatron's checkpointing module or wraps `_load_base_checkpoint`. That wrapper only recorded the live arguments for (c)'s old template.

**Why.**

- (a) `metadata.json` is Megatron's own torch_dist marker.
  - Megatron's torch_dist common-state read passes no planner, and its BytesIO placeholder can only be filled by stock DCP.
  - The native loader is for fsdp_dtensor checkpoints, which never have `metadata.json` (DC1, SV3).
- (b) The extension has no module-level `load_checkpoint`. f9144522 already binds it as a method of `model_state` with the arguments `path`, `state_dict` and `allow_partial_load` (bindings.cpp:1032-1040).
  - `create_root` only builds a local state tree. It does not contact the daemon (bindings.cpp:96).
  - An empty peer list with `ranks_per_peer = world_size` means one local peer (bindings.cpp:966).
- (c) SV4 (c) saves `args` as one pickled byte entry, as stock does ([Background](#how-megatron-reads-the-saved-arguments)).
  - With the slot set to None, the walker registers `args` as one leaf, and the None-slot rule (BC6) loads the entry as `bytes`.
  - Unpickling gives the caller the saved Namespace, which is what stock DCP puts there.
  - Without the None, the full load's template Namespace would be walked field by field and would never receive the entry.
  - The `"args" in state` checks keep every other caller's dict unchanged. Megatron also calls `dcp.load` with dicts that have no `args`, for example `{"model": ..., "optimizer": ...}` (megatron/core/distributed/fsdp/src/megatron_fsdp/experimental/checkpoint.py:85-87) and single-tensor reads (megatron/core/transformer/fsdp_dtensor_checkpoint.py:1075-1077).
- (d) After (c), nothing reads the recorded arguments. Keeping the wrapper would leave a wrapper with no effect around every `_load_base_checkpoint` call.

**Without it.**

- **(a) and (b), GPU on f9144522's hook.** Every load sent to the native path raises `AttributeError: module 'nvrx_checkpointing.checkpoint' has no attribute 'load_checkpoint'`:
  - on the Megatron-FSDP resume (run abl-oldload-resume30);
  - on the torch_dist resume (run r1-td-oldload-resume30), where it comes from `load_common_state_dict` (serialization.py:242).
- **Only (b) applied, GPU.** The torch_dist resume fails with `EOFError` in `torch.load` (serialization.py:251; run r2-td-a1-resume30). The planner-less common-state read goes native. The walker has no branch for the BytesIO placeholder, so it stays empty.
- **(b), Revert.** The native load test fails with the same `AttributeError`.
- **(c), GPU variants on the final tree.**
  - va-unpickle-resume30, without the unpickling: every resume fails on both ranks with `TypeError: vars() argument must have __dict__ attribute` at checkpointing.py:2827, reached from 3118. The probe returns `bytes` for `args`.
  - va-null-resume30, without the None: the probe passes, but the full load fails on both ranks with `TypeError: a bytes-like object is required, not 'Namespace'` in the hook, called from checkpointing.py:2574 and 3514. The template Namespace stays in place.
  - The previous tip's template decoding (8440871b, run old-fsdp-cpargs-resume30): the `--use-checkpoint-args` resume fails with `RuntimeError: Checkpoint string sequence is truncated` at `args.moe_router_load_balancing_type`. That probe runs before argument validation, so the live values can have other types than the saved ones (for example, a string where a string list was saved).
- **(c), Mutations.**
  - no-args-null: the same `TypeError` as va-null-resume30.
  - no-args-unpickle: `loaded["args"]` is the pickled bytes instead of `Namespace(lr=0.5)`.
  - args-null-always, which sets `args` even when the caller's dict lacks it: the dict gains `{'args': Namespace(lr=0.5)}`.
  - args-unpickle-always, which unpickles even when the dict lacks `args`: `KeyError: 'args'`.
- **(d)** fixes no failure. It removes code that (c) leaves without effect. IN1 follows from the new signature.

**How it fixes it.** fsdp_dtensor resumes load natively, and `args` comes back as the saved Namespace. torch_dist resumes load through stock DCP. Both match stock Megatron exactly, with and without `--use-checkpoint-args` ([Results](#results-on-the-final-tree)).

### megatron/save.py

#### SV1 (save.py:20)

**Change.** Imports `CheckpointingConfig` and `save_config` from `megatron.core.dist_checkpointing.core`.

**Why.** SV3 writes `metadata.json` with Megatron's own writer. The file is then exactly what a stock torch_dist save writes.

**Without it.** Revert: `NameError: name 'save_config' is not defined` on every torch_dist save on rank 0 (18 unit tests fail). Ruff reports F821 twice.

#### SV2 (save.py:159)

**Change.** Registers the serialized torch_dist common state as `bytes` (`buffer.getvalue()`) instead of `memoryview(buffer.getvalue())`.

**Why.** The walker encodes `bytes` leaves. It has no branch for `memoryview`, and in recursive mode it drops unknown types without a message: the `else if (recursive)` branch at bindings.cpp:776-795 only handles dicts and namespaces.

**Without it.**

- GPU variant (runs abl-memview-td-fresh20 and abl-memview-td-resume30): the torch_dist checkpoint has no `common_state/shard_0_1`. The resume fails in `load_common_state_dict` with `RuntimeError: Missing key in checkpoint state_dict: common_state/shard_0_1.`
- Revert: unit tests pass, because they stub the native root.

**How it fixes it.** The common state is saved as one raw byte entry. Stock `load_common_state_dict` reads it into its BytesIO.

#### SV3 (save.py:172-173)

**Change.** For torch_dist saves, rank 0 adds a finalize step `save_config(CheckpointingConfig("torch_dist"), checkpoint_dir)`. It is added before the integrity-manifest step.

**Why.**

- Megatron recognizes torch_dist only by `metadata.json`, and DC1 stops the daemon from writing it for every checkpoint. Writing it in the torch_dist save marks exactly the torch_dist checkpoints.
- The step runs after the checkpoint is durable, before the integrity manifest (which hashes every file in the directory), and before the tracker names the iteration.
- Writing the file in the Python finalize, instead of writing and then deleting it in the daemon, was the user's choice.

**Without it.**

- GPU variant (s3-td-fresh20 saved without this step; s3-td-resume30 resumed on the then-final package):
  - The save matches stock on iterations 1-20, but the checkpoint has no `metadata.json`.
  - On resume, Megatron detects torch_dcp (checkpointing.py:2351-2356).
  - No load template is built:
    - the torch_dist template is built only when the detected format is torch_dist (3156);
    - the torch_dcp and fsdp_dtensor templates are built only when the run's format is one of them (3406, 3425).
  - The torch_dcp branch loads into `None` (2511-2517). Both ranks fail with `TypeError: argument of type 'NoneType' is not iterable` in the load hook, called from checkpointing.py:2515.
- Revert: `test_prepared_sync_save_finishes_integrity_before_return[torch_dist]` fails because the config step is missing. Ruff reports F401 twice for the now-unused SV1 imports.

#### SV4 (save.py:295-315)

**Change.** This one hunk makes four changes:

- (a) Line 295 passes `ckpt_format=ckpt_format` to `generate_state_dict`, instead of `"torch_dist"`.
- (b) Lines 302-303 pass `get_run_config().model.transformer` to `preprocess_fsdp_dtensor_state_dict`, instead of `args`.
- (c) Lines 304-306 replace the fsdp_dtensor state's `args` with its `torch.save` bytes.
- (d) Lines 309-315 build the train-state sidecar on rank 0 for both formats. f9144522 built it only inside the torch_dist `elif rank == 0` branch.

**Why.**

- (a) `generate_state_dict` builds the model and optimizer state per format (checkpointing.py:1895-1936).
  - torch_dist calls `model.sharded_state_dict(...)`, which Megatron-FSDP's wrapper does not have.
  - fsdp_dtensor calls `state_dict_for_save_checkpoint()` and the optimizer's fsdp_dtensor path.
- (b) c7601db2's `preprocess_fsdp_dtensor_state_dict` takes the transformer config. Stock passes `cfg.model.transformer` on save (checkpointing.py:1148) and on load (2532).
- (c) Stock DCP stores `args` the same way: one byte entry made with `torch.save` ([Background](#how-megatron-reads-the-saved-arguments)).
  - Without it, the walker saves the Namespace field by field. The load could then only decode those fields with the types of a template Namespace.
  - The probe has no template (`args: None`). Under `--use-checkpoint-args`, the live arguments are not validated yet, so their types differ from the saved ones.
  - One pickled entry restores exactly the saved Namespace, as stock does. LD2 (c) is the load side.
- (d) Stock writes `train_state.pt` for every format: it builds it at checkpointing.py:990-998 and rank 0 writes it at 1350-1358. A resume reads consumed samples from it (3564-3572, 3622-3625).

**Without it.**

- (a) GPU, run c76-native-fresh20 with f9144522's save.py: the first save, at iteration 10, fails with `AttributeError: 'MegatronFSDP' object has no attribute 'sharded_state_dict'`. The error is raised at checkpointing.py:1896 in `generate_state_dict`, called from f9144522's save.py.
- (b) GPU variant s5b-fsdp-fresh20, which passes `args` again: the first save fails on both ranks with `AttributeError: 'Namespace' object has no attribute 'gated_linear_unit'`. The error is raised in `preprocess_fsdp_dtensor_state_dict` (checkpointing.py:2058).
- (c) GPU variant on the final tree (va-pickle-fresh20 saved without (c); va-pickle-resume30 resumed on the final package):
  - The save matches stock on iterations 1-20, but the checkpoint stores `args.*` fields instead of one `args` entry.
  - The resume fails on both ranks with `EOFError: Ran out of input` in the hook's unpickling (load.py:55), called from the probe at checkpointing.py:2522. The checkpoint has no `args` entry, so the slot stays None.
  - Mutation no-args-pickle: TS7 fails with `TypeError: a bytes-like object is required, not 'types.SimpleNamespace'`.
- (d) GPU variant (s5c-fsdp-fresh20 saved with f9144522's train-state branch; s5c-fsdp-resume30 resumed on the then-final package):
  - The save matches stock on iterations 1-20, but the checkpoint has no `train_state.pt`.
  - On resume, Megatron reads consumed samples from the saved arguments instead (checkpointing.py:3626-3630). The arguments no longer hold them, so consumed samples restart at 0.
  - With `--train-samples`, `backfill_consumed_samples_from_iteration` then fails on both ranks with `AssertionError: Only backward compatibility support for iteration-based training` (training.py:5942-5945).
  - Iteration-based runs would instead estimate the count as iteration × global batch size (training.py:5947).
- Revert of the whole hunk:
  - `test_save_publishes_training_state_after_durability[*-fsdp_dtensor]` fails with `FileNotFoundError: .../iter_0000120/train_state.pt`.
  - `test_fsdp_dtensor_save_preprocesses_state_and_pickles_arguments` fails with the `TypeError` above.

**How it fixes it.** The fsdp_dtensor save builds the same state dict as stock Megatron-FSDP, stores `args` as stock does, and writes `train_state.pt`. Fresh and resumed fsdp_dtensor runs match stock exactly ([Results](#results-on-the-final-tree)).

### src/checkpoint/distcp.cpp

#### DC1 (distcp.cpp:1288, f9144522 lines 1289-1313 removed from `WriteMetadata`)

**Change.** The daemon's metadata writer no longer writes `metadata.json`.

- f9144522 wrote it for every checkpoint unless the tree had a root `__nvrx_native_state_rank_N__` blob.
- No writer creates that blob. Only debug.py:370 still reads the name.

**Why.** An fsdp_dtensor checkpoint must not have `metadata.json`, or Megatron loads it as torch_dist ([Background](#how-megatron-c7601db2-chooses-a-loader)). SV3 writes the file for torch_dist saves.

**Without it.**

- GPU variant (run abl-mdjson-resume30):
  - The resume loads checkpoint abl-fsdp-mdjson-ckpt: a native Megatron-FSDP checkpoint plus the exact `metadata.json` that f9144522's daemon writes (`{"sharded_backend": "torch_dist", "sharded_backend_version": 1}`).
  - Megatron detects torch_dist and fails with `RuntimeError: Missing key in checkpoint state_dict: common_state/shard_0_1.`, because an fsdp_dtensor checkpoint has no common-state blob.
- Revert:
  - `test_common_state_is_embedded_and_fresh_for_each_checkpoint` and `test_daemon_embeds_fresh_common_state` fail (`assert not (... / 'metadata.json').exists()`).
  - The native load test fails: the hook sends the checkpoint to stock DCP (`'stock iter_1' is None`).
  - The Catch case "checkpoint scalars occupy eight typed bytes beside opaque blobs" fails its `CHECK_FALSE` at ckpttest.cpp:1213.

### src/python/binding.h

#### BH1 (binding.h:48-56)

**Change.** Adds two types:

- `PySlot {container, key}`: where a leaf lives in the caller's Python state.
- `PyDecoder`: a function pointer that builds the Python value from the loaded node and the slot's current value.

**Why.** The walker hands each leaf's slot and decoder to the accessor. The load then uses the same traversal and type checks as the save.

**Without it.** Revert: bindings.cpp does not compile (`unknown type name 'PySlot'`, `unknown type name 'PyDecoder'`).

#### BH2 (binding.h:64-66)

**Change.** Adds virtual `Loading()` (default `false`) and `Restore(node, slot, decoder)` (default no-op) to `PyStateDictAccessor`.

**Why.**

- The walker asks `Loading()` where loading differs from saving: None leaves (BC6) and tensor requests (TB2).
- The walker calls `Restore()` after a leaf is registered.
- The defaults keep the save accessor unchanged.

**Without it.** Revert: compile errors (`use of undeclared identifier 'Restore'`, and `only virtual member functions can be marked 'override'` for `Loading` and `Restore`).

#### BH3 (binding.h:86-100)

**Change.**

- Adds a `RegisterState(parent, name, data, slot, decoder)` overload. It registers through the existing virtual `RegisterState`, then calls `Restore` with the node it got back.
- `TryRegisterTorchStateDict` takes the slot.

**Why.** Each walker leaf needs one call that registers the leaf and restores it. The torch dispatcher needs the slot for tensors, dtypes and generators.

**Without it.** Revert: `no matching member function for call to 'RegisterState'` at the walker leaves, and `no matching function for call to 'TryRegisterTorchStateDict'`.

### src/python/bindings.cpp

#### BC1 (bindings.cpp:4)

**Change.** Adds `#include "distcp.h"`.

**Why.** `LoadPythonCheckpoint` calls `checkpoint::distcp::ReadCheckpoint`.

**Without it.** Revert: `no member named 'distcp' in namespace 'checkpoint'`.

#### BC2 (bindings.cpp:390-393)

**Change.** `StringBlob` stores the string's UTF-8 bytes (`PyUnicode_AsUTF8AndSize`).

**Why.**

- f9144522 converted to `wchar_t`, which is 4 bytes on Linux, and kept `len * 2` bytes: half of every string. The rest cannot be recovered. For example, `"cosine-é"` is stored as the UTF-32 bytes of `"cosi"`.
- The bug is on main (`StringBlob` since 213d3536). It affects every string leaf the walker saves. In Megatron's fsdp_dtensor state these are the scheduler's `lr_decay_style` and `wd_incr_style` (optimizer_param_scheduler.py:413, 418).
- UTF-8 is the approved encoding.

**Without it.**

- Revert: the native load test gets `'c\x00\x00\x00o\x00\x00\x00s\x00\x00\x00i\x00\x00\x00'` instead of `'cosine-é'`, and `['a\x00', 'b\x00\x00\x00']` instead of `['a', 'bc']`.
- Megatron, from the code: by default neither `--override-opt_param-scheduler` nor `--use-checkpoint-opt_param-scheduler` is set (training_config.py:262, 267). The scheduler then asserts that the saved decay style equals the configured one (optimizer_param_scheduler.py:440-444, 486-492), so a truncated value fails the resume. The GPU runs pass `--override-opt_param-scheduler`, which skips that check (436-438).

**How it fixes it.** The blob holds the exact UTF-8 bytes, and `StringValue` (BC5) decodes them.

#### BC3 (bindings.cpp:413-420)

**Change.** `StringTupleBlob` writes each element as a `uint64` byte length followed by its UTF-8 bytes.

**Why.** f9144522 concatenated the truncated `wchar_t` bytes of all elements without boundaries, so a list of strings could not be split back. Length-prefixed elements are the approved encoding.

**Without it.** Revert: the native load test fails with `RuntimeError: Checkpoint string sequence is truncated`. The decoder reads a length the old encoder never wrote.

**How it fixes it.** `StringTupleValue` (BC5) reads a length and then that many bytes for each element.

#### BC4 (bindings.cpp:452-459)

**Change.** The NumPy RNG state's cached Gaussian (`np.random.get_state()[4]`) is stored as `double`.

**Why.**

- f9144522 cast it to `float` and stored 4 bytes, which loses precision.
- A restored NumPy generator that holds a cached Gaussian would then return a different next normal sample. Megatron saves `np.random.get_state()` in every checkpoint (`rng_state.(0, 0).[list]#0.np_rng_state`).
- float64 is the approved encoding.

**Without it.** Revert: the decoder reads an 8-byte Gaussian at the end of the blob. With the 4-byte encoder, the key array ends 4 bytes early, and the test's `np.array_equal` on the restored keys fails.

#### BC5 (bindings.cpp:478-598)

**Change.** Adds one decoder for each existing encoder:

| Decoder | Restores |
|---|---|
| `ScalarValue` | Scalars, read by their stored type and then converted to the template's type (`bool`, `IntEnum`) |
| `StringValue` | Strings |
| `BytesValue` | Bytes |
| `SliceValue` | Slices |
| `TrivialTupleValue` | int and float tuples and lists |
| `StringTupleValue` | String tuples and lists |
| `EnumListValue` | Enum lists, using the template's element types |
| `PythonRngStateValue` | `random.getstate()` |
| `NumPyRngStateValue` | `np.random.get_state()` |
| `CheckpointValue` | None slots: a scalar becomes a number, a blob becomes `bytes`, and anything else leaves the slot unchanged |

`BlobView` and `BlobValues` are the helpers they share.

**Why.** Each decoder inverts one encoder, so a value the walker saved loads back with its Python type.

**Without it.**

- Revert: compile errors (`use of undeclared identifier 'StringTupleValue'`, `'TrivialTupleValue'`, and so on).
- The native load test asserts that every leaf type round-trips. The reverts of BC7 and BC8 show what each decoder restores.

#### BC6 (bindings.cpp:652-660)

**Change.**

- `RegisterStateDictRecrContainerItem` takes the leaf's slot.
- When loading, a None leaf registers an empty value with `CheckpointValue`.

**Why.**

- Megatron's fsdp_dtensor probe passes None placeholders (`iteration`, `checkpoint_version`) and reads them back (checkpointing.py:2520-2523). It uses `checkpoint_version` at 2626, 2777 and 3462-3464. The hook also sets `args` to None (LD2 (c)).
- Stock DCP fills None placeholders from the checkpoint.
- The approved rule: a None slot takes its Python type from the checkpoint.

**Without it.**

- Revert: compile errors (`use of undeclared identifier 'slot'`).
- Mutation no-none-slot: the native load test fails with `EOFError: Ran out of input`. `args` stays None, so the hook unpickles nothing. In Megatron, every fsdp_dtensor resume would fail the same way in its probe.

#### BC7 (bindings.cpp:670-707)

**Change.** These leaves pass their slot and decoder: scalars, strings, bytes, enums, tuples (Python RNG state, NumPy RNG state, string, int and float tuples) and slices. The float-tuple branch became a block because its line grew.

**Without it.** Revert: these leaves are registered without decoders, so the load leaves the template values in place. The native load test reports `flag False != True` and `window slice(0, 1, 1) != slice(1, 5, 2)`, among others.

#### BC8 (bindings.cpp:717-729)

**Change.** String, int, float and enum list leaves pass their slot and decoder.

**Without it.** Revert: `params [0, 0] != [3, 1]` and `names ['', ''] != ['a', 'bc']`.

#### BC9 (bindings.cpp:757-764)

**Change.** Each element of a list of lists gets the slot `(inner list, index)`.

**Why.** The walker saves each element of a nested list as its own leaf (`key.[list]#i.[list]#j`). Each element must go back into its inner list.

**Without it.**

- Revert: compile error (`no matching function for call to 'RegisterStateDictRecrContainerItem'`).
- Mutation outer-slot-for-nested-list, which passes the outer slot instead: `TypeError: 'int' object is not iterable`, because the first element replaces the whole list.

#### BC10 (bindings.cpp:775)

**Change.** The torch dispatcher receives the slot.

**Without it.** Revert: compile error (`no matching function for call to 'TryRegisterTorchStateDict'`).

#### BC11 (bindings.cpp:830-831)

**Change.** Every dict item gets the slot `(dict, key)`.

**Without it.** Revert: compile error (`no matching function for call to 'RegisterStateDictRecrContainerItem'`).

#### BC12 (bindings.cpp:867-930)

**Change.** Adds `LoadAccessor` and the three-pass `LoadPythonCheckpoint`. f9144522's body was empty.

- `Loading()` returns true.
- `GetNodeId` returns an empty name for the invalid handle, as the save accessor does (bindings.cpp:337).
- `RegisterState` builds the FQN from the parent's path. It returns nothing for an invalid parent, as the save accessor does (bindings.cpp:208, 243).
- `RegisterStateByFQN`:
  - In the plan pass it records only dicts and tensor requests. `FindOrAddNodeByFQN` splits the FQN on dots the way the reader does.
  - In the restore pass it looks the node up by FQN.
- `Restore` assigns `slot = decoder(tree, node, current)` in the restore pass.
- The snapshot hooks (`AcquireTensorObjectRefForSnapshot`, `RetainQuantHeader`, `RetainBlobData`) do nothing, because a load snapshots nothing.
- `LoadPythonCheckpoint` runs plan, `ReadCheckpoint` and restore. The read buffers live until the restore pass ends.

**Without it.**

- Revert to f9144522's empty body: the load returns without reading. The native load test fails first at the hook's unpickling (`EOFError: Ran out of input`), because `args` stays None.
- Mutation no-restore: the same failure.
- Mutation probe-no-invalid-parent-guard crashes the process (`Fatal Python error: Segmentation fault`).
  - The probe saves `{"a": 5, "b": 1}` and loads it into `{"a": {"b": {"c": 1}}, "b": 0}`.
  - The checkpoint's `a` is a scalar, so `a.b` has no node. The walker continues below it with an invalid parent.
  - Taking the path of an invalid handle reads out of bounds, because `StateTree::GetNode` has no bounds check.
  - With the check, the template keeps `a` and loads `b` (probe-control passes).

**How it fixes it.** The caller's dict is filled in place. Tensors are copied in place (TB2); every other leaf is assigned to its slot.

### src/python/torch_bindings.cpp

#### TB1 (torch_bindings.cpp:891-892)

**Change.** A tensor name that contains dots is treated as a full FQN only at the root. Under a parent, it registers relative to that parent.

**Why.**

- Megatron `ShardedTensor` keys are registered at the root with their global key (for example `decoder.layers.0.mlp.weight`), so they are full FQNs.
- Megatron-FSDP's fsdp_dtensor state is a nested dict whose keys contain dots (`model` → `module.decoder.layers.0.….weight`). Stock DCP names that tensor `model.module.decoder.….weight`.
- f9144522 registered it at the root as `module.decoder.….weight`, dropping `model.`.

**Without it.**

- Revert: the native load test's DTensor under `model` → `module.weight` stays zero (5 of 6 elements differ).
- GPU variant (cuda-dotted-fqn: the tree with only this hunk reverted; runs dotted-fsdp-fresh20 and dotted-fsdp-resume30):
  - The fresh run matches stock on iterations 1-20.
  - Its checkpoint stores all 61 model weights as `module.…` instead of `model.module.…`.
  - The resume's load requests `model.module.…`, so both ranks fail with `RuntimeError: distcp: missing checkpoint tensor 'model.module.embedding.word_embeddings.weight'`, called from checkpointing.py:2574.

**How it fixes it.** The node becomes a child of its parent, named with the dotted key, so its FQN is `model.module.….weight`.

- That is the key the load requests.
- It is also the key stock DCP writes: the final checkpoint's 61 `model.` weights match a stock fsdp_dtensor save's keys, shapes and dtypes ([Results](#results-on-the-final-tree)).

#### TB2 (torch_bindings.cpp:1042-1077)

**Change.**

- Forward declarations of f9144522's `TorchDtypeObject` and `TryRegisterTorchLoadStateDict`. Both are defined at the end of the file, after their first use here.
- `TorchDtypeValue` turns a saved dtype id back into `torch.<dtype>`.
- `TorchGeneratorValue` calls `set_state` on the template's Generator and returns that same object.
- `TorchTensorValue` copies the loaded shard into the template's local tensor in place (`_local_tensor` for a DTensor) and returns the same object. It leaves the tensor untouched in two cases:
  - the request was emptied (a tensor absent from the checkpoint, in a partial load);
  - the shard has no local elements.
- When loading, every torch tensor becomes a tensor request (`TryRegisterTorchLoadStateDict`) before the save branches run.

**Why.**

- Megatron uses the template tensors (model parameters, optimizer states) as soon as the load returns. They must be filled in place, as stock DCP does.
- Megatron-FSDP shards each parameter across data-parallel ranks, and some ranks have empty local shards.
- A partial load leaves absent tensors untouched, as stock DCP does.

**Without it.**

- Revert: compile errors (`TorchGeneratorValue` and `TorchTensorValue` undeclared).
- Mutation no-generator-decoder: the Generator keeps its fresh state, so `torch.equal(generator.get_state(), ...)` fails.
- Mutation no-monostate-guard: `RuntimeError: std::get: wrong index for variant` for the absent tensor in the partial load.
- Mutation no-tensor-requests: the DTensor stays zero (5 of 6 elements differ).
- GPU variant (build without the empty-shard check, run min-fsdp-resume30): the Megatron-FSDP resume fails with `ValueError: both buffer length (0) and count (-1) must not be 0` (`torch.frombuffer` on an empty buffer). The two tensors are `model.module.decoder.layers.0.self_attention.linear_qkv.layer_norm_weight` and `model.module.embedding.word_embeddings.weight`, which are empty on one rank each.

#### TB3 (torch_bindings.cpp:1095)

**Change.** dtype leaves pass their slot and `TorchDtypeValue`.

**Without it.** Revert: `{'dtype': torch.float32} != {'dtype': torch.bfloat16}`; the template value stays.

#### TB4 (torch_bindings.cpp:1119)

**Change.** Generator leaves pass their slot and `TorchGeneratorValue`.

**Without it.** Revert: the restored generator's state differs from the saved one (`torch.equal(...)` fails). Megatron's RNG tracker holds Generators when its states are graph-safe (megatron/core/tensor_parallel/random.py:238-241).

#### TB5 (torch_bindings.cpp:1134)

**Change.** `TryRegisterTorchLoadStateDict` takes the parent node and the slot.

**Without it.** Revert: compile errors (`use of undeclared identifier 'node'` and `'slot'`).

#### TB6 (torch_bindings.cpp:1151)

**Change.** The tensor request registers under its parent with the slot and `TorchTensorValue`. f9144522 used `RegisterStateByFQN(key, ...)`.

**Why.** The request's FQN must include the parent's path (`model.module.weight`, not `module.weight`), and the restore pass needs the decoder.

**Without it.** Revert, and mutation tensor-fqn-from-key: the native load test's DTensor stays zero (5 of 6 elements differ).

## Test hunks

The test hunks do one of three things:

- make f9144522's tests pass again where f9144522 itself already fails them;
- follow the `metadata.json` move (DC1, SV3);
- add the checks that catch the production regressions above.

### src/benchmark/ckpttest.cpp

- **CT1 (ckpttest.cpp:1213)** expects no `metadata.json` (`CHECK_FALSE`) in the scalar-layout case.
  - Revert: the Catch case fails its `CHECK` at 1213, because DC1 stopped writing the file.
- **CT2 (f9144522 1367 removed)** removes `CHECK(exists(metadata.json))` from the server save case.
  - Revert: the case fails that `CHECK` on both of its saves.

### tests/test_dcp_load.py

- **TD1 (f9144522 19 removed)** drops `import json`, which TD4 leaves unused.
  - Revert: ruff F401.
- **TD2 (330)** uses a 0-dim template for `"scalar"`.
  - The writer stores 0-dim tensors as 0-dim, through the DTensor path (torch_bindings.cpp:1078-1080). Stock DCP therefore refuses a `[1]` template.
  - Revert: `ValueError: Size mismatch between saved torch.Size([]) and current: torch.Size([1]) for scalar`.
  - Base: f9144522 fails this test with the same error.
- **TD3 (339)** compares the loaded 0-dim scalar with the saved one.
  - Revert: `The values for attribute 'shape' do not match: torch.Size([]) != torch.Size([1])`.
- **TD4 (356)** expects no `metadata.json` (DC1).
  - Revert: `NameError: name 'json' is not defined`, and ruff F821.

### tests/test_megatron_save.py

- **TS1 (57-60)** stubs `preprocess_fsdp_dtensor_state_dict` in the fake `megatron.training.checkpointing`, and gives the fake run config `model.transformer` (SV4 (b)).
  - Revert: `ImportError: cannot import name 'preprocess_fsdp_dtensor_state_dict'`, so no test in the module runs.
  - Base: f9144522 fails the whole module the same way. Its save.py imports the name, but its test fixture does not provide it.
- **TS2 (86-90)** stubs `megatron.core.dist_checkpointing.core` (SV1).
  - Revert: `ModuleNotFoundError` for the whole module.
- **TS3 (781-788)** parametrizes `test_save_publishes_training_state_after_durability` by `ckpt_format`.
  - Revert: `NameError: name 'ckpt_format' is not defined`, because TS4 uses it.
- **TS4 (812-813)** sets `args.ckpt_format` to the parameter, and stubs `generate_state_dict` with a state that holds `args`, as Megatron's does.
  - Revert: the test passes, but both parameters then run torch_dist, and the fsdp_dtensor case cannot catch an SV4 (d) regression. With TS4, reverting SV4 fails the fsdp_dtensor cases (`FileNotFoundError: .../train_state.pt`).
  - Mutation train-state-test-without-args, which keeps the format but drops the stub: `KeyError: 'args'` in the fsdp_dtensor cases, because SV4 (c) pickles `args`.
- **TS5 (823)** passes the model as a list.
  - The fsdp_dtensor branch indexes `model[0]`, as f9144522's branch already did.
  - Revert: `TypeError: 'object' object is not subscriptable`.
- **TS6 (1135)** expects `ckpt_format` among the keywords passed to `save_state_dict_checkpoint`.
  - f9144522's save.py already passes it, so this assertion was stale on f9144522. The ImportError hid that.
  - Revert: `Left contains 1 more item: {'ckpt_format': 'torch_dist'}`.
- **TS7 (1167-1205)** adds `test_fsdp_dtensor_save_preprocesses_state_and_pickles_arguments`. It checks that an fsdp_dtensor save:
  - builds the state dict with `fsdp_dtensor`;
  - preprocesses with the run config's transformer config and the first model chunk;
  - saves the preprocessed state with `ckpt_format="fsdp_dtensor"` and `args` as `torch.save` bytes that unpickle to the generated Namespace.
  - It catches SV4 (a), (b) and (c). Removing the test fails nothing, but reverting SV4 fails it, and so does mutation no-args-pickle.
- **TS8 (1243-1245)** lets the stub accept and check `ckpt_format`.
  - The assertion was stale on f9144522 for the same reason as TS6.
  - Revert: `TypeError: save_state() got an unexpected keyword argument 'ckpt_format'`.
- **TS9 (1617-1630)** parametrizes `test_prepared_sync_save_finishes_integrity_before_return` by format.
  - It checks that the torch_dist save writes the config (`metadata.json`) before the integrity manifest, and that fsdp_dtensor does not write it.
  - Removing it fails nothing. Reverting SV3 fails it (`PosixPath(...) != ('torch_dist', ...)`).

### tests/test_native_common_state.py

- **TC1 (f9144522 8 removed)** drops `import json`, which TC3 leaves unused.
  - Revert: ruff F401.
- **TC2 (161)** waits for `.metadata` only.
  - Revert: `TimeoutError: checkpoint daemon did not publish ...`, because the daemon no longer writes `metadata.json` (DC1).
- **TC3 (173)** expects no `metadata.json`.
  - Revert: `NameError: name 'json' is not defined`. The old assertion reads the file DC1 removed.

### tests/test_native_load.py

**TL1 (new file, 138 lines).** This is the only test of the native load (`load_checkpoint`) and of the load hook (`_wrap_load`).

It saves one state dict through the daemon and loads it, through the hook, into a template with different values. It checks:

- a sharded DTensor filled in place, keeping its identity;
- a 0-dim tensor;
- a None placeholder;
- float, bool (type kept) and UTF-8 string values, including a non-ASCII character;
- bytes;
- a float tuple, int and string lists, and a nested int list;
- an `IntEnum` (type kept) and a slice;
- Python and NumPy RNG states;
- a `torch.dtype`;
- a `torch.Generator`, restored in place and keeping its identity;
- a list of dicts;
- an `argparse.Namespace` filled in place. Its None field comes back as bytes, per the None-slot rule;
- `args` saved as `torch.save` bytes, returned as the saved Namespace while the caller's live Namespace stays unchanged;
- a tensor absent from the checkpoint, untouched in a partial load;
- a dict without `args`, which gets no `args` key;
- the error for the absent tensor in a strict load (`missing checkpoint tensor 'absent'`);
- a directory with `metadata.json`, which goes to the wrapped stock function.

The reverts and mutations of LD1, LD2, BC2-BC4, BC6-BC9, BC12, DC1 and TB1-TB6 each fail one of these checks, as listed in their sections.

The file-level `noqa` adds `PLR0915`: the test has 51 statements, one over ruff's limit. tests/test_megatron_integration.py waives the same rule at file level.

### diff.md

**DM1.** This file. It is a review aid with no effect on the build or the tests.

## Not in this diff

Earlier versions of this branch (up to 8440871b) had these changes. They are gone because nothing failed without them, or because LD2 (c) and SV4 (c) made them unused:

- **Sharded-state metadata with the run's format** (save.py:266). It changed only a save-log line (`dp_reshardable` instead of `fsdp_dtensor`). For fsdp_dtensor, `generate_state_dict` already updates the optimizer metadata with fsdp_dtensor values (checkpointing.py:1928-1936), and the model state does not use the metadata (1906-1907). f9144522's `"torch_dist"` stays.
- **Removal of ckpttest's writer-rule check** (f9144522 ckpttest.cpp:1225-1230). DC1 makes the check always pass, but it does not fail, so f9144522's block stays.
- **A nested `{"model": {"module.bias": ...}}` entry in `tests/test_dcp_load.py`.** It covered TB1, which TL1's `model` → `module.weight` DTensor now covers.
- **Namespace restore into a copy, a dict branch in `CheckpointValue`, and a shared `Sequence` helper.** They decoded `args` field by field with the live arguments as a template. `args` is now one pickled entry, so other Namespaces fill in place like dicts, and a None slot over a dict node stays unchanged.
- **The `metadata` check in TS7.** It tested the removed save.py:266 change.

Also not changed:

- **`package_debug_import`** fails only because of the devbox image ([CPU tests and checks](#cpu-tests-and-checks)). debug.py is unchanged.
- **`run_config.yaml`.** Stock Megatron writes it beside `train_state.pt`. Neither main's native save nor this branch writes it. The resume then uses the saved arguments, and every resume above matches stock.
- **Lint findings that f9144522 already has** (ruff, clang-tidy, the `ruff format` drift in `tests/test_dcp_load.py`) stay as they are.
- **Checkpoints written by 8440871b** store `args` field by field, so this tree cannot resume them (the same `EOFError` as va-pickle-resume30). 8440871b was only on this branch.
