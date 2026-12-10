# DTensor change rationale

This file explains every code and test hunk in `codex/dtensor`. It includes
changes inherited from `my/dtensor` and the fixes proposed on top of that branch;
the two scopes are separated so inherited implementation is not presented as
new work from this rebase. Start with [the proposed-commit section](#changes-on-top-of-mydtensor)
to review the changes relative to your branch, or [the full feature](#full-feature-against-main)
to review everything relative to main.

## Review bases and coverage

| Scope | Frozen base | Files | Hunks | Code/test diff |
| --- | --- | ---: | ---: | --- |
| Full feature (`MAIN`) | `e6fe55d1172676cf10c54f5968af61e3a3955468` (`main`) | 23 | 120 | +2163 / -466 |
| Proposed commit (`MY`) | `f9144522e2e5b0bb03d0092a4b3e999ba313d7dd` (`my/dtensor`) | 20 | 92 | +613 / -639 |

The inventory applies to the code and tests in this commit. The only addition
after runtime validation is this document. Hunk identifiers and coordinates use
Git's default three context lines. These commands reproduce the two inventories
from the final commit:

```sh
git diff --no-ext-diff --unified=3 e6fe55d1172676cf10c54f5968af61e3a3955468 HEAD -- . ':(exclude)diff.md'
git diff --no-ext-diff --unified=3 f9144522e2e5b0bb03d0092a4b3e999ba313d7dd HEAD -- . ':(exclude)diff.md'
```

Each entry states the change, its reason, the consequence of omitting it, the
mechanism that addresses that consequence, and supporting checks. “Without” is
code-level reasoning unless an observed failure is explicitly identified. Test
hunks close a coverage gap; deleting a test does not itself break production.
Formatting and cleanup entries state when there is no independent runtime
failure. Large hunks explain their constituent behavior together where that
behavior forms one reader or traversal.

`README.md` and `src/python/torch_bindings.cpp` are unchanged relative to
`my/dtensor`. The latter appears in the full-feature inventory because its
DTensor handling is already in the user's branch. No CI definitions, generated
CI, performance baselines, or Megatron source files are changed by this commit.

## Validated behavior and boundaries

The save path registers individual dictionary/sequence leaves. Native scalar
values stay in the StateTree's scalar slots until the daemon writes their
eight-byte payloads. Native strings and byte buffers remain raw blobs. The
existing `torch_dist` common-state and sharded-object archive boundary remains
explicit; native `fsdp_dtensor` leaves do not get a new object codec.

Load builds a local registry from the supplied destination, reads checkpoint
metadata and the requested data into that registry, then uses the shared
accessor traversal to restore Python values. Destination objects supply the
Python types and container structure. This is load-into: it does not construct
an arbitrary Python object graph from the checkpoint. Dictionary keys,
sequence structure, and primitive types stay fixed after registration.
Replicated entries with the same checkpoint address use the existing daemon
ownership plan; this change does not add training-rank collectives or peer
payload exchange.

Validation uses the clean pinned Megatron-LM commit
`c7601db20cc4b4721f9cac67396da4b46ebb6152`; each model rank checks its imported
source path. The tested wheel, installed package, and reviewed package sources
were compared, including all 26 wheel package members.

| Check | Result |
| --- | --- |
| Native suite | 106 passed, 2 skipped |
| Python unit suite | 340 passed, 1 skipped |
| Integration suite | 119 passed |
| Two-GPU eight-expert FSDP | Fresh steps 1–75; independent sync and async resumes from step 25 through 75 |
| FSDP resume comparisons | 1,100 training values, 768 model/optimizer tensor chunks, 2,744 semantic scalar leaves, RNG state, and all six TrainState fields match at steps 50/75 |
| Async FSDP without external NVRx | Resume 25–50 passes with imports blocked before Megatron imports on both ranks; 275 training values, 194 tensor chunks, 1,316 scalar leaves, and six TrainState fields match |
| `torch_dist` regression | Fresh 1–50 and independent resume 25–50; 275 training values, 199 tensor chunks, 53 decoded blob objects, and six TrainState fields match |

The three skips require a registry fixture (one native and one Python test) or
TCP send-buffer limits unavailable in the test namespace (one native test).
Model runs use two local GPUs and the native in-process daemon default. Remote
CI and performance baselines were not run in this validation task. The FSDP
reference fresh run predates only the native async-capability predicate change;
its package contents were checked against the final tested package, and both
final sync/async resumes use the final code. Invocation arguments are excluded
from the `torch_dist` common-state equality comparison.

The detailed local validation report is
`/home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json`.
The per-hunk evidence below names relevant checked-in tests as well as the
model comparisons where applicable. Passing this matrix does not establish
compatibility with every external checkpoint or configuration.

## Why this document is added

**Change:** Add this root-level hunk inventory and rationale, as requested.

**Why:** The review needs the reason and failure consequence for each changed
hunk, including inherited code, instead of a feature summary alone.

**Without it:** The implementation still runs, but the requested review record
is missing and there is no complete mapping from the diff to its justification.

**How it addresses that:** The next two sections enumerate all 120 full-feature
hunks and all 92 proposed-commit hunks. The document excludes itself from those
inventories to avoid recursive changes to its own line coordinates.

**Check:** Inventory identifiers, paths, and exact hunk headers were matched
against both frozen-base diffs; every identifier occurs once in its scope.

## Full feature against main

### `debug.py`

#### MAIN-001 — `@@ -7,9 +7,11 @@ import hashlib`

**Change:** Import math for sequence-size products and struct for native scalar payload decoding. These imports are already present in my/dtensor and appear here because this inventory uses main as its baseline.

**Why:** The native format adds fixed-width primitive byte leaves to diagnostic inspection, and its tensor-size calculation uses a plain sequence product.

**Without it:** Omitting struct or math while retaining their new call sites raises NameError when inspecting a scalar or tensor respectively. The switch to math.prod itself is equivalent for current torch.Size inputs; it has no separately demonstrated runtime failure.

**How it addresses that:** The standard-library imports supply the two operations used below without adding a new scalar module or dependency.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_none_scalar_requires_zero_payload verifies the valid None encoding and rejects a nonzero payload. Native scalar round trips and both FSDP resume modes pass in the final validation. tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque writes valid torch archive bytes into a native byte leaf, makes torch.load fail if called, and checks both common-state reading and tracing succeed without deserialization.

#### MAIN-002 — `@@ -32,6 +34,36 @@ from torch.distributed.checkpoint.metadata import MetadataIndex`

**Change:** Add the primitive scalar metadata validator and eight-byte little-endian decoder, including distinct bool and None handling.

**Why:** Independent Python leaves are persisted as native scalar payloads, not torch.save archives. Diagnostics need the same datatype contract as the native writer to compare their actual values.

**Without it:** The old diagnostic reader treats byte metadata as archived Python objects or ignores it; an eight-byte integer, bool, or None cannot be torch.load-ed. Unchecked datatype, length, bool, or None bits could also produce misleading inspection results.

**How it addresses that:** Recognize only the supported metadata tags, require exactly eight bytes, unpack the appropriate signed/unsigned/float representation, and reject invalid bool/None payloads before exposing a value.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_none_scalar_requires_zero_payload verifies the valid None encoding and rejects a nonzero payload. Native scalar round trips and both FSDP resume modes pass in the final validation. The final FSDP comparison additionally inspected 2,744 semantic scalar leaves. The validated ef50652f package passed 340 Python tests and 119 integration tests; see validation-final.txt and validation-final.json in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210.

#### MAIN-003 — `@@ -231,29 +263,47 @@ _DCP_READ_BUFFER_BYTES = 16 * 1024 * 1024`

**Change:** Read byte-entry extents directly from DCP metadata; decode marked scalars, decode only explicitly named common-state bundles, and return plain native byte leaves unchanged. Retain common.pt support.

**Why:** Native FSDP saves have individual scalar/blob FQNs and no common_state/shard_0_1 bundle. The diagnostic common-state reader must understand that representation while preserving the existing TorchDist archive representation.

**Without it:** Always requesting common_state/shard_0_1 fails for a native FSDP checkpoint that has no such key. Passing raw native payloads to DCP object loading either fails deserialization or changes an intentionally opaque byte value. A short extent read must not be accepted as complete data.

**How it addresses that:** Use actual metadata entries to choose the scalar, known archive, or raw-byte path, check read lengths and duplicate bundle keys, and avoid asking a planner to reconstruct unsupported native objects.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque writes valid torch archive bytes into a native byte leaf, makes torch.load fail if called, and checks both common-state reading and tracing succeed without deserialization. Legacy bundle semantics remain covered by tests/test_debug_semantic_objects.py::test_semantic_object_compare_ignores_archive_encoding and tests/test_dcp_load.py::test_common_state_is_embedded_and_fresh_for_each_checkpoint installs this load wrapper and reads two real metadata.json-marked legacy bundles with planner=None. The native torch_dist fresh/resume control matched 275 training values, 199 tensor chunks, 53 decoded blob objects, and all six TrainState fields (model/torchdist-control-results.json).

#### MAIN-004 — `@@ -394,16 +444,18 @@ def distcp_trace(  # noqa: C901, PLR0912, PLR0915`

**Change:** Classify diagnostic reads as scalar, raw native bytes, known archive bytes, or tensors; skip bundled common-state archives in the semantic pass. Replace torch.Size.numel with math.prod for tensor byte counts. The math.prod substitution is inherited from my/dtensor.

**Why:** The read worker must receive the byte representation explicitly so that individual native blobs are hashed as bytes while existing TorchDist objects retain decoded comparisons. A shape product works for generic dimension sequences and preserves the empty product of one for a 0D tensor.

**Without it:** Routing all byte entries as archives attempts to deserialize raw scalar/blob storage. Omitting the read for plain native leaves leaves their bytes out of server checks. The shape-product substitution has no known behavioral failure for the current torch.Size-emitting writer and is a small representation-independent cleanup.

**How it addresses that:** Derive the read kind from scalar metadata and the explicit common-state format markers; include native raw leaves in the read schedule and carry their kind into the worker.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque writes valid torch archive bytes into a native byte leaf, makes torch.load fail if called, and checks both common-state reading and tracing succeed without deserialization. tests/test_debug_semantic_objects.py::test_semantic_object_compare_detects_dynamic_state_changes preserves archive-object comparison. The math substitution is justified statically as equivalent for current tensor metadata, not as an independently reproduced fix.

#### MAIN-005 — `@@ -435,11 +487,14 @@ def distcp_trace(  # noqa: C901, PLR0912, PLR0915`

**Change:** Hash scalar and raw-byte payloads without archive decoding; validate scalar encodings and retain semantic flattening for known archived objects.

**Why:** A native raw blob is opaque even when its bytes happen to form a valid torch archive. The diagnostic report must compare the stored bytes without inventing a Python object interpretation.

**Without it:** The old unconditional _load_bytes_storage_value call tries to unpickle native raw leaves, changing their identity or raising on ordinary strings and binary payloads. It cannot decode the new fixed-width primitive payloads either.

**How it addresses that:** All byte kinds contribute exact byte hashes. Only the archive kind is deserialized, while the scalar kind is validated against its declared primitive encoding.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque writes valid torch archive bytes into a native byte leaf, makes torch.load fail if called, and checks both common-state reading and tracing succeed without deserialization. tests/test_debug_semantic_objects.py::test_native_none_scalar_requires_zero_payload verifies the valid None encoding and rejects a nonzero payload. Native scalar round trips and both FSDP resume modes pass in the final validation.

#### MAIN-006 — `@@ -499,6 +554,18 @@ def distcp_trace(  # noqa: C901, PLR0912, PLR0915`

**Change:** Read and hash embedded common-state archive bytes when the native server manifest explicitly claims their checksum, while leaving the persisted semantic report unchanged.

**Why:** Semantic cross-checkpoint comparison and server byte-integrity validation have different inputs: the former compares decoded common state, and the latter must check the exact blob bytes the server claims it wrote.

**Without it:** The earlier common-state skip omits its checksum from reconstructed server expectations. When the server publishes that blob claim, comparison reports a missing checksum even if the checkpoint is correct. This causal branch is established by code inspection; there is no isolated regression test asserting the common-bundle claim branch.

**How it addresses that:** Inspect claimed keys, re-read just the claimed common bundles, enforce full read length, and add their exact hashes only to the server-comparison map.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_server_blob_claim_uses_exact_archive_bytes covers the surrounding exact-byte-versus-semantic distinction for non-common archive blobs; it does not individually cover the added common-bundle branch. The complete TorchDist control passes in model/torchdist-control-results.json.

### `megatron/integration.py`

#### MAIN-007 — `@@ -54,12 +54,18 @@ def _install_load_wrapper() -> None:`

**Change:** Install the native dictionary load hook in Megatron's filesystem checkpoint module, and import training.utils for the async capability adapter below.

**Why:** Megatron fsdp_dtensor loads through torch.distributed.checkpoint, bypassing the existing torch_dist dist_checkpointing.load hook. The new pin also checks async capability through training.utils.

**Without it:** Without installing the dictionary hook, the stock DCP object loader sees raw native scalar/blob storage and tries its archive representation. Without the training.utils import, the added capability assignment cannot resolve its target.

**How it addresses that:** Wire the load adapter at the existing native installation point when Megatron exposes the filesystem reader; import the exact module consulted by the new configuration validation.

**Evidence:** tests/test_megatron_integration.py::test_install_patches_only_native_call_sites verifies native installation. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json). The import is also exercised by the external-NVRx-blocked async resume.

#### MAIN-008 — `@@ -68,6 +74,7 @@ def _install_async_queue_bindings() -> None:`

**Change:** Report async checkpoint capability from Megatron training.utils after the native worker initializer and finalization callbacks have been installed.

**Why:** Pinned Megatron c7601db CheckpointConfig.validate dynamically imports this predicate and rejects async fsdp_dtensor when the external NVRx implementation is absent. Native already provides its own working queue, persistent-worker initializer, and finalization path.

**Without it:** A native async run in an environment without the optional external package fails the configuration assertion before it reaches the installed native implementation. This predicate is the actual product guard; the change does not relax an unrelated feature check.

**How it addresses that:** Register the capability in the same native-only installation function that replaces the async implementation. Reference-provider processes do not install this adapter and retain their normal dependency checks.

**Evidence:** tests/test_megatron_integration.py::test_install_patches_only_native_call_sites checks the capability changes from false to true with native installation. The real async FSDP resume from step 25 to 50 also passed with external NVRx imports blocked before Megatron import on both ranks (model/fsdp-comparison/noexternal.json). Upstream evidence: megatron/training/config/training_config.py:858 and :872-880 at c7601db.

### `megatron/load.py`

#### MAIN-009 — `@@ -0,0 +1,89 @@`

**Change:** Add the 89-line Megatron filesystem-load adapter: bind existing DCP calls, preserve legacy archive routing, supply typed bootstrap args, describe a local StateTree, and invoke its native load-into method. Install a scoped bootstrap-template wrapper around _load_base_checkpoint.

**Why:** The user's load-into design requires Python to supply the destination dictionary and C++ to read metadata/data into its local registry. Megatron's rank-zero bootstrap instead requests args=None before model construction, so it needs a copy of the caller's Namespace as the type/structure template.

**Without it:** Stock DCP cannot interpret native raw scalar/blob payloads. Without a typed bootstrap destination, None cannot reveal the saved Namespace structure or dtype identity; raw CLI fields may also lack validation-derived types and normalized sequence shapes. Filling the live runtime Namespace in place can overwrite the active load path with the saved args.load value. Sending metadata.json-marked TorchDist bundles to the raw loader fails on their BytesIO archive destination.

**How it addresses that:** Route only filesystem .metadata checkpoints without the legacy metadata.json marker to the native reader. Deep-copy existing Namespace destinations and bootstrap templates; validate an unvalidated FSDP copy when it lacks params_dtype. Use local rank/world information to create the StateTree, pass the planner's missing-key policy, and restore directly into the requested dictionary. ContextVar reset in finally bounds the bootstrap template lifetime; no saved schema or new training collective is introduced.

**Evidence:** tests/test_dcp_load.py::test_common_state_is_embedded_and_fresh_for_each_checkpoint installs this load wrapper and reads two real metadata.json-marked legacy bundles with planner=None. The native torch_dist fresh/resume control matched 275 training values, 199 tensor chunks, 53 decoded blob objects, and all six TrainState fields (model/torchdist-control-results.json). The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json). Template normalization and live-args mutation consequences are static analysis of the load-into contract and Megatron's rank-zero args=None bootstrap, not separate isolated unit-test assertions. Sparse architecture templates are not claimed to reconstruct omitted fields.

### `megatron/save.py`

#### MAIN-010 — `@@ -29,6 +29,7 @@ from megatron.training.checkpointing import (`

**Change:** Import Megatron's existing fsdp_dtensor state-dict preprocessor.

**Why:** The native writer must receive the same logical model/optimizer key and tensor layout transformations that stock fsdp_dtensor save/load uses.

**Without it:** Calling the added preprocessing branch without its import raises NameError; omitting preprocessing entirely leaves layouts such as fused SwiGLU and expert-key mappings inconsistent with Megatron's FSDP load targets.

**How it addresses that:** Reuse the pinned Megatron helper instead of duplicating those layout rules in the native writer.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json).

#### MAIN-011 — `@@ -134,6 +135,7 @@ def save_state_dict_checkpoint(  # noqa: PLR0913, PLR0917`

**Change:** Add a ckpt_format selector, defaulting to the existing torch_dist behavior, to the shared state-dictionary save entry point.

**Why:** The shared writer needs the caller's actual format to choose between the existing common-state bundle preparation and direct native FSDP leaves.

**Without it:** With no format information the shared API always runs TorchDist save_preprocess, so a correctly built FSDP dictionary is repackaged into the wrong representation before registration.

**How it addresses that:** Pass the existing selected format into the shared API and preserve the default behavior for callers that still use TorchDist.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. tests/test_megatron_save.py::test_common_state_serialization_uses_each_save_values checks existing bundle freshness. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json).

#### MAIN-012 — `@@ -144,14 +146,17 @@ def save_state_dict_checkpoint(  # noqa: PLR0913, PLR0917`

**Change:** Register the supplied state dictionary directly for fsdp_dtensor; retain TorchDist save_preprocess and its rank-zero torch.save common bundle. Place the single registration call inside the existing preservation scope. The preservation-scope placement is inherited from my/dtensor, not a new adjustment on top of that branch.

**Why:** FSDP model/optimizer tensors and Python values already have their load-target addresses. They must enter the unified scanner as independent leaves rather than being extracted into the legacy common-state bundle. TorchDist still depends on its existing bundle for compatibility.

**Without it:** Unconditionally running save_preprocess reintroduces a bundled object format for FSDP and hides independently addressed scalar/blob leaves from the native registry. Removing the archive path for TorchDist instead would break its established reader contract. No separate failure is attributed to the registration-call indentation.

**How it addresses that:** Choose only the format-specific preparation, then make one shared registration call. The existing quantized-preservation scope contains preparation and registration submission; registration itself queues an asynchronous native scan, so this indentation alone is not claimed to guarantee patch lifetime across that scan.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. tests/test_megatron_save.py::test_common_state_serialization_uses_each_save_values and test_state_dict_api_roundtrips_complete_async_snapshots validate retained TorchDist behavior. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json).

#### MAIN-013 — `@@ -225,18 +230,20 @@ def _timestamp() -> str:`

**Change:** Resolve the run config once, retain its checkpoint policy projection, derive the selected format, and extend the Ruff branch-count suppression for the new format branch.

**Why:** The new Megatron pin supplies the transformer configuration through config.model.transformer, and every following state-generation step must agree whether the save is fsdp_dtensor or torch_dist.

**Without it:** Without a selected format the following calls remain hardcoded to TorchDist. Without retaining the run config the preprocessing adapter cannot pass the new typed transformer-config argument. The suppression change affects lint only, not runtime.

**How it addresses that:** Use the same run config for checkpoint policy and FSDP preprocessing, compute one format value for the entire save, and acknowledge the added branch in the existing function-level Ruff suppression.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. Upstream preprocess_fsdp_dtensor_state_dict reads transformer-config fields at c7601db megatron/training/checkpointing.py:2044. The validated ef50652f package passed 340 Python tests and 119 integration tests; see validation-final.txt and validation-final.json in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210.

#### MAIN-014 — `@@ -254,13 +261,13 @@ def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR09`

**Change:** Pass the selected format to sharded-state metadata generation and RNG-state generation.

**Why:** These helpers already have format-dependent contracts. In the new pin distributed-optimizer metadata must identify fsdp_dtensor, and FSDP RNG state is a coordinate-keyed dictionary rather than the TorchDist ShardedObject.

**Without it:** Hardcoded torch_dist metadata chooses a non-FSDP optimizer sharding type. Hardcoded RNG generation produces a TorchDist wrapper/key layout that does not match Megatron's FSDP load target. This follows directly from the pinned helper branches.

**How it addresses that:** Use the same format value that governs preprocessing and native submission, allowing Megatron's helpers to build their existing FSDP representations.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. Upstream branches are at c7601db megatron/training/checkpointing.py:673-691 and :738-751. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json).

#### MAIN-015 — `@@ -269,12 +276,13 @@ def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR09`

**Change:** Select the rerun-state representation with the actual format and reuse the unwrapped model in state generation and later FSDP preprocessing.

**Why:** Runtime rerun state must follow the same representation as the remaining checkpoint. The FSDP layout preprocessor also needs the real model to resolve fused layer/expert transformations.

**Without it:** Hardcoded TorchDist rerun state can introduce the wrong wrapper/key representation into the FSDP dictionary. Without storing the unwrapped model, the later preprocessor has no local model value; it would require a duplicate unwrap call. The unwrap refactor itself is code reuse, not a distinct runtime fix.

**How it addresses that:** Forward the selected format and compute the unwrapped model once at the state-building boundary for both downstream consumers.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. tests/test_megatron_save.py::test_legacy_save_completes_omitted_runtime_state_after_loader_sidecar protects the separate TorchDist runtime-state behavior. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json).

#### MAIN-016 — `@@ -282,14 +290,17 @@ def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR09`

**Change:** Generate state with the selected format; preprocess FSDP with the new typed transformer config; keep content_metadata specific to TorchDist while capturing rank-zero TrainState for both formats.

**Why:** The c7601db APIs choose model/optimizer representations from ckpt_format and read activation/MoE fields from config.model.transformer. Its loader also prefers TrainState sidecars for iteration and consumed-sample progress, independent of tensor format.

**Without it:** Generating a TorchDist dictionary then applying FSDP preprocessing uses incompatible state-generation rules. Passing argparse args instead of TransformerConfig lacks the helper's activation_func contract. Gating TrainState capture behind the TorchDist branch leaves FSDP sidecars unwritten and makes resume fall back to saved args counters, which can be stale.

**How it addresses that:** Provide the actual format to generation and the actual transformer config to preprocessing. Keep the existing content metadata only on its TorchDist path, then reuse the established durable TrainState finalizer for either format.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. tests/test_megatron_save.py::test_save_publishes_training_state_after_durability covers both formats and async modes, immutable captured state, and both sidecar files. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json).

#### MAIN-017 — `@@ -298,9 +309,8 @@ def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR09`

**Change:** Log the selected checkpoint format and remove the obsolete TorchDist-only comment.

**Why:** The same native entry point now actually emits either format, so diagnostics must identify the representation being written.

**Without it:** The save still functions, but its message incorrectly reports torch_dist for every fsdp_dtensor save and the comment contradicts the branch behavior. This is an observability/documentation correction, not a separate checkpoint-corruption fix.

**How it addresses that:** Interpolate the already-selected format in the existing message and delete the outdated assertion.

**Evidence:** The synchronous and asynchronous FSDP model runs in validation-final.json exercise this save path; no dedicated assertion of the log string is claimed.

#### MAIN-018 — `@@ -362,10 +372,12 @@ def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR09`

**Change:** Limit legacy missing-RNG/rerun completion to TorchDist saves.

**Why:** That completion code intentionally constructs TorchDist runtime-state wrappers after dataloader-sidecar work. FSDP runtime state is already built with FSDP-specific dictionary addresses before preprocessing.

**Without it:** If an FSDP dictionary legitimately omits RNG or rerun state, the unconditional fallback inserts a TorchDist representation into it, mixing formats and changing what the native scanner registers.

**How it addresses that:** Gate the fallback and its copy-on-insertion with the selected TorchDist format, preserving its existing behavior while leaving FSDP state to the FSDP producer.

**Evidence:** tests/test_megatron_save.py::test_legacy_save_completes_omitted_runtime_state_after_loader_sidecar directly checks the retained fallback and ordering. tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json).

#### MAIN-019 — `@@ -382,6 +394,7 @@ def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR09`

**Change:** Pass the selected checkpoint format into the shared state-dictionary save API.

**Why:** The shared API's format branch can only select direct FSDP registration when its caller supplies the format it used to build the state.

**Without it:** The default torch_dist parameter silently sends an FSDP dictionary through save_preprocess/common-state bundling even though earlier generation and preprocessing used FSDP.

**How it addresses that:** Carry the one selected format through the final native submission, keeping generation, layout preprocessing, and registration consistent.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json).

### `scripts/registry_tree.py`

#### MAIN-020 — `@@ -37,7 +37,9 @@ page = _page_module()`

**Change:** The registry inspector accepts wire version 9 and names version 8 as both the first Boolean-category format and the intermediate unstrided native-shard format.

**Why:** Current StateSerDes emits version 9. The inspector also reads historical registry dumps, whose scalar bitfields and shard records differ at version 8.

**Without it:** The existing version-7 maximum rejects a current daemon registry before rendering it. Using one layout cutoff for every newer record would misparse the intermediate version-8 dumps.

**How it addresses that:** The maximum follows the actual writer version; explicit cutoffs let scalar decoding and shard decoding choose their respective wire layouts.

**Evidence:** Passing Python cases “test_metadata_registries_retain_blob_sizes_and_replica_ranks”; “test_strided_shards_preserve_following_registry_entries”; “test_registry_reader_rejects_unknown_metadata_version”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json.

#### MAIN-021 — `@@ -61,7 +63,7 @@ _DTYPES = {`

**Change:** The inspector declares category value 4 as Boolean alongside unsigned, signed and floating-point categories.

**Why:** A registered True and an integer 1 have identical numeric payloads but different Python restoration and display semantics.

**Without it:** No saving or loading behavior changes if this display constant is omitted, but the new Boolean decoding branch cannot identify the wire category and would have an undefined name.

**How it addresses that:** The constant uses the same category number as Primitives64Bit and is consumed by the Boolean display branch.

**Evidence:** Passing Python cases “test_metadata_registries_retain_blob_sizes_and_replica_ranks”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json. Boolean preservation itself is checked by the native case “registry serialization retains scalar values types and replicas”.

#### MAIN-022 — `@@ -167,6 +169,8 @@ def _replicas(reader: _Reader) -> tuple[int, ...]:`

**Change:** Before interpreting a pre-version-8 scalar type byte, the inspector masks it to the five bits used by that older width/category layout.

**Why:** The new category occupies three bits; the older category occupied two. The newly interpreted sixth bit was outside the old type representation.

**Without it:** With the expanded decoder but no mask, an old type byte with that extra bit set can be displayed as another category instead of its original signed, unsigned or float category. This is a format-layout consequence, not a separately reproduced training failure.

**How it addresses that:** Masking only old records preserves their three width bits and two category bits while leaving the real Boolean category intact in new records.

**Evidence:** Passing Python cases “test_metadata_registries_retain_blob_sizes_and_replica_ranks”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json. That parameterized case covers versions 2 through 9; it is not an exhaustive padding-bit mutation test.

#### MAIN-023 — `@@ -198,6 +202,8 @@ def _tensor_value(reader: _Reader) -> _TensorValue:`

**Change:** The inspector decodes version-8 tensor-shard payloads with the unstrided layout used before version 4.

**Why:** Version 8 is the native-state branch format with an unstrided shard record; version 9 combines the native scalar format with main’s compact stride records.

**Without it:** Treating version 8 as version 7 or 9 consumes nonexistent stride-state bytes and shifts the cursor into later registry fields.

**How it addresses that:** The special case affects only local shard layout selection, so the registry still uses its actual version for scalar and other record decoding.

**Evidence:** Passing Python cases “test_metadata_registries_retain_blob_sizes_and_replica_ranks”; “test_strided_shards_preserve_following_registry_entries”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json.

#### MAIN-024 — `@@ -296,8 +302,12 @@ def _ndim(ndim: int) -> int:`

**Change:** The inspector recognizes an Unknown/zero primitive as None, reads three category bits, and renders Boolean leaves as True or False.

**Why:** Native leaves preserve None and Boolean values independently. A Boolean category of 4 needs three category bits and must not be displayed as integer or unknown data.

**Without it:** The two-bit mask drops Boolean’s high category bit; None otherwise appears as unknown hexadecimal data. Checkpoint I/O is unaffected because this is the inspection script.

**How it addresses that:** The zero-type/zero-value guard identifies the defined None representation, and the wider category mask routes bool payloads to a Boolean display without changing integer or floating-point decoding.

**Evidence:** Passing Python cases “test_metadata_registries_retain_blob_sizes_and_replica_ranks”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json. The primitive representation is checked by native cases “registry serialization retains scalar values types and replicas” and “checkpoint scalars occupy eight typed bytes beside opaque blobs”; no dedicated inspector-None assertion is claimed.

### `src/benchmark/ckpttest.cpp`

#### MAIN-025 — `@@ -617,9 +617,9 @@ TEST_CASE("FP8 E4M3 snapshots retain packed storage and write identical BF16 DCP`

**Change:** Both metadata writes in the FP8 E4M3 packed-versus-BF16 parity test now pass an explicit empty dynamic-blob-size map.

**Why:** The implementation exposes one WriteMetadata signature. These synthetic trees contain tensor data and have no dynamic blob size overrides.

**Without it:** The test translation unit cannot compile its two-argument calls after the redundant overload is removed; this is an API call-site update, not a changed numerical expectation.

**How it addresses that:** Passing {} expresses the existing empty map directly and leaves both shard-byte and metadata-byte equality assertions intact.

**Evidence:** Passing native cases “FP8 E4M3 snapshots retain packed storage and write identical BF16 DCP”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-026 — `@@ -708,9 +708,9 @@ TEST_CASE("MXFP8 snapshots retain packed storage and write identical BF16 DCP",`

**Change:** Both metadata writes in the MXFP8 packed-versus-BF16 parity test now pass an explicit empty dynamic-blob-size map.

**Why:** The implementation exposes one WriteMetadata signature. These synthetic trees contain tensor data and have no dynamic blob size overrides.

**Without it:** The test translation unit cannot compile its two-argument calls after the redundant overload is removed; this is an API call-site update, not a changed numerical expectation.

**How it addresses that:** Passing {} expresses the existing empty map directly and leaves both shard-byte and metadata-byte equality assertions intact.

**Evidence:** Passing native cases “MXFP8 snapshots retain packed storage and write identical BF16 DCP”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-027 — `@@ -821,9 +821,9 @@ TEST_CASE("NVFP4 snapshots retain packed storage and write identical BF16 DCP",`

**Change:** Both metadata writes in the NVFP4 packed-versus-BF16 parity test now pass an explicit empty dynamic-blob-size map.

**Why:** The implementation exposes one WriteMetadata signature. These synthetic trees contain tensor data and have no dynamic blob size overrides.

**Without it:** The test translation unit cannot compile its two-argument calls after the redundant overload is removed; this is an API call-site update, not a changed numerical expectation.

**How it addresses that:** Passing {} expresses the existing empty map directly and leaves both shard-byte and metadata-byte equality assertions intact.

**Evidence:** Passing native cases “NVFP4 snapshots retain packed storage and write identical BF16 DCP”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-028 — `@@ -879,12 +879,14 @@ TEST_CASE("state serialization preserves opaque tensor storage sizes", "[state][`

**Change:** The opaque-storage serialization test mutates the current registry version to each of 2, 7 and 8, requiring all three to be rejected by the runtime reader.

**Why:** The runtime StateSerDes reader accepts its exact current format; old registry records are not interchangeable just because some fields share an offset. Version 8 especially differs from the merged version-9 stride layout.

**Without it:** Removing this hunk does not itself break production. It drops explicit regression checks against accidentally accepting the two recent incompatible internal registry layouts.

**How it addresses that:** Each iteration starts from the same valid version-9 bytes and changes only the header version, so the check proves rejection rather than depending on unrelated corruption.

**Evidence:** Passing native cases “state serialization preserves opaque tensor storage sizes”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-029 — `@@ -1139,6 +1141,254 @@ static std::string SerializedStateRegistry(StateTree const& tree)`

**Change:** Six focused native tests cover scalar registry serialization/cloning, exact typed scalar bytes and format-marker transitions, independent scalar/tensor producer selection, scalar replica merging, distinct uneven shard ownership, and repeated daemon saves with independently growing rank-local blobs.

**Why:** Individual scalar leaves must survive the complete path already used by tensors: registry exchange, cloning, producer planning, capture and durable writing. The two-rank case also covers metadata-only coordination when rank 0 owns the scalar but rank 1 owns the tensor and a peer-only blob.

**Without it:** Deleting tests has no direct runtime effect. It would leave failures such as bool becoming uint8, None being rejected, scalar values being erased in exchanged registries, duplicate scalar owners, dropping a 7..11 uneven shard, stale blob lengths, or incorrect writer-file offsets without these regression checks.

**How it addresses that:** Boundary values INT64_MIN, UINT64_MAX, signed zero, bool, byte and None are compared with their types and replica sets; the 56-byte file is checked byte-for-byte. The marker toggles only for common_state/shard_0_1. Planning selects scalar rank 0/tensor rank 1 while retaining both uneven ranges. Real two-daemon saves then change scalars to 101/102 and blobs to 7/193 and 13/257 bytes and verify those payloads through .metadata, including torch.load of the tensor archive.

**Evidence:** Passing native cases “registry serialization retains scalar values types and replicas”; “checkpoint scalars occupy eight typed bytes beside opaque blobs”; “capture planning balances scalar and replicated tensor owners”; “registry merging preserves replicated scalar values”; “owner selection retains distinct uneven tensor shards”; “shared scalar values and growing local blobs survive saves”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-030 — `@@ -1204,15 +1454,18 @@ TEST_CASE("payload traversal groups blobs and tensors independently of node orde`

**Change:** The mixed payload traversal test calls the single metadata API and increases the exact expected byte count by eight, checking scalar 71 between the fixed blobs AB and CD.

**Why:** Scalar leaves now occupy the same FQN-sorted non-tensor region as raw blobs, after the tensor archives. The scalar must advance every later blob’s offset even though it is carried in registry metadata rather than staged tensor storage.

**Without it:** The old tensorBytes+8 expectation fails on the intended tensorBytes+16 file and looks for CD eight bytes early. Omitting the new scalar-byte check would also hide scalar omission or ordering corruption.

**How it addresses that:** The test requires one little-endian eight-byte scalar encoding at tensorBytes+6 and moves the CD assertion to tensorBytes+14, retaining exact size validation.

**Evidence:** Passing native cases “payload traversal groups blobs and tensors independently of node order”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-031 — `@@ -1222,15 +1475,17 @@ TEST_CASE("payload traversal groups blobs and tensors independently of node orde`

**Change:** The same traversal test expects seven storage entries, an eight-byte step entry with nvrx_scalar_type=int64, and corrected subsequent empty/fixed blob offsets.

**Why:** Correct file bytes are insufficient if .metadata omits the scalar or points later values at the wrong location. The native reader follows metadata locations rather than a guessed record order.

**Without it:** The previous six-entry and pre-scalar offsets are wrong for the new file; a mismatch could otherwise make step unreadable or return scalar bytes for z_fixed.

**How it addresses that:** An independent Python pickle reader verifies the actual PyTorch metadata objects, including the scalar’s primitive tag and exact offsets for zero-length and nonzero-length blobs.

**Evidence:** Passing native cases “payload traversal groups blobs and tensors independently of node order”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-032 — `@@ -1620,15 +1875,9 @@ TEST_CASE("snapshot descriptors larger than a shared-memory slot save successful`

**Change:** The oversized snapshot-descriptor test verifies the 512 selected scalar values immediately instead of restoring them by hand after planning; the extra loop restoring typed scalar values is removed.

**Why:** Scalar values are now preserved by StateSerDes and planning. Reinjecting the expected values would hide a regression in that path and would not represent how the selected capture registry is used.

**Without it:** Production is unaffected by deleting a test change, but the old repair loops can make an erased-scalar planning path appear correct. They also duplicate work the implementation must perform itself.

**How it addresses that:** The selected registry is checked against each original index before saving, and the later metadata/raw-payload assertions verify the typed values without the manual repair.

**Evidence:** Passing native cases “snapshot descriptors larger than a shared-memory slot save successfully”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-033 — `@@ -1655,9 +1904,28 @@ TEST_CASE("snapshot descriptors larger than a shared-memory slot save successful`

**Change:** The oversized descriptor test keeps its exact fixed/dynamic blob prefix check, adds exactly eight bytes for every scalar, and decodes all 512 long-FQN uint64 scalars plus int64, uint64, float64 and bool examples using the emitted metadata.

**Why:** The descriptor-size test must account for scalar payloads becoming durable file records; simply relaxing the old file-size assertion would miss missing or extra data and metadata offset errors.

**Without it:** The old equality with fixedBytes+bytes necessarily fails when 516 scalar entries are appended. Without the replacement checks a large registry could transfer successfully while losing typed scalar contents.

**How it addresses that:** The assertion fixes the expected size at prefix+(512+4)*8, requires 518 total storage entries, checks every scalar length and tag, and independently unpacks its saved bits.

**Evidence:** Passing native cases “snapshot descriptors larger than a shared-memory slot save successfully”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-034 — `@@ -4432,7 +4700,7 @@ TEST_CASE("distcp::WriteMetadata emits .metadata for shards rank 0 never wrote",`

**Change:** The metadata invocation supplies {} for dynamic-blob size overrides in a synthetic global registry whose tensor shards are owned by other ranks.

**Why:** One explicit WriteMetadata API replaces the empty-map forwarding overload. The fixture derives its existing sizes directly from its registry.

**Without it:** Leaving the two-argument call prevents this native test from compiling; no new checkpoint semantics are introduced by the call-site edit.

**How it addresses that:** The explicit empty map preserves the existing behavior and all existing placement or metadata assertions.

**Evidence:** Passing native cases “distcp::WriteMetadata emits .metadata for shards rank 0 never wrote”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-035 — `@@ -4470,7 +4738,7 @@ TEST_CASE("distcp Blobs live in their rank's shard file", "[distcp][tier1][metad`

**Change:** The metadata invocation supplies {} for dynamic-blob size overrides in the two-rank fixed/dynamic blob placement fixture.

**Why:** One explicit WriteMetadata API replaces the empty-map forwarding overload. The fixture derives its existing sizes directly from its registry.

**Without it:** Leaving the two-argument call prevents this native test from compiling; no new checkpoint semantics are introduced by the call-site edit.

**How it addresses that:** The explicit empty map preserves the existing behavior and all existing placement or metadata assertions.

**Evidence:** Passing native cases “distcp Blobs live in their rank's shard file”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-036 — `@@ -4510,7 +4778,7 @@ TEST_CASE("distcp Blobs live in their rank's shard file", "[distcp][tier1][metad`

**Change:** The metadata invocation supplies {} for dynamic-blob size overrides in the deliberately inconsistent replicated-blob length fixture.

**Why:** One explicit WriteMetadata API replaces the empty-map forwarding overload. The fixture derives its existing sizes directly from its registry.

**Without it:** Leaving the two-argument call prevents this native test from compiling; no new checkpoint semantics are introduced by the call-site edit.

**How it addresses that:** The explicit empty map preserves the existing behavior and the inconsistent-size exception assertion.

**Evidence:** Passing native cases “distcp Blobs live in their rank's shard file”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-037 — `@@ -4531,7 +4799,7 @@ TEST_CASE("distcp::WriteMetadata emits an unpickle-able .metadata", "[distcp][ti`

**Change:** The metadata invocation supplies {} for dynamic-blob size overrides in the independently unpickled .metadata fixture.

**Why:** One explicit WriteMetadata API replaces the empty-map forwarding overload. The fixture derives its existing sizes directly from its registry.

**Without it:** Leaving the two-argument call prevents this native test from compiling; no new checkpoint semantics are introduced by the call-site edit.

**How it addresses that:** The explicit empty map preserves the existing behavior and all existing placement or metadata assertions.

**Evidence:** Passing native cases “distcp::WriteMetadata emits an unpickle-able .metadata”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-038 — `@@ -4684,3 +4952,137 @@ int main(int argc, char* argv[])`

**Change:** Three reader regression cases are appended: cross-writer tensor-range assembly plus primitive/blob loading, strict/partial missing-key and truncated-file errors, and inert handling of a pickle containing os.system.

**Why:** A load rank may differ from every save writer. The C++ reader must honor saved storage locations, fill only a prebuilt request tree, reconstruct exact primitive categories and refuse malformed input without executing pickle globals.

**Without it:** These are test additions, so removing them does not directly alter runtime. It removes checks for assuming a local-rank file, omitting scalar/blob destinations, reading truncated archives, silently accepting missing strict keys, or invoking checkpoint-supplied code.

**How it addresses that:** A rank-3 destination requests rows1..3/columns1..3 of a 4x3 tensor split across rank0/rank1 files and must receive [4,5,7,8] as saved float32 while retaining rank3 and requested ranges; no __3_0.distcp exists. Existing slots request 17, UINT64_MAX, True, None and a rank1 blob. Separate tests require strict missing-tensor errors, mark partial omissions Invalid, reject a one-byte truncation and confirm that an os.system reduction cannot create its sentinel file.

**Evidence:** Passing native cases “distcp reader assembles local ranges across writer files”; “distcp reader rejects missing tensors and truncated payloads”; “distcp metadata reader treats pickle globals as inert data”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

### `src/checkpoint/distcp.cpp`

#### MAIN-039 — `@@ -21,6 +21,8 @@`

**Change:** The implementation includes <memory> for the reader’s shared metadata-node references and <optional> for an absent previous tensor-shard range.

**Why:** The inert pickle representation uses shared ownership because pickle memo references can alias metadata nodes; deduplication also needs to distinguish no previous range from a valid zero-dimensional empty range.

**Without it:** The new standard-library types would rely on transitive includes or fail to compile. Reusing an empty range as the deduplication sentinel skips the first zero-dimensional tensor chunk.

**How it addresses that:** Direct includes declare the dependencies used in this translation unit. The optional is internal prior-range state, not an optional WriteMetadata argument or another registration mode.

**Evidence:** Passing native cases “distcp reader assembles local ranges across writer files”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json. Zero-dimensional archive support is additionally exercised by the registered scalar tensor in tests/test_dcp_load.py.

#### MAIN-040 — `@@ -34,7 +36,7 @@ static_assert(std::endian::native == std::endian::little,`

**Change:** The shard-file comment now states that files contain tensor archives plus raw scalar and blob payloads.

**Why:** The existing comment described only concatenated torch.save-compatible tensor ZIPs, which no longer describes the complete file layout and already omitted raw blobs.

**Without it:** There is no runtime failure without this comment correction. It would mislead a reviewer into attempting to torch.load every metadata range, including an eight-byte scalar.

**How it addresses that:** The comment names the actual three payload categories without claiming that raw primitive or blob ranges are Python pickle streams.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; “payload traversal groups blobs and tensors independently of node order”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-041 — `@@ -225,8 +227,11 @@ static ByteBuffer BuildDataPkl(Tensor::DType dtype, Tensor::Dim const& shape)`

**Change:** Tensor-archive pickle construction computes contiguous strides only when the shape has at least one dimension.

**Why:** A zero-dimensional torch.Tensor has an empty shape and stride tuple but contains one element; it is distinct from a tensor with zero elements.

**Without it:** Indexing stride[shape.size()-1] with an empty shape underflows the index and accesses invalid memory while writing an ordinary scalar tensor archive.

**How it addresses that:** The guard emits the correct empty stride tuple for a zero-dimensional tensor while retaining the existing reverse stride calculation for dimensional tensors.

**Evidence:** Passing Python cases “test_registered_tensor_properties_match_dcp_sources”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json. The source fixture registers and compares a scalar torch.Tensor; native archive and metadata layout cases pass in native-results.json.

#### MAIN-042 — `@@ -507,7 +512,6 @@ static void FinishOutputFile(std::ofstream& output, std::filesystem::path const&`

**Change:** LogicalShardSizeBytes no longer treats an empty dimension list as a zero-byte shard.

**Why:** For a zero-dimensional tensor, the product over no dimensions is one element, so its durable payload is one dtype-width rather than zero.

**Without it:** The old special case suppresses scalar tensor archives and causes their chunk metadata or following offsets to disagree with the saved tensor content.

**How it addresses that:** Starting with dtype size and multiplying only actual extents naturally yields one element for shape () and zero for any dimension whose extent is zero.

**Evidence:** Passing Python cases “test_registered_tensor_properties_match_dcp_sources”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json. The source fixture includes a zero-dimensional tensor; the scalar-leaf eight-byte encoding is a separate non-tensor path.

#### MAIN-043 — `@@ -927,9 +931,25 @@ static void EmitStorageInfo(ByteBuffer& b, std::string_view relativePath, uint64`

**Change:** BytesStorageMetadata emission can attach nvrx_scalar_type for bool, uint64, int64, float64 or none; ordinary blobs receive no such field.

**Why:** The requested Python object supplies container and object identity, but a primitive placeholder does not identify the saved numeric category. Eight 0xff bytes can mean -1 or UINT64_MAX, and True must remain distinct from 1.

**Without it:** Without a primitive wire tag, load cannot reliably distinguish these payloads or a raw eight-byte blob. Unknown primitive categories would also be accepted without a defined restore meaning.

**How it addresses that:** The tag supplies only the scalar wire category; the same existing PyTorch BytesStorageMetadata class still locates the raw payload. Unsupported primitives fail explicitly, and no Python reconstruction schema or torch.save blob is added.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; “distcp reader assembles local ranges across writer files”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-044 — `@@ -1007,6 +1027,17 @@ static BlobsByFqn CollectBlobs(StateTree const& registry, ByteStorage const& sto`

**Change:** EncodeScalar converts each supported StateTree primitive into exactly eight host-little-endian bytes, bit-casting int64/double, widening unsigned/bool, and encoding None as eight zero bytes.

**Why:** StateTree scalars have values in registry metadata and previously had no durable blob payload. The approved design saves each as an independent small raw record, preserving INT64_MIN, UINT64_MAX and double signed zero.

**Without it:** No raw scalar record can be emitted without a stable encoding. Numeric conversion of doubles or signed values instead of bit-preserving conversion can alter signed zero or boundary bit patterns; rejecting Unknown also rejects a registered None.

**How it addresses that:** The helper returns owned fixed-size bytes with a defined category-specific representation. The existing little-endian-host assertion establishes the byte order, and unsupported non-None categories fail.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; “snapshot descriptors larger than a shared-memory slot save successfully”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-045 — `@@ -1029,6 +1060,12 @@ static BlobMetadataByFqn CollectBlobMetadata(StateTree const& registry, std::uno`

**Change:** CollectBlobMetadata adds an eight-byte length for every scalar FQN and each of its selected replica ranks.

**Why:** The metadata builder computes physical file positions from per-writer tensor and non-tensor byte totals. Scalar owners selected by the existing planner must participate in those same totals.

**Without it:** Scalars would be written without a storage index, and subsequent blob offsets would omit their eight bytes. Assuming rank 0 instead would misaddress a scalar owned by another selected writer.

**How it addresses that:** The existing blobs-by-FQN/per-rank map now carries scalar lengths too, so its existing owner choice and cursor accounting cover scalar records without another daemon planning mode.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; “payload traversal groups blobs and tensors independently of node order”; “shared scalar values and growing local blobs survive saves”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-046 — `@@ -1088,7 +1125,10 @@ static ByteBuffer BuildMetadataPkl(StateTree const& globalRegistry, BlobMetadata`

**Change:** When emitting a non-tensor definition, BuildMetadataPkl looks up the corresponding StateTree node and passes a scalar pointer only for actual scalar nodes.

**Why:** Scalars share byte-storage layout and ordering with opaque blobs but require their small primitive category tag. Fixed blob FQNs may represent synthesized shard suffixes rather than direct tree node names.

**Without it:** Tagging every byte entry would misinterpret raw payloads; tagging none would make signed/unsigned/bool/None decoding ambiguous. Unconditionally dereferencing a missing synthesized node handle would be invalid.

**How it addresses that:** A missing node handle or a non-scalar node maps to nullptr and emits ordinary BytesStorageMetadata; an actual scalar receives only its primitive tag.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; “payload traversal groups blobs and tensors independently of node order”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-047 — `@@ -1099,9 +1139,9 @@ static ByteBuffer BuildMetadataPkl(StateTree const& globalRegistry, BlobMetadata`

**Change:** The previous-shard deduplication sentinel changes from an empty DimRange to an explicitly absent optional range; adjacent variable alignment follows the longer type.

**Why:** An empty DimRange is also the valid coordinate description of a zero-dimensional tensor chunk. The deduplicator must represent the state before seeing any chunk separately.

**Without it:** Once zero-dimensional tensor shards are retained, the first such shard equals the old default sentinel and its storage index is skipped even though its archive advances the writer cursor.

**How it addresses that:** The sentinel starts absent and becomes the actual range after the first emission, keeping all existing duplicate-replica cursor accounting.

**Evidence:** Passing Python cases “test_registered_tensor_properties_match_dcp_sources”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json. This fixture includes registered scalar tensors; the first-empty-range failure follows directly from the old equality check.

#### MAIN-048 — `@@ -1113,7 +1153,7 @@ static ByteBuffer BuildMetadataPkl(StateTree const& globalRegistry, BlobMetadata`

**Change:** The duplicate-range check now compares against the previous shard only when a previous shard exists.

**Why:** This is the consuming half of the explicit absent sentinel introduced immediately above; empty coordinate tuples are valid tensor locations.

**Without it:** An unconditional comparison against an empty default range suppresses the first zero-dimensional shard’s metadata entry. This guard must accompany the sentinel type change.

**How it addresses that:** The first shard is always emitted, and later identical replica ranges still advance their own physical writer cursors while sharing one logical metadata key.

**Evidence:** Passing Python cases “test_registered_tensor_properties_match_dcp_sources”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json. Native metadata tests also validate replicated writer offsets.

#### MAIN-049 — `@@ -1147,7 +1187,19 @@ static ByteBuffer BuildMetadataPkl(StateTree const& globalRegistry, BlobMetadata`

**Change:** WriteRankShard gathers scalars owned by the current selected rank, keeps their eight-byte encodings in a local ordered map, and exposes string views of those bytes through the existing blob map; duplicate scalar/blob keys fail.

**Why:** Scalar values arrive in the snapshot registry, not the staged tensor/blob byte region. They need durable bytes, but should reuse the established non-tensor ordering, selected writer ownership and file-writing path.

**Without it:** A scalar absent from blobs is never persisted. Pointing a string_view at a temporary encoding leaves dangling memory before output. Ignoring duplicate keys can silently replace a raw blob or scalar.

**How it addresses that:** The scalarData map owns stable array storage until file output finishes, and the same sorted blob collection places it beside raw blobs. Membership in scalar.replicas follows the existing coordinator plan; no peer payload is forwarded to rank 0.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; “capture planning balances scalar and replicated tensor owners”; “shared scalar values and growing local blobs survive saves”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-050 — `@@ -1219,9 +1271,6 @@ void WriteRankShard(std::filesystem::path const& ckptDir, Rank rank, StateTree c`

**Change:** The two-argument WriteMetadata forwarding overload is deleted; callers use the single explicit size-map signature.

**Why:** The overload only supplied {} and duplicated an API the user requested to keep singular, with no optional default argument.

**Without it:** Keeping it causes no observed runtime failure. It leaves unnecessary surface area and permits call sites to hide whether dynamic blob-size overrides are supplied.

**How it addresses that:** The retained implementation accepts exactly the same map as before; tensor-only and static synthetic fixtures now pass {} explicitly.

**Evidence:** Passing native cases “distcp::WriteMetadata emits .metadata for shards rank 0 never wrote”; “distcp Blobs live in their rank's shard file”; “distcp::WriteMetadata emits an unpickle-able .metadata”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MAIN-051 — `@@ -1237,11 +1286,820 @@ void WriteMetadata(std::filesystem::path const&                     ckptDir,`

**Change:** WriteMetadata emits the torch_dist metadata.json marker only for the legacy common_state/shard_0_1 bundle and removes a stale marker for independent native leaves. The rest of the hunk adds the complete native reader: an inert pickle syntax/value reader, metadata field/dtype/dimension validation, bounded relative-file range reads, tensor ZIP decoding, stride-aware dense extraction, multi-chunk intersection copying, and filling of the caller’s existing requested registry.

**Why:** The native/FSDP format saves primitive/raw leaves rather than torch.save objects and therefore needs a matching C++ read path. A save writer is not necessarily the load rank, and the requested tensor slice can span several saved chunks. Typed Python destinations supply structure and object identity; loading every saved key or inventing a schema would contradict that contract. Legacy torch_dist still needs its established marker-driven load route.

**Without it:** Main has no native reader, and PyTorch’s BytesStorageMetadata route expects torch.load-compatible objects rather than these raw leaves. Incorrect markers send raw data through that route; without the marker, a legacy io.BytesIO common-state bundle is routed through the native reader. Reading only __<loadrank>_0.distcp misses peer-owned data. Treating pickle REDUCE/GLOBAL as calls would execute metadata code; ignoring archive strides/storage offsets gives wrong values for views. Unowned read buffers leave blob/tensor handles dangling. Missing range/overflow/coverage checks can accept truncated, overlapping or incompletely assembled tensors.

**How it addresses that:** The marker is tied to the actual legacy bundle FQN. PickleReader stores globals, reductions, memo aliases, BUILD state, torch.Size and persistent storage references as inert nodes; it never imports or calls Python. Field helpers validate expected types, nonnegative dimensions and supported dtypes. ReadFileRange checks relative paths, offsets and lengths against the actual file. The miniz reader validates archive byte order, rebuild form, dtype/storage references and shape; dense extraction respects storage offsets and strides, coalesces contiguous blocks, checks multiplication/offset overflow and source bounds, and releases ZIP state on success or exception. ReadCheckpoint indexes .metadata by FQN plus chunk offsets, visits only existing local leaves, decodes exactly eight-byte tagged primitives (including bounded bool and zero None) or retains raw blobs uninterpreted, and requires a DTensor destination for tensor entries. It validates full shape and requested/chunk ranges, reads each intersecting chunk from the metadata-selected writer file, rejects overlap/incomplete coverage and creates dense CPU shards in saved dtype for the binding to copy/cast into typed destinations. The returned vector owns every raw/tensor allocation until restoration ends. Strict mode rejects missing requested keys; partial mode marks only those omitted local nodes Invalid so their Python destinations remain unchanged. It does not reconstruct unrequested keys or deserialize opaque blob objects.

**Evidence:** Passing native cases “distcp reader assembles local ranges across writer files”; “distcp reader rejects missing tensors and truncated payloads”; “distcp metadata reader treats pickle globals as inert data”; “checkpoint scalars occupy eight typed bytes beside opaque blobs”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json. End-to-end sync/async FSDP resume is recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/model/fsdp-comparison/results.json; the legacy torch_dist fresh/resume control is in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/model/torchdist-control-results.json. Archive view/bounds logic is also statically reviewed here; these named native cases are not claimed to cover every malformed archive variation.

### `src/checkpoint/distcp.h`

#### MAIN-052 — `@@ -7,17 +7,17 @@`

**Change:** The public storage header includes vector, removes the redundant WriteMetadata overload and stale empty-Blob-map sentence, and declares ReadCheckpoint(directory, existingTree, allowPartialLoad) returning owned ByteStorage buffers.

**Why:** The binding needs one native entry point that reads metadata plus data into its scan-created registry. Ownership must outlive C++ raw handles until the second Python traversal has finished. Missing-key policy is an explicit existing loader choice.

**Without it:** Without the declaration the binding cannot call the reader; without returned ownership its blob/tensor handles refer to freed local allocations. Retaining an empty-map comment refers to an argument this API does not have. Keeping the redundant metadata overload adds complexity but no runtime benefit.

**How it addresses that:** The signature makes requested-tree mutation and buffer ownership explicit, exposes one metadata writer with an explicit size map, and keeps partial loading as a required Boolean: false rejects missing requested values; true leaves only those destinations untouched via Invalid nodes.

**Evidence:** Passing native cases “distcp reader assembles local ranges across writer files”; “distcp reader rejects missing tensors and truncated payloads”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

### `src/primitives64bit.h`

#### MAIN-053 — `@@ -25,6 +25,7 @@ struct Primitives64Bit`

**Change:** Add a Boolean scalar category distinct from Unsigned.

**Why:** Individual Python True/False leaves need to retain their boolean identity when the native reader reconstructs their values; uint8_t values must remain unsigned integers.

**Without it:** Static consequence: the previous type descriptor assigns bool the unsigned category, so saved boolean leaves are indistinguishable from one-byte unsigned values.

**How it addresses that:** The separate category gives the writer and restore path an explicit boolean tag without adding a Python object envelope.

**Evidence:** src/benchmark/ckpttest.cpp: "registry serialization retains scalar values types and replicas" round-trips bool, uint8, signed/unsigned bounds, negative zero, and None; it explicitly distinguishes bool from uint8 and exercises bool/uint64 casts. /home/coder/workspace/build/nvrx-dtensor-direct-load-20261205/validation/native-leaf-contracts/test_leaf_contracts.py: test_exact_primitive_and_raw_blob_roundtrip and test_enum_and_numpy_scalar_types. These are recorded artifact-only integration checks, not new committed tests.

#### MAIN-054 — `@@ -36,16 +37,16 @@ struct Primitives64Bit`

**Change:** Widen the category bit field to three bits and select the Boolean category before the general unsigned-integral branch; retain signed treatment of char.

**Why:** The fifth category has value four and cannot fit the old two-bit field. In C++, bool also satisfies the unsigned-integral trait, so its special case must come first.

**Without it:** Static consequence: a two-bit field truncates the Boolean category; leaving bool under the generic trait loses its identity. The removed char comment has no runtime effect.

**How it addresses that:** Three category bits preserve the new tag while the existing one-byte descriptor size assertion remains valid; the first branch gives bool that tag.

**Evidence:** src/benchmark/ckpttest.cpp: "registry serialization retains scalar values types and replicas" round-trips bool, uint8, signed/unsigned bounds, negative zero, and None; it explicitly distinguishes bool from uint8 and exercises bool/uint64 casts. src/primitives64bit.h retains static_assert(sizeof(Type) == 1).

#### MAIN-055 — `@@ -63,6 +64,7 @@ struct Primitives64Bit`

**Change:** Expose a Boolean type predicate beside the existing numeric predicates.

**Why:** The Python restore and native metadata paths need to recognize the new tag without conflating it with unsigned integers.

**Without it:** Static consequence: callers cannot use the Boolean-specific dispatch added in this branch; reverting this declaration alone also fails compilation where it is referenced.

**How it addresses that:** The predicate compares the descriptor category directly and is reused by typed casts and Python scalar restoration.

**Evidence:** src/benchmark/ckpttest.cpp: "registry serialization retains scalar values types and replicas" round-trips bool, uint8, signed/unsigned bounds, negative zero, and None; it explicitly distinguishes bool from uint8 and exercises bool/uint64 casts. src/python/bindings.cpp: ScalarPythonValue dispatches through this predicate before integer conversion.

#### MAIN-056 — `@@ -162,6 +164,7 @@ struct Primitives64Bit`

**Change:** Allow floating-point destinations to convert a Boolean scalar from its unsigned payload.

**Why:** Adding a separate category must preserve the existing scalar conversion contract, where false/true can be read numerically as zero/one.

**Without it:** Static consequence: Cast<double>() on a Boolean-tagged value reaches Unsupported Cast because the source switch lacks the new case.

**How it addresses that:** The Boolean case shares the unsigned storage conversion, matching the existing bool storage representation.

**Evidence:** src/primitives64bit.h: bool uses UnsignedTraits and the same _val.u payload as unsigned integers; src/benchmark/ckpttest.cpp: "registry serialization retains scalar values types and replicas" round-trips bool, uint8, signed/unsigned bounds, negative zero, and None; it explicitly distinguishes bool from uint8 and exercises bool/uint64 casts. The source-level switch supplies float conversion; no separate boolean-to-double runtime case is claimed.

#### MAIN-057 — `@@ -172,18 +175,20 @@ struct Primitives64Bit`

**Change:** Allow Boolean sources in signed/unsigned conversions and Boolean destinations in the unsigned-storage cast branch.

**Why:** The restore path calls Cast<bool>(), and native diagnostics/tests also convert booleans to numeric forms; the new category must work in both directions.

**Without it:** Static consequence: a Boolean destination no longer qualifies for the old IsUnsigned-only branch and throws Unknown type; Boolean sources also miss the numeric source switches.

**How it addresses that:** The category joins the existing unsigned payload branch and its switch cases, preserving zero/one semantics without a second representation.

**Evidence:** src/benchmark/ckpttest.cpp: "registry serialization retains scalar values types and replicas" round-trips bool, uint8, signed/unsigned bounds, negative zero, and None; it explicitly distinguishes bool from uint8 and exercises bool/uint64 casts. /home/coder/workspace/build/nvrx-dtensor-direct-load-20261205/validation/native-leaf-contracts/test_leaf_contracts.py: test_exact_primitive_and_raw_blob_roundtrip and test_enum_and_numpy_scalar_types. These are recorded artifact-only integration checks, not new committed tests.

### `src/python/binding.h`

#### MAIN-058 — `@@ -16,15 +16,6 @@`

**Change:** Remove the tuple-wide homogeneous-type helper.

**Why:** The shared walker now visits list/tuple elements as individual leaves. Its dispatch no longer needs to decide that an entire sequence is a string or numeric blob.

**Without it:** No standalone runtime failure: leaving the unused template would only retain dead code for the removed sequence-blob implementation.

**How it addresses that:** Deleting the unused helper reduces the public binding header and avoids maintaining an obsolete second sequence classification rule.

**Evidence:** src/python/bindings.cpp: RegisterStateDictRecr recursively visits each sequence index. tests/test_sharded_tensor_registration.py: test_state_registration_accepts_integer_enum_list and test_register_state_dict_matches_nested_optimizer_bucket_lists.

#### MAIN-059 — `@@ -73,16 +64,13 @@ class PyStateDictAccessor`

**Change:** Declare the dtype inverse mapping, metadata-only Torch load registration, and sharded-wrapper type predicate; remove the old externally declared dictionary walker and its obsolete sequence-helper comment.

**Why:** The common walker needs narrowly scoped Torch hooks: identify wrappers whose own checkpoint key is authoritative, describe a requested tensor without capturing its payload, and reconstruct a dtype from its stored ID. The walker itself now depends on the private accessor operation and stays in bindings.cpp.

**Without it:** Static consequence: the new cross-file calls have no declarations and do not compile. Keeping the old walker declaration advertises an interface with no matching implementation. Removing the comment has no runtime consequence.

**How it addresses that:** The header exports only the required Torch-specific helpers while the save/load traversal remains one private implementation. Existing sharded tensor/object registration hooks remain available.

**Evidence:** src/python/torch_bindings.cpp: IsTorchShardedState, TryRegisterTorchLoadStateDict, TorchDtypeObject. tests/test_sharded_tensor_registration.py: test_nested_shards_use_absolute_checkpoint_keys and test_register_load_factory_uses_dotted_checkpoint_key. Artifact test: test_torch_dtype_generator_device_and_empty_tensor_identity in the native-leaf-contracts directory.

### `src/python/bindings.cpp`

#### MAIN-060 — `@@ -1,6 +1,7 @@`

**Change:** Include the native distcp reader declaration in the Python extension implementation.

**Why:** The load entry point now calls checkpoint::distcp::ReadCheckpoint directly to fill the requested StateTree before restoring Python values.

**Without it:** Static consequence: reverting this include alone leaves the new native reader call undeclared and prevents compilation.

**How it addresses that:** The existing distcp interface supplies the reader and its returned payload owners; no extra Python serialization layer is introduced.

**Evidence:** src/python/bindings.cpp: LoadPythonCheckpoint calls ReadCheckpoint. src/benchmark/ckpttest.cpp: "distcp reader assembles local ranges across writer files" and "distcp reader rejects missing tensors and truncated payloads".

#### MAIN-061 — `@@ -12,12 +13,24 @@`

**Change:** Add direct standard-library dependencies, a byte-buffer alias, a dictionary-key signature alias, and the private Python-type lookup declaration.

**Why:** The shared accessor stores copied blob bytes, checks fixed container keys, copies memoryview data, and resolves supported Python types in one place.

**Without it:** Static consequence: removing these definitions while retaining their uses prevents compilation. The aliases themselves do not change checkpoint semantics.

**How it addresses that:** The declarations make the actual buffer ownership and map/set-based structure checks explicit rather than relying on transitive includes or duplicate type lists.

**Evidence:** src/python/bindings.cpp: RegisterBlob, RecordContainer, FinishRegistration, StatePythonTypes, and the memoryview CaptureState branch. tests/test_sharded_tensor_registration.py: test_register_state_dict_rejects_changed_dictionary_keys and test_register_state_dict_accepts_empty_dynamic_blob.

#### MAIN-062 — `@@ -75,7 +88,7 @@ struct PythonStateTree`

**Change:** Initialize the accessor with its supported Python module/type table.

**Why:** The same accessor operations need to recognize Namespace, Enum, NumPy values, tensors, dtype, Generator, and device consistently during capture, request description, and restoration.

**Without it:** Static consequence: the added operations would query an empty type dictionary and fail type lookup; this is initialization for those operations, not a second registration mode.

**How it addresses that:** Each accessor obtains its Python type table while the caller holds the GIL, and the table lives with that accessor across its traversal.

**Evidence:** src/python/bindings.cpp: StatePythonTypes and Accessor CaptureState/DescribeState/RestoreState. Artifact tests: test_nested_containers_and_non_string_keys, test_enum_and_numpy_scalar_types, and test_torch_dtype_generator_device_and_empty_tensor_identity.

#### MAIN-063 — `@@ -87,9 +100,22 @@ struct PythonStateTree`

**Change:** Extend the existing accessor with capture/describe/restore leaf operations, container/path validation, retained raw-blob registration, per-scan type/key/path tables, and the explicit partial-load flag.

**Why:** The user-requested flow has one traversal over the supplied dictionary for save and load. Different leaf operations let that traversal capture current values, describe requested tensor ranges, or fill the original Python objects. Key/path sets enforce the fixed registration structure and unambiguous leaf addresses.

**Without it:** Static consequence: the new walker has no leaf operations or structural bookkeeping without these declarations. A separate load-side object model would otherwise duplicate traversal; missing partial policy would not distinguish requested absent leaves from errors.

**How it addresses that:** The accessor owns the small operation-specific state while retaining the existing StateTree registration methods. Partial load only permits requested missing leaves to retain their caller-supplied value; it does not relax malformed-data validation.

**Evidence:** src/python/bindings.cpp: the same ScanStateDictionary dispatches to CaptureState, DescribeState, and RestoreState. tests/test_sharded_tensor_registration.py: test_register_state_dict_rejects_changed_dictionary_keys, test_register_state_dict_rejects_cyclic_tensor_lists. Artifact tests: test_missing_strict_and_partial_load and test_nested_containers_and_non_string_keys.

#### MAIN-064 — `@@ -134,6 +160,11 @@ struct PythonStateTree`

**Change:** Record whether Python state has been registered and reject a first registration after registry synchronization.

**Why:** Finalizing an empty model state is useful for load. It must not later accept a first save registration against an already fixed, empty registry, where every incoming leaf would be absent from the capture plan.

**Without it:** Static consequence: without this guard, first registration after finalization can be silently filtered to no registered leaves. This is an invariant check; no separately reproduced late-registration failure is claimed.

**How it addresses that:** The guard rejects that ordering with a concrete error, and the registration flag lets finalization skip scanning a dictionary that was never supplied.

**Evidence:** src/python/bindings.cpp: RegisterStateDict checks _localRegistry.IsFinalized; Scan returns immediately when !_registered. Artifact native-leaf-contracts tests construct load-capable roots and exercise actual save/load. tests/test_sharded_tensor_registration.py: test_state_registration_runs_asynchronously covers the preserved asynchronous registration contract.

#### MAIN-065 — `@@ -198,7 +229,13 @@ struct PythonStateTree`

**Change:** Store the registration/key-signature state on PythonStateTree and declare the common leaf-operation member-pointer type and dictionary scan.

**Why:** The signature must survive between initial registration and later saves so changed keys can be rejected. A single operation signature allows save capture and both load passes to use the existing accessor and one walker.

**Without it:** Static consequence: container validation would have no prior signature, and operation-based traversal declarations would be missing. These are local bookkeeping fields, not a new checkpoint format or user-facing mode.

**How it addresses that:** The model owns the persistent registration signature; each scan supplies one of the three accessor leaf operations.

**Evidence:** src/python/bindings.cpp: RecordContainer compares _dictionaryKeys after finalization and FinishRegistration returns the new signature. tests/test_sharded_tensor_registration.py: test_register_state_dict_rejects_changed_dictionary_keys and test_save_rejects_omitted_registered_value.

#### MAIN-066 — `@@ -240,6 +277,11 @@ StateNode* PythonStateTree::Accessor::RegisterStateByFQN(std::string_view fqn, S`

**Change:** Route dotted child names through the existing fully-qualified-path registration method.

**Why:** The unified walker supplies full addresses from the root. Existing Torch dtype/Generator helpers call RegisterState with that address, while tensor helpers already register by FQN; both must create the same parent/leaf structure.

**Without it:** Static consequence: a dotted dtype or Generator name can become one literal child, disagreeing with the nested tree addressed by later FQN lookup. No model-specific failure is fabricated for this isolated hunk.

**How it addresses that:** The parent prefix is combined with the supplied name once and then normalized by RegisterStateByFQN; ordinary non-dotted children keep the existing code path.

**Evidence:** src/python/torch_bindings.cpp: TryRegisterTorchStateDict registers dtype and Generator through RegisterState. tests/test_snapshot_planning.py: test_capture_updates_normalized_dotted_paths. Artifact test: test_torch_dtype_generator_device_and_empty_tensor_identity; nested-address behavior is additionally covered by test_nested_containers_and_non_string_keys.

#### MAIN-067 — `@@ -255,7 +297,6 @@ StateNode* PythonStateTree::Accessor::RegisterState(StateNode::Handle parent, st`

**Change:** Remove an unused local test for FixedSizeBlob during shard refresh.

**Why:** The variable has no reads and does not participate in the retained metadata checks or RefreshTensorShard call.

**Without it:** No runtime failure: retaining it only leaves dead code and may trigger an unused-variable diagnostic under strict builds.

**How it addresses that:** Delete the dead assignment while preserving the entire shard-refresh operation and validation.

**Evidence:** src/python/bindings.cpp: the following shard loop still refreshes or adds each shard. tests/test_sharded_tensor_registration.py: test_register_state_dict_repoints_sharded_tensor_data and test_register_state_dict_refreshes_sharded_tensor_factory_outputs.

#### MAIN-068 — `@@ -345,10 +386,11 @@ void PythonStateTree::ReleasePythonObjects_()`

**Change:** Have Scan acquire the GIL once, run the shared capture traversal, store its verified container signature, and skip scans before any state dictionary is registered.

**Why:** The model still builds the StateTree on first registration and refreshes its selected values later. The new traversal performs Python reference/type operations throughout, and fixed dictionary keys must be checked after every refresh.

**Without it:** Static consequence: calling the removed walker would not compile; omitting the GIL violates the Python API contract; omitting signature finalization fails to detect removed containers. The early return permits load-only roots with no saved dictionary.

**How it addresses that:** The scan creates the existing accessor, selects CaptureState on the common walker, and records FinishRegistration rather than introducing a second save registration API.

**Evidence:** tests/test_sharded_tensor_registration.py: test_register_state_dict_is_the_only_state_registration_method, test_register_state_dict_refreshes_when_the_same_dictionary_is_reused, test_register_state_dict_rejects_changed_dictionary_keys, test_register_state_dict_rejects_missing_registered_path. tests/test_snapshot_planning.py: test_capture_refreshes_only_selected_values_using_checkpoint_keys.

#### MAIN-069 — `@@ -359,356 +401,359 @@ void PythonStateTree::SaveCheckpoint(cipc::SnapshotId iteration, std::filesystem`

**Change:** Replace the save-only tuple/list/RNG/blob codecs and heterogeneous dispatch with one accessor-based recursive walker and native load-into. The leaf codecs store bool/int64/uint64/float64/None independently; store UTF-8 strings, bytes, memoryviews, primitive NumPy arrays, and device names as raw dynamic blobs; and reuse the Torch tensor/dtype/Generator handlers. Add capture, request-description, and restoration implementations plus the concrete LoadPythonCheckpoint and reference-safe registration wrapper.

**Why:** The supplied destination dictionary provides Python container and object identity, so load does not need a serialized object schema or torch.save object envelope. One walker preserves dict/Namespace keys and list/tuple indices across save and both load passes. Capture must retain copied payloads until snapshot completion, refresh variable-length blobs, normalize Enum/NumPy scalars, avoid leaf-path overlap, and enforce the agreed fixed container keys. Tensor requests need global/local geometry without capturing their current contents. Restore must update existing tensor/array/Generator objects and replace immutable Python values as the traversal returns.

**Without it:** Static consequences of retaining the removed implementation: there is no functioning native dictionary load; None is skipped; heterogeneous nested tuples/lists cannot be represented by the homogeneous sequence codecs; sequence and RNG byte layouts do not supply the independently addressable leaves used by the new native reader; unsigned values above INT64_MAX cannot use its signed-only scalar conversion; the wide-character string codec does not match the raw UTF-8 restore contract. The old visited-container set also suppresses repeated aliases rather than rejecting only active recursion. Slice-specific save encoding is removed; the current supported load-into contract rejects unsupported value types instead of silently persisting an unimplemented restoration representation. Omitting new ownership storage would leave native handles pointing into destroyed temporary byte buffers. Omitting the second traversal would leave destination scalars unchanged after a successful file read.

**How it addresses that:** The common RegisterStateDictRecr uses CaptureState, DescribeState, or RestoreState as a member-pointer operation. It checks active recursion/depth, traverses dicts and namespaces in place, updates lists in place, and rebuilds tuples/namedtuples only when an immutable child changes. Non-sharded leaves reserve unique normalized addresses; sharded wrappers keep their existing authoritative checkpoint keys. Capture makes stable byte copies through RetainBlobData and represents zero-sized tensors as empty blobs. Describe builds a rank-local request tree with tensor geometry or non-tensor placeholders. Load waits for queued work, releases the GIL for ReadCheckpoint, keeps its returned ByteStorage owners alive, then restores through the same walker. Tensor bytes are copied into the original destination, preserving dtype conversion through copy_; arrays use destination dtype/shape, Generators use set_state, raw archive-looking bytes stay opaque, and Enum/NumPy scalar classes come from the destination. Missing leaves error unless explicit partial loading or an out-of-mesh DTensor makes the leaf inapplicable. No collectives or generic pickle decoding are introduced in this binding. Mapping assignments reuse the original Python key objects, preserving integer and tuple dictionary keys; only the registry address uses their string form. Namespace classes and mutable container identities are retained. Primitive descriptor types, including None versus numeric scalars, remain fixed after registration; updated values and dynamic blob lengths refresh on each capture. Enum and NumPy scalar classes are reconstructed from the caller’s prototype rather than persisted type hints.

**Evidence:** Committed tests: tests/test_sharded_tensor_registration.py::test_register_state_dict_matches_optimizer_tuple_keys, test_register_state_dict_accepts_factory_shards_inside_nested_lists, test_register_state_dict_accepts_mixed_nested_optimizer_shards, test_state_registration_accepts_integer_enum_list, test_register_state_dict_rejects_cyclic_tensor_lists, test_register_state_dict_accepts_empty_dynamic_blob, test_register_state_dict_refreshes_dynamic_blob_size, test_register_state_dict_rejects_changed_dictionary_keys, test_register_state_dict_accepts_empty_tensor, test_save_releases_retained_python_objects, and test_nested_shards_use_absolute_checkpoint_keys. tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque. The artifact-only native-leaf-contracts/test_leaf_contracts.py additionally has test_exact_primitive_and_raw_blob_roundtrip, test_nested_containers_and_non_string_keys, test_enum_and_numpy_scalar_types, test_numpy_array_dtype_shape_and_identity, test_torch_dtype_generator_device_and_empty_tensor_identity, test_tensor_load_converts_file_dtype_into_destination, test_missing_strict_and_partial_load, test_truncated_payload_raises, and test_changed_scalar_type_rejected. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

#### MAIN-070 — `@@ -796,11 +841,7 @@ NB_MODULE(checkpoint, m)    // NOLINT`

**Change:** Bind register_state_dict to the small shared C++ wrapper and name the state_dict argument.

**Why:** The wrapper takes an extra nanobind dictionary reference while the GIL is held, then releases the GIL before queuing asynchronous registration. Both save and load retain the single public registration API.

**Without it:** Static consequence: retaining the old lambda duplicates the entry-point ownership/GIL handling. This hunk is API plumbing for the wrapper, not evidence of a separate registration-mode runtime bug.

**How it addresses that:** The method directly references RegisterStateDict, whose explicit extra reference is created before the GIL release; asynchronous capture then owns the passed dictionary.

**Evidence:** src/python/bindings.cpp: RegisterStateDict wrapper and PythonStateTree::RegisterStateDict asynchronous capture. tests/test_sharded_tensor_registration.py: test_register_state_dict_is_the_only_state_registration_method, test_state_registration_runs_asynchronously, test_save_releases_retained_python_objects.

#### MAIN-071 — `@@ -822,8 +863,10 @@ NB_MODULE(checkpoint, m)    // NOLINT`

**Change:** Expose the native load_checkpoint method after wait_for_async_completion; adjust the fluent binding layout to append it.

**Why:** The Python integration needs a native entry point for dictionary request scan, distcp read, and dictionary restore. Python traversal must run with the GIL held, while the implementation releases it only around waiting and file I/O.

**Without it:** Static consequence: Python cannot call the new native loader without this method registration. The wait method formatting has no independent runtime effect.

**How it addresses that:** The binding forwards the required path, state_dict, and allow_partial_load parameters to the concrete loader without releasing the GIL around its whole body.

**Evidence:** src/python/bindings.cpp: LoadPythonCheckpoint. Artifact tests: test_missing_strict_and_partial_load and test_torch_dtype_generator_device_and_empty_tensor_identity. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

### `src/python/distcp_shim.cpp`

#### MAIN-072 — `@@ -300,7 +300,7 @@ static void WriteMetadataImpl(std::string const& outDir, nb::list const& tensors`

**Change:** The test-only Python metadata shim passes an explicit empty dynamic-blob-size map to the single native WriteMetadata function.

**Why:** This fixture constructs its complete tree and exact blob lengths before calling the writer, so it has no size overrides to supply.

**Without it:** The two-argument shim call does not compile after removal of the redundant overload. This edit changes no payload format or Python test interface versus main.

**How it addresses that:** Passing {} adapts the existing fixture to the one supported writer API while retaining all independent PyTorch load and metadata parity checks.

**Evidence:** Passing Python cases “test_smoke_single_float32_tensor_dcp_load”; “test_multi_tensor_mixed_dtype_dcp_load”; “test_dcp_load_roundtrip”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json.

### `src/python/torch_bindings.cpp`

#### MAIN-073 — `@@ -55,6 +55,7 @@ struct CachedTypes`

**Change:** Add a cached Python DTensor type handle alongside the existing Tensor, dtype, and Generator handles.

**Why:** DTensor subclasses Tensor but has global shape and local storage; it must be identified before the ordinary tensor dispatch. This additive change is already present in my/dtensor, not a new deviation from that base.

**Without it:** Static consequence: the DTensor-specific detection has no cached type to query. Treating it as an ordinary tensor would mix global shape with local storage and can trigger tensor-size mismatch checks.

**How it addresses that:** The extra handle supports DTensor detection while leaving the existing torchDtype and torchGenerator cached entries intact.

**Evidence:** src/python/torch_bindings.cpp: IsTorchDTensor and TryRegisterTorchStateDict dispatch. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

#### MAIN-074 — `@@ -428,11 +429,16 @@ static CachedTypes const& CachedTypesGet()`

**Change:** Resolve the DTensor class only when torch.distributed is available, otherwise retain a None sentinel.

**Why:** The extension needs DTensor recognition for FSDP, while type-cache initialization also serves ordinary tensors on builds without distributed support. This is inherited unchanged from my/dtensor.

**Without it:** Static consequence: no lookup leaves DTensor-specific dispatch unavailable; an unconditional distributed-tensor import can fail on Torch builds without distributed support. No separate unavailable-distributed runtime test is claimed.

**How it addresses that:** The existing type-cache initializer conditionally imports torch.distributed.tensor and retains the resolved class for later isinstance checks.

**Evidence:** src/python/torch_bindings.cpp: CachedTypesGet checks torch.distributed.is_available before importing DTensor. tests/test_sharded_tensor_registration.py: test_concurrent_first_registration_initializes_type_cache. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

#### MAIN-075 — `@@ -445,6 +451,7 @@ static CachedTypes const& CachedTypesGet()`

**Change:** Populate the new cached DTensor field from the resolved class handle.

**Why:** The detection helper reads the cached structure, so the result of the guarded import must be transferred into it. This additive line is inherited unchanged from my/dtensor.

**Without it:** Static consequence: an uninitialized/empty DTensor handle would not provide the valid None-or-class contract expected by IsTorchDTensor.

**How it addresses that:** Move the resolved handle into the cached record beside the preserved Tensor/dtype/Generator entries.

**Evidence:** src/python/torch_bindings.cpp: CachedTypesGet initializer and IsTorchDTensor. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

#### MAIN-076 — `@@ -463,6 +470,11 @@ static bool IsTorchDtype(nb::handle obj)`

**Change:** Add guarded DTensor isinstance detection.

**Why:** DTensor needs to precede ordinary Tensor in save/load geometry dispatch, and a build without the DTensor class must still return false safely. The helper is inherited unchanged from my/dtensor.

**Without it:** Static consequence: callers cannot distinguish a distributed tensor from its Tensor base type or honor the unavailable-class sentinel.

**How it addresses that:** The helper tests that the cached type is not None before using it for isinstance.

**Evidence:** src/python/torch_bindings.cpp: TorchTensorGeometry, TorchDTensorState, TryRegisterTorchStateDict, and TryRegisterTorchLoadStateDict call the helper. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

#### MAIN-077 — `@@ -577,6 +589,41 @@ static TensorState TensorStorageState(RankTopology const& topo, std::string_view`

**Change:** Extract global dimensions and the current rank’s local chunk offsets/sizes for DTensors; use full ranges for ordinary tensors; reject Partial placements, unsupported chunk counts/dimensions, and out-of-bounds geometry; skip ranks outside the mesh.

**Why:** The daemon must receive accurate global shard addresses using local metadata alone. Resolving Partial placements would require a reduction, which violates the no-collective requirement. The geometry helper is inherited unchanged from my/dtensor.

**Without it:** Static consequence: the Tensor base path can pair global DTensor dimensions with only local bytes, producing incorrect placement or size mismatches. Saving a Partial value as a complete shard would persist an unreduced contribution. Out-of-mesh ranks have no owned chunk.

**How it addresses that:** The helper reads device_mesh.get_coordinate, placements, shape, and __create_chunk_list__ without collecting payloads or exchanging data. It validates one locally owned rectangular chunk before constructing the registry metadata.

**Evidence:** src/python/torch_bindings.cpp: TorchTensorGeometry contains no distributed collective calls; its results feed both capture and metadata-only load requests. src/benchmark/ckpttest.cpp: "distcp reader assembles local ranges across writer files" verifies rectangular-range assembly across changed writer/reader ranks. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75. Unsupported placement/error branches have source-level validation; no unrun branch-specific test is claimed.

#### MAIN-078 — `@@ -609,6 +656,32 @@ static TensorState TorchTensorState(RankTopology const& topo, std::string_view n`

**Change:** Capture DTensor local storage through the existing tensor handler, then replace its dimensions/ranges with the validated global geometry; skip empty/nonparticipant chunks and verify logical byte counts.

**Why:** The existing tensor handler already owns quantization/materialization and snapshot lifetime logic. FSDP needs those bytes associated with the DTensor’s global location, and scalar tensors must retain shape () rather than be reinterpreted as vectors. This helper is inherited unchanged from my/dtensor.

**Without it:** Static consequence: using local dimensions as global metadata makes shard coordinates incompatible with FSDP load; using global dimensions with the local byte count violates size invariants. A nonparticipant or empty local chunk must not be advertised as stored data.

**How it addresses that:** Reuse the local _local_tensor capture, preserve its retained owner/header, overwrite only geometry, check unheadered logical storage size, and register the validated shard. Shape () passes through the geometry as zero axes with one dtype-sized element.

**Evidence:** src/python/torch_bindings.cpp: TorchDTensorState calls TorchTensorState and retains its owner/header. tests/test_dcp_load.py: test_registered_tensor_properties_match_dcp_sources includes scalar targets. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

#### MAIN-079 — `@@ -962,8 +1035,20 @@ bool TryRegisterTorchStateDictList(PyStateDictAccessor& scan, StateNode::Handle`

**Change:** Expose existing Megatron sharded-wrapper detection and dispatch DTensors or zero-dimensional tensors through the global/local geometry capture before the ordinary Tensor branch.

**Why:** The generic walker must retain authoritative wrapper keys instead of reserving container-location addresses as separate leaves. DTensors are Tensor subclasses, and ordinary scalar tensors need shape () metadata. These additive changes are inherited unchanged from my/dtensor.

**Without it:** Static consequence: the Tensor base branch handles DTensors first and loses their global/local distinction; scalar metadata can be reshaped incorrectly. Reserving wrapper container paths can create false overlap conflicts although the actual checkpoint FQN differs.

**How it addresses that:** The predicate identifies the existing tensor/factory/object wrappers without decomposing them. The early tensor branch registers only real local shards and leaves existing wrapper registration behavior in place.

**Evidence:** tests/test_sharded_tensor_registration.py: test_nested_shards_use_absolute_checkpoint_keys, test_register_state_dict_accepts_factory_shards_inside_nested_lists, and test_register_state_dict_matches_optimizer_tuple_keys. tests/test_dcp_load.py: test_registered_tensor_properties_match_dcp_sources. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

#### MAIN-080 — `@@ -1001,3 +1086,33 @@ bool TryRegisterTorchStateDict(PyStateDictAccessor& scan, StateNode::Handle node`

**Change:** Provide dtype-ID-to-Torch-object lookup and metadata-only registration of the destination tensor’s global/local ranges for load.

**Why:** The first load pass must describe requested storage from the caller’s tensors without copying their current payload or registering temporary snapshot references. The restore pass also needs the file dtype for frombuffer and stored torch.dtype leaves. These helpers are inherited unchanged from my/dtensor.

**Without it:** Static consequence: reusing the save registration would capture destination bytes and unnecessary snapshot owners instead of a read request. Without the inverse mapping, restore cannot construct the typed buffer or dtype leaf. Empty tensor requests also cannot use the ordinary nonempty-shard validation.

**How it addresses that:** The load helper records dtype, rank, dimensions, and requested byte count with a zero handle on CPU; it skips ranks outside the mesh and inserts zero-length requests directly. The inverse lookup uses the existing dtype table and rejects unsupported IDs. Returned read buffers are owned by LoadPythonCheckpoint through restoration.

**Evidence:** src/python/bindings.cpp: DescribeState calls this helper, FillTensorDestination calls the inverse dtype mapping, and LoadPythonCheckpoint retains the returned buffers. src/benchmark/ckpttest.cpp: "distcp reader assembles local ranges across writer files". Artifact tests: test_tensor_load_converts_file_dtype_into_destination and test_torch_dtype_generator_device_and_empty_tensor_identity. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

### `src/state.h`

#### MAIN-081 — `@@ -673,6 +673,7 @@ template <> struct fmt::formatter<StateNode::Variant> : fmt::formatter<std::stri`

**Change:** Format the native Unknown scalar sentinel as null before numeric casts.

**Why:** The native primitive constructor already represents Python None using the Unknown type and zero payload; registry diagnostics must print that valid scalar rather than try to convert it to bool.

**Without it:** Static consequence: formatting a None-valued registry node falls through the numeric categories and reaches Cast<bool>(), which throws Unsupported Cast for Unknown.

**How it addresses that:** The explicit sentinel branch emits node:scalar null and leaves numeric/Boolean diagnostics unchanged.

**Evidence:** src/state.h: fmt::formatter<StateNode::Variant>. src/benchmark/ckpttest.cpp: "registry serialization retains scalar values types and replicas" includes None. tests/test_debug_semantic_objects.py: test_native_none_scalar_requires_zero_payload. The throwing formatter fallback is established by source inspection, not a separately claimed test failure.

### `src/stateserdes.h`

#### MAIN-082 — `@@ -9,7 +9,7 @@ struct StateSerDes`

**Change:** Advance the native registry wire version from 7 to 9.

**Why:** The serialized primitive descriptor now includes a separate Boolean category in its widened category field. Registry producers and consumers must agree on that interpretation instead of claiming the old wire contract.

**Without it:** Static consequence: retaining version 7 labels newly tagged Boolean descriptors as an older format, allowing an old parser to interpret an unsupported category without an explicit format mismatch. This is registry metadata versioning, not a claim that stock torch.save object checkpoints become compatible.

**How it addresses that:** The writer emits version 9 and the native reader requires it; the Python diagnostic reader handles the supported historical versions explicitly.

**Evidence:** src/stateserdes.h: Write emits WireVersion and Read rejects a mismatched version. src/benchmark/ckpttest.cpp: "registry serialization retains scalar values types and replicas". tests/test_registry_tree.py: test_registry_reader_rejects_unknown_metadata_version and parameterized registry layout tests cover version handling.

#### MAIN-083 — `@@ -298,7 +298,8 @@ struct StateSerDes`

**Change:** Print a None-valued scalar as null in the StateTree text serializer.

**Why:** The registry’s diagnostic text representation must handle the same valid Unknown sentinel as its formatter and binary serialization.

**Without it:** Static consequence: a None-valued node falls through the existing numeric checks to Cast<bool>() and throws instead of producing the text dump.

**How it addresses that:** The explicit first branch prints the sentinel without attempting a numeric conversion; other categories keep their existing rendering.

**Evidence:** src/stateserdes.h: DebugDumpLocalStateTreeKVP scalar branch. src/benchmark/ckpttest.cpp: "registry serialization retains scalar values types and replicas" and "checkpoint scalars occupy eight typed bytes beside opaque blobs" include None. The text-dump fallback consequence is from source inspection; no independent failing text-dump test is claimed.

### `src/tensor.h`

#### MAIN-084 — `@@ -285,8 +285,8 @@ struct Tensor`

**Change:** Return a one-byte element size for Tensor::DType::Bool.

**Why:** Native load requests compute requested bytes from dtype and geometry. Boolean tensors are supported Torch tensors with one byte per element, so their sizes must be defined just like other plain tensor dtypes. This line is inherited unchanged from my/dtensor.

**Without it:** Static consequence: Bool previously shared the unsupported-size branch with packed/quantized types and throws when the load path asks for its element size.

**How it addresses that:** Move only Bool into the ordinary one-byte return case; quantized types retain their existing unsupported-size treatment. This hunk does not change scalar-shape logic.

**Evidence:** src/tensor.h: GetDTypeSize. src/python/torch_bindings.cpp: TryRegisterTorchLoadStateDict multiplies it by requested extents; src/python/bindings.cpp: FillTensorDestination uses it to validate destination byte count. This establishes the required size statically; no dedicated Boolean-tensor round-trip test is claimed.

### `tests/test_dcp_load.py`

#### MAIN-085 — `@@ -328,7 +328,7 @@ def test_registered_tensor_properties_match_dcp_sources(`

**Change:** Use a zero-dimensional destination for the saved scalar tensor.

**Why:** A scalar tensor retains shape () in the native registry and DCP metadata.

**Without it:** The test requests shape (1,) and compares a reshaped value, concealing the shape contract instead of testing the saved scalar.

**How it addresses that:** The destination now has the same rank as the source, so the existing metadata and load assertions exercise a genuine scalar round trip.

**Evidence:** Existing test_registered_tensor_properties_match_dcp_sources; native and Python validation suites.

#### MAIN-086 — `@@ -337,11 +337,14 @@ def test_registered_tensor_properties_match_dcp_sources(`

**Change:** Compare the scalar without reshaping and install the Megatron load wrapper in the embedded common-state test.

**Why:** The scalar assertion must preserve shape. Installing the wrapper makes the legacy common-state test exercise its metadata.json-based delegation to original DCP, including the planner=None bootstrap request.

**Without it:** The scalar assertion accepts the obsolete expanded shape. Without the monkeypatch, the existing stock-DCP common-state test still works, but cannot catch the integration hook incorrectly routing a legacy io.BytesIO destination through the native reader.

**How it addresses that:** The direct comparison checks scalar dimensionality. The scoped monkeypatch runs both checkpoint iterations through the real wrapper; their legacy marker selects original DCP and confirms that the hook preserves the existing common-state load.

**Evidence:** Existing test_registered_tensor_properties_match_dcp_sources and test_common_state_is_embedded_and_fresh_for_each_checkpoint.

### `tests/test_debug_semantic_objects.py`

#### MAIN-087 — `@@ -7,8 +7,10 @@ from __future__ import annotations`

**Change:** Import SimpleNamespace and pytest for two new semantic-byte tests.

**Why:** The None-marker fixture needs a lightweight metadata object, and rejection assertions need pytest.

**Without it:** The added tests cannot construct their metadata or report unexpected deserialization without these imports; production behavior is unaffected by this hunk alone.

**How it addresses that:** The imports supply only the dependencies used by the following tests.

**Evidence:** New test_native_raw_archive_bytes_remain_opaque and test_native_none_scalar_requires_zero_payload.

#### MAIN-088 — `@@ -116,3 +118,33 @@ def test_native_server_blob_claim_uses_exact_archive_bytes(tmp_path: Path) -> No`

**Change:** Add regressions for opaque archive-shaped raw bytes and the zero-payload None encoding.

**Why:** Native blob contents may happen to be a torch archive; format interpretation comes from metadata rather than byte sniffing. None has exactly one valid eight-byte representation.

**Without it:** An accidental torch.load on a raw byte leaf, or acceptance of nonzero bytes as None, could pass the older semantic-object tests unnoticed.

**How it addresses that:** The raw test replaces a DCP byte range with archive bytes, makes torch.load fail if called, and checks both returned bytes and trace hash. The None test accepts zero and rejects a nonzero payload.

**Evidence:** Both new tests pass in the Python suite; no deserializer is used for the opaque-byte case.

### `tests/test_megatron_integration.py`

#### MAIN-089 — `@@ -247,6 +247,7 @@ def _load_integration(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, Simp`

**Change:** Give the fake Megatron training package its new async-capability utility, initially returning false.

**Why:** The pinned Megatron validates async FSDP through this utility; the integration now imports and overrides it when installing the native queue.

**Without it:** The fake package omits the imported module and cannot exercise the actual capability transition.

**How it addresses that:** The fixture matches the new import contract and starts from a negative capability so the override is observable.

**Evidence:** test_install_patches_only_native_call_sites; two-GPU async FSDP resume also passes with external NVRx imports blocked.

#### MAIN-090 — `@@ -284,6 +285,7 @@ def _load_integration(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, Simp`

**Change:** Expose the fake training utilities through the fixture result.

**Why:** The installation test must inspect the same utility object the integration patches.

**Without it:** The test has no direct assertion target for the new capability registration; this is a test-observability gap, not an independent production failure.

**How it addresses that:** The fixture returns that exact object, avoiding a second fake or an assertion against a different module.

**Evidence:** The capability assertion in test_install_patches_only_native_call_sites.

#### MAIN-091 — `@@ -295,6 +297,7 @@ def test_install_patches_only_native_call_sites(monkeypatch: pytest.MonkeyPatch)`

**Change:** Assert native installation advertises async-checkpoint support.

**Why:** The new upstream config rejects async FSDP unless this predicate succeeds, even though the native queue already implements the capability.

**Without it:** Removing the production override could leave the existing queue-hook assertions green while real async FSDP is rejected at startup.

**How it addresses that:** The false-to-true assertion ties queue installation to the capability Megatron checks.

**Evidence:** Integration unit test and successful native async resume with external NVRx unavailable.

### `tests/test_megatron_save.py`

#### MAIN-092 — `@@ -55,8 +55,9 @@ def save(monkeypatch: pytest.MonkeyPatch) -> Generator[ModuleType]:`

**Change:** Extend the fake checkpointing module with FSDP preprocessing and the fake run config with its transformer configuration.

**Why:** The pinned preprocessing API receives model.transformer, and parametrized save tests now enter that path.

**Without it:** The FSDP test variant fails because its fake dependencies omit the API and configuration that production Megatron provides.

**How it addresses that:** The no-op fixture supplies the shape of the upstream interface; a later spy verifies the exact arguments.

**Evidence:** Parametrized publication and shared-API tests in test_megatron_save.py.

#### MAIN-093 — `@@ -773,11 +774,13 @@ def test_async_finalize_publishes_inside_its_iteration_span(`

**Change:** Run the durability/publication test for both checkpoint formats and both sync/async saves.

**Why:** TrainState sidecars must be published after durability for fsdp_dtensor as well as torch_dist.

**Without it:** The existing test covers only torch_dist, so moving TrainState capture inside that branch can regress FSDP resume counters undetected.

**How it addresses that:** The format parameter reuses the same ordering assertions for all four cases.

**Evidence:** Existing test_save_publishes_training_state_after_durability, expanded to four combinations.

#### MAIN-094 — `@@ -801,6 +804,7 @@ def test_save_publishes_training_state_after_durability(`

**Change:** Set the fixture checkpoint format from the new test parameter.

**Why:** Parametrization only exercises both production paths when the checkpoint policy selects the requested format.

**Without it:** Both nominal variants still follow the fixture default and leave FSDP publication untested.

**How it addresses that:** The shared test arguments now select the corresponding format before save.

**Evidence:** Four combinations in test_save_publishes_training_state_after_durability.

#### MAIN-095 — `@@ -810,7 +814,7 @@ def test_save_publishes_training_state_after_durability(`

**Change:** Pass a one-element model list to the publication test.

**Why:** FSDP preprocessing receives the first model partition, matching Megatron's save interface.

**Without it:** The newly enabled FSDP test supplies an unsubscriptable object and fails before reaching the durability assertions.

**How it addresses that:** The minimal list fixture represents one partition and preserves the original test purpose.

**Evidence:** Both FSDP publication variants pass.

#### MAIN-096 — `@@ -1013,6 +1017,7 @@ def test_common_state_serialization_uses_each_save_values(`

**Change:** Assert serialized common-state values are bytes before comparing their per-save contents.

**Why:** The common-state compatibility boundary supplies raw bytes to native registration, not an intermediate BytesIO or another object codec.

**Without it:** The freshness assertion alone does not explicitly document or enforce the type handed to the writer.

**How it addresses that:** The added type assertion checks that boundary for every captured save without introducing a separate fixture.

**Evidence:** Existing test_common_state_serialization_uses_each_save_values.

#### MAIN-097 — `@@ -1098,14 +1103,17 @@ def test_state_dict_save_retries_failed_owner_initialization(`

**Change:** Parametrize the shared save-API delegation test by format and supply the one-partition model list.

**Why:** Both formats must retain shared staging/publication behavior, while FSDP additionally preprocesses its DTensors.

**Without it:** The test only proves torch_dist delegation and the old single object cannot be used by FSDP preprocessing.

**How it addresses that:** The same test covers both formats and sync/async variants with the model shape expected by Megatron.

**Evidence:** Expanded test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api.

#### MAIN-098 — `@@ -1116,13 +1124,24 @@ def test_megatron_save_delegates_complete_state_and_publication_to_the_shared_ap`

**Change:** Assert selected-format forwarding; spy on metadata construction and transformer preprocessing; expect the format in the shared save call.

**Why:** The new pin requires the selected format at generation/metadata/staging boundaries and transformer configuration for preprocessing.

**Without it:** Hardcoding torch_dist or passing the argparse Namespace can escape a generic payload assertion, despite producing the wrong state or failing the real FSDP API.

**How it addresses that:** The spies assert exact format/config/model arguments and record preprocessing order while leaving durability behavior under the existing test.

**Evidence:** Exact-argument assertions in the shared save-API test; successful c7601db two-GPU FSDP save/resume.

#### MAIN-099 — `@@ -1133,7 +1152,8 @@ def test_megatron_save_delegates_complete_state_and_publication_to_the_shared_ap`

**Change:** Install the strict metadata and preprocessing spies.

**Why:** The assertions introduced in the previous hunk only execute when the test uses these replacements.

**Without it:** The permissive metadata lambda ignores incorrect arguments and the default preprocessing stub cannot validate transformer selection.

**How it addresses that:** The test patches the two imported call sites with the checked spies.

**Evidence:** Shared save-API test verifies metadata and preprocessing arguments for each format.

#### MAIN-100 — `@@ -1142,8 +1162,8 @@ def test_megatron_save_delegates_complete_state_and_publication_to_the_shared_ap`

**Change:** Check content_metadata only for torch_dist and require preprocessing before staging for fsdp_dtensor.

**Why:** The two formats have different state preparation but share the same publication sequence.

**Without it:** The old unconditional content_metadata assertion rejects the intended FSDP payload and does not check preprocessing order.

**How it addresses that:** The assertions express each format's actual contract, then reuse the common async-finalization assertions.

**Evidence:** Sync and async shared save-API cases for both formats.

#### MAIN-101 — `@@ -1191,9 +1211,10 @@ def test_legacy_save_completes_omitted_runtime_state_after_loader_sidecar(`

**Change:** Accept and assert the default torch_dist format in the legacy save callback spy.

**Why:** The shared save API now always receives the explicit selected format, including the legacy default.

**Without it:** The old spy rejects the added keyword and cannot check that the legacy path retains its expected format.

**How it addresses that:** The callback accepts only the documented extra argument and asserts its exact value.

**Evidence:** Existing test_legacy_save_completes_omitted_runtime_state_after_loader_sidecar.

### `tests/test_registry_tree.py`

#### MAIN-102 — `@@ -106,6 +106,8 @@ def _blob_payload(payload: object, version: int) -> bytes:`

**Change:** Encode version-8 synthetic shard fixtures using the historical version-3 shard layout.

**Why:** Version 8 carries the scalar-kind header but uses the older full shard record; version 9 combines scalar kinds with compact strided records.

**Without it:** The test writer would synthesize a version-8 binary layout different from the reader's actual protocol, making compatibility results misleading.

**How it addresses that:** Only the fixture shard encoder maps version 8 to its real layout; the outer registry still declares version 8.

**Evidence:** Version-parameterized registry parser tests.

#### MAIN-103 — `@@ -436,7 +438,7 @@ def test_script_runs_without_torch_or_numpy(tmp_path: Path) -> None:`

**Change:** Include registry versions 8 and 9 in blob-size/replica-rank coverage.

**Why:** The parser now accepts both scalar-kind metadata versions in addition to existing versions.

**Without it:** The new accepted versions can misalign blob or replica fields without the older-version matrix noticing.

**How it addresses that:** The existing binary-fixture assertions run against both added versions.

**Evidence:** test_metadata_registries_retain_blob_sizes_and_replica_ranks across versions 2 through 9.

#### MAIN-104 — `@@ -487,7 +489,7 @@ def test_metadata_counts_local_membership_without_replica_hints(`

**Change:** Include version 9 in the strided-shard parsing matrix.

**Why:** The current writer emits the compact strided layout under version 9.

**Without it:** The default new layout is absent from the test that detects corruption of following registry entries.

**How it addresses that:** The existing shape/stride cases and following-entry assertions also validate version 9.

**Evidence:** test_strided_shards_preserve_following_registry_entries.

#### MAIN-105 — `@@ -519,7 +521,7 @@ def test_strided_shards_preserve_following_registry_entries(`

**Change:** Include version 9 in compact-shard size coverage.

**Why:** The scalar-kind protocol bump preserves the compact shard record size.

**Without it:** An accidental re-expansion or misparse in the current version is not covered by the old versions alone.

**How it addresses that:** The existing eight-byte-per-shard reduction assertion now applies to version 9 too.

**Evidence:** Existing test_compact_shards_remove_eight_wire_bytes_per_shard.

#### MAIN-106 — `@@ -581,6 +583,6 @@ def test_counted_shards_reject_invalid_stride_count(tmp_path: Path, count: int)`

**Change:** Use version 10 as the unsupported registry-version fixture.

**Why:** Version 8 is now a supported historical layout and version 9 is the current writer format.

**Without it:** The test expects rejection of a valid input and fails for the wrong reason.

**How it addresses that:** The fixture uses the next unsupported version and keeps exact diagnostic matching.

**Evidence:** Existing test_registry_reader_rejects_unknown_metadata_version.

### `tests/test_sharded_tensor_registration.py`

#### MAIN-107 — `@@ -129,10 +129,10 @@ def paused_find_spec(name, *args, **kwargs):`

**Change:** Signal the concurrent scanner test from a string key's conversion instead of an overridden dictionary keys method.

**Why:** The shared C++ accessor iterates dictionary entries directly and converts keys for registry addresses; it need not invoke a Python keys override.

**Without it:** The concurrency fixture waits for a method the scanner does not call and times out instead of exercising simultaneous first use of the type cache.

**How it addresses that:** The string subclass signals at an operation that the actual scanner performs, preserving the controlled overlap.

**Evidence:** Existing subprocess test_concurrent_first_registration_initializes_type_cache.

#### MAIN-108 — `@@ -140,7 +140,7 @@ try:`

**Change:** Use the instrumented string key in the second registration.

**Why:** The concurrency signal introduced above must be attached to an entry visited by the second scanner.

**Without it:** The new signal is unused and the paused first initialization cannot be released.

**How it addresses that:** A normal dictionary with one instrumented key drives the same cold/warm cache assertions without relying on dict-method dispatch.

**Evidence:** Cold and warm registrations complete with exactly one type-cache initialization.

#### MAIN-109 — `@@ -561,7 +561,7 @@ def test_register_state_dict_rebinds_a_complete_nested_state() -> None:`

**Change:** Give the tuple-key optimizer registration test a temporary checkpoint directory.

**Why:** The test now covers save/load in addition to registration and needs an isolated destination.

**Without it:** The following round-trip additions have no path fixture; the production implementation itself is unaffected by this signature change.

**How it addresses that:** Pytest supplies the path used by the new save and load calls.

**Evidence:** Expanded test_register_state_dict_matches_optimizer_tuple_keys.

#### MAIN-110 — `@@ -573,6 +573,21 @@ def test_register_state_dict_matches_optimizer_tuple_keys() -> None:`

**Change:** Save refreshed tuple-key optimizer state, load it twice, then save/load the original values and check the original key object.

**Why:** Load-into must update existing dictionary values while preserving non-string optimizer keys and support repeated restoration/capture.

**Without it:** Registration-only coverage can miss failed write-back, stale restored values or replacement of a tuple/dtype key with a checkpoint string.

**How it addresses that:** The test resets the target before each load, checks the complete value, and asserts key identity across both checkpoint generations.

**Evidence:** Expanded tuple-key optimizer integration test; both rounds and repeated loads pass.

#### MAIN-111 — `@@ -622,12 +637,11 @@ def _float16_optimizer_state(offset: float) -> dict:`

**Change:** Count only tensor bytes in the float16 optimizer snapshot expectation.

**Why:** Parameter indices are individual scalar leaves held in registry metadata; they consume no tensor/blob snapshot allocation.

**Without it:** The old expectation adds two eight-byte snapshot slots that the independent-leaf implementation does not allocate.

**How it addresses that:** The test still asserts the exact tensor size and checks that refresh preserves it.

**Evidence:** Existing test_register_state_dict_accepts_float16_optimizer_master_weights.

#### MAIN-112 — `@@ -688,7 +702,7 @@ def test_register_state_dict_rejects_cyclic_tensor_lists() -> None:`

**Change:** Expect the shared accessor's ValueError diagnostic for a recursive list.

**Why:** The unified walker rejects recursive containers during traversal using the existing container-safety contract.

**Without it:** The test expects an obsolete custom-scanner exception type/message and fails despite correct rejection.

**How it addresses that:** It asserts the actual shared recursive-container error; it does not weaken the rejection requirement.

**Evidence:** Existing test_register_state_dict_rejects_cyclic_tensor_lists.

#### MAIN-113 — `@@ -774,8 +788,8 @@ def test_register_state_dict_includes_all_object_shards(replica_id: int | tuple[`

**Change:** Add empty readonly and writable memoryviews to dynamic-blob registration coverage.

**Why:** Zero-byte views are valid blobs whose buffer pointer can be null.

**Without it:** The string/bytes-only matrix misses null-pointer buffer handling for memoryviews.

**How it addresses that:** Both buffer-access modes run through the same empty-payload registration assertions.

**Evidence:** Expanded test_register_state_dict_accepts_empty_dynamic_blob.

#### MAIN-114 — `@@ -818,7 +832,7 @@ def test_register_load_factory_uses_dotted_checkpoint_key() -> None:`

**Change:** Provide a temporary path for the integer-enum test's new round trip.

**Why:** The test now needs to persist its enum list before checking load-into conversion.

**Without it:** The subsequent save/load code lacks a destination fixture; this signature has no independent production effect.

**How it addresses that:** Pytest supplies an isolated checkpoint directory.

**Evidence:** Expanded test_state_registration_accepts_integer_enum_list.

#### MAIN-115 — `@@ -834,10 +848,17 @@ def test_state_registration_accepts_integer_enum_list() -> None:`

**Change:** Expect enum leaves to occupy no snapshot bytes and save/load them into an existing enum-typed list.

**Why:** Integer enums use scalar registry slots, and the destination value supplies the enum class during restoration.

**Without it:** The old test incorrectly counts scalar snapshot bytes and proves neither restoration nor enum identity semantics.

**How it addresses that:** The checkpoint round trip loads different enum values into the target and compares the resulting sequence with the declared members.

**Evidence:** Expanded integer-enum test passes with native asynchronous save.

#### MAIN-116 — `@@ -894,7 +915,7 @@ def test_save_roundtrips_sharded_rng_state_with_changing_serialized_size(tmp_pat`

**Change:** Register both aliases of the normalized sharded-tensor key from the initial pass.

**Why:** Dictionary keys stay fixed after registration; repeated normalized checkpoint addresses may still refer to one shard.

**Without it:** The refresh adds the direct alias only on the second pass, testing an unsupported structure change instead of normalized-key deduplication.

**How it addresses that:** The initial and refreshed dictionary structures match while the existing single-allocation assertion still checks alias handling.

**Evidence:** Existing test_register_state_dict_accepts_repeated_normalized_paths.

#### MAIN-117 — `@@ -916,7 +937,7 @@ def test_register_state_dict_accepts_repeated_normalized_paths() -> None:`

**Change:** Rename the changed-key test to state the fixed dictionary-key contract.

**Why:** The unified scanner validates dictionary structure after registration instead of silently ignoring new paths.

**Without it:** The old name promises behavior the user explicitly ruled out and contradicts the assertions in the next hunk.

**How it addresses that:** The name now describes the error being tested; this rename alone changes no runtime behavior.

**Evidence:** Changed-key parameter matrix in test_register_state_dict_rejects_changed_dictionary_keys.

#### MAIN-118 — `@@ -924,39 +945,51 @@ def test_register_state_dict_ignores_unselected_paths(fresh: dict) -> None:`

**Change:** Reject extra/missing dictionary keys and omitted scalar/blob leaves; accept and round-trip an empty tensor.

**Why:** Registered structure is fixed, so omissions cannot silently reuse stale values. Empty tensors are valid typed tensor leaves with zero data bytes.

**Without it:** The previous tests require stale-value retention and rejection of a valid empty tensor, contradicting the agreed registry/load-into model.

**How it addresses that:** The tests wait for deferred key-validation errors, verify normal successive saves before omission, and save/load an empty tensor while asserting destination identity.

**Evidence:** Changed-key/missing-path/omitted-value tests and test_register_state_dict_accepts_empty_tensor pass.

### `tests/test_snapshot_planning.py`

#### MAIN-119 — `@@ -271,7 +271,13 @@ def test_capture_updates_normalized_dotted_paths(tmp_path: Path) -> None:`

**Change:** Keep the blob and tensor entries present when testing an illegal scalar-type change.

**Why:** The fixed-key check runs before leaf update; the scalar-type test must preserve dictionary structure to reach its intended error.

**Without it:** The test drops registered keys and fails with a dictionary-key error before checking the changed scalar type.

**How it addresses that:** The full registered shape is retained while only the scalar changes from integer to float.

**Evidence:** Existing test_capture_updates_normalized_dotted_paths retains exact changed-scalar-type matching.

#### MAIN-120 — `@@ -322,12 +328,10 @@ def test_capture_refreshes_only_selected_values_using_checkpoint_keys(tmp_path:`

**Change:** Keep all registered keys on non-owner ranks and replace their unselected values with deliberately wrong-shaped/larger payloads.

**Why:** Fixed dictionary structure applies on every rank, while tensor/blob capture still follows daemon-selected checkpoint ownership.

**Without it:** Deleting non-owned keys violates structure validation and no longer isolates the property that unselected data must not be captured.

**How it addresses that:** The fixture retains the keys but changes non-owned data, so successful output equality still proves selected-owner capture.

**Evidence:** Existing test_capture_refreshes_only_selected_values_using_checkpoint_keys; tensor/object content and full file coverage assertions pass.

## Changes on top of my/dtensor

### `debug.py`

#### MY-001 — `@@ -34,7 +34,7 @@ from torch.distributed.checkpoint.metadata import MetadataIndex`

**Change:** Extend the existing primitive scalar format table with the eight-byte None encoding.

**Why:** None now uses the native Unknown/null primitive, including None-only leaves that were previously encoded through the removed object codec.

**Without it:** The metadata validator rejects the writer's none tag as unsupported before diagnostics can inspect a valid checkpoint.

**How it addresses that:** Register none alongside the supported scalar types using the unsigned eight-byte representation whose valid payload is checked below.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_none_scalar_requires_zero_payload verifies the valid None encoding and rejects a nonzero payload. Native scalar round trips and both FSDP resume modes pass in the final validation.

#### MY-002 — `@@ -46,7 +46,7 @@ def scalar_storage_type(metadata: object) -> str | None:`

**Change:** Include None in decode_scalar's return type.

**Why:** The decoder below now returns Python None for the explicit none scalar tag, so its public annotation must describe that behavior.

**Without it:** There is no independent runtime failure from this annotation alone; retaining the old annotation misstates the function contract and causes static typing consumers to assume a non-null result.

**How it addresses that:** Update only the return union, matching the added encoding without introducing an object reconstruction class or schema.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_none_scalar_requires_zero_payload verifies the valid None encoding and rejects a nonzero payload. Native scalar round trips and both FSDP resume modes pass in the final validation. The behavioral test validates the return value; the annotation change is a static contract correction.

#### MY-003 — `@@ -58,6 +58,10 @@ def decode_scalar(metadata: object, data: bytes) -> bool | int | float:`

**Change:** Decode a zero-payload none scalar as None and reject nonzero encodings.

**Why:** None is a primitive leaf, and its zero payload is an invariant rather than an arbitrary integer value.

**Without it:** With only the table addition the decoder returns integer zero for a saved None, so semantic comparison loses the Python value/type. Accepting nonzero None payloads would also hide malformed metadata/data.

**How it addresses that:** Handle the declared none kind explicitly, require zero, and return None.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_none_scalar_requires_zero_payload verifies the valid None encoding and rejects a nonzero payload. Native scalar round trips and both FSDP resume modes pass in the final validation.

#### MY-004 — `@@ -264,53 +268,6 @@ def _is_plain_dcp(checkpoint_dir: Path, state_dict_metadata: dict) -> bool:`

**Change:** Delete target-free native common-state reconstruction and the recursive scalar-location lookup.

**Why:** Native checkpoints now restore into supplied dictionaries; they no longer persist a reconstruction schema or expose checkpoint.read_common_state. Diagnostic inspection needs only flat stored leaves, not a second object/tree reconstruction algorithm.

**Without it:** Keeping the old schema path calls an API removed from the binding when its legacy marker branch is encountered and retains a recursive object walker with no role in current load-into behavior. There is no separate current-format runtime failure from deleting unreachable schema-only helpers.

**How it addresses that:** Remove both helpers so inspection can use the direct metadata/extent pass below, with native scalars already addressed by FQN and blobs retained as bytes.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque writes valid torch archive bytes into a native byte leaf, makes torch.load fail if called, and checks both common-state reading and tracing succeed without deserialization. Current-format FSDP semantic comparison passes in model/fsdp-comparison/results.json. Removal of the obsolete API dependency and recursive walker is verified by code inspection, not a claim of compatibility with schema-prototype checkpoints.

#### MY-005 — `@@ -321,45 +278,8 @@ def _read_checkpoint_entry(reader: FileSystemReader, metadata: object, key: str)`

**Change:** Remove duplicate common-bundle and archive-versus-scalar merge helpers; narrow the common-state reader contract to known archives and flat native leaves.

**Why:** Current native checkpoints store one representation for each scalar and rely on load destinations for identity. They do not need to reconstruct archived enum/NumPy scalar identity and reconcile it against a second scalar copy during diagnostic inspection.

**Without it:** The old helper decodes bytes-valued members of the known bundle as serialized objects, so user byte values can be interpreted or rejected. Retaining scalar reconciliation also maintains an unnecessary second object traversal after native schema reconstruction is removed.

**How it addresses that:** Move only the needed explicit-bundle handling into the one metadata loop, stop member-byte deserialization, and remove duplicated reconstruction/merge machinery. This is simplification plus enforcement of the raw-byte contract, not a claim that every removed helper independently failed a model run.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque writes valid torch archive bytes into a native byte leaf, makes torch.load fail if called, and checks both common-state reading and tracing succeed without deserialization. tests/test_debug_semantic_objects.py::test_semantic_object_compare_ignores_archive_encoding protects known legacy archive semantics. tests/test_dcp_load.py::test_common_state_is_embedded_and_fresh_for_each_checkpoint installs this load wrapper and reads two real metadata.json-marked legacy bundles with planner=None. The native torch_dist fresh/resume control matched 275 training values, 199 tensor chunks, 53 decoded blob objects, and all six TrainState fields (model/torchdist-control-results.json).

#### MY-006 — `@@ -367,37 +287,23 @@ def load_common_state_dict(checkpoint_dir: Path | str) -> dict:`

**Change:** Replace schema-marker probing and DCP object reconstruction with one metadata-driven read loop for scalar, explicit common bundle, and raw native bytes.

**Why:** The simplified native format contains no Python reconstruction schema. Arbitrary raw bytes must stay opaque, while legacy common_state/shard_0_1 remains an explicitly recognized archive.

**Without it:** The old plain-DCP path asks DCP to unpickle every byte entry and the schema path depends on deleted checkpoint.read_common_state. Both violate the supplied-destination/native-byte design; ordinary raw payloads can fail object decoding.

**How it addresses that:** Read only the stored extents, decode scalar tags, unpack only named legacy bundles with duplicate-key checks, and expose every other plain-native byte entry unchanged.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque writes valid torch archive bytes into a native byte leaf, makes torch.load fail if called, and checks both common-state reading and tracing succeed without deserialization. tests/test_dcp_load.py::test_common_state_is_embedded_and_fresh_for_each_checkpoint installs this load wrapper and reads two real metadata.json-marked legacy bundles with planner=None. The native torch_dist fresh/resume control matched 275 training values, 199 tensor chunks, 53 decoded blob objects, and all six TrainState fields (model/torchdist-control-results.json). tests/test_debug_semantic_objects.py::test_native_none_scalar_requires_zero_payload verifies the valid None encoding and rejects a nonzero payload. Native scalar round trips and both FSDP resume modes pass in the final validation.

#### MY-007 — `@@ -543,13 +449,13 @@ def distcp_trace(  # noqa: C901, PLR0912, PLR0915`

**Change:** Schedule plain native byte entries for diagnostic reads with a distinct raw kind rather than skipping them as reconstructed objects.

**Why:** With schema/common-object reconstruction removed, native blobs still need exact byte integrity coverage. Their payloads have no archive contract.

**Without it:** The old plain_dcp skip drops those stored leaves from byte-level server verification. Treating them as the existing bytes kind instead would send them through torch.load.

**How it addresses that:** Skip only explicitly recognized common-state archives, classify native leaves as raw, and pass the representation to the existing read worker.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque writes valid torch archive bytes into a native byte leaf, makes torch.load fail if called, and checks both common-state reading and tracing succeed without deserialization. tests/test_debug_semantic_objects.py::test_native_server_blob_claim_uses_exact_archive_bytes protects the surrounding server hash path; raw native opacity is asserted by the dedicated regression.

#### MY-008 — `@@ -581,12 +487,12 @@ def distcp_trace(  # noqa: C901, PLR0912, PLR0915`

**Change:** Handle raw diagnostic reads in the byte hashing branch while restricting deserialization to archive-kind reads.

**Why:** A valid torch-save ZIP signature inside native bytes does not make that leaf an object archive. Raw storage should be compared byte-for-byte.

**Without it:** The earlier else branch invokes _load_bytes_storage_value for every non-scalar byte read. Adding the raw read kind without this worker change would still deserialize it.

**How it addresses that:** Include raw in the hashing branch and use an explicit bytes-kind condition for archive decoding; raw payloads end after their exact digest is recorded.

**Evidence:** tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque writes valid torch archive bytes into a native byte leaf, makes torch.load fail if called, and checks both common-state reading and tracing succeed without deserialization.

### `megatron/integration.py`

#### MY-009 — `@@ -65,6 +65,7 @@ def _install_async_queue_bindings() -> None:`

**Change:** Import Megatron training.utils in the existing native async installation function.

**Why:** The new c7601db configuration guard looks up its capability predicate in that module, so the native adapter must patch that actual lookup location.

**Without it:** The following assignment cannot resolve training_utils if this import is omitted. Importing or advertising a capability in another module would not affect the actual guard.

**How it addresses that:** Add the one module import beside the existing initializer/training imports; no new strategy or queue abstraction is added.

**Evidence:** tests/test_megatron_integration.py::test_install_patches_only_native_call_sites checks the capability changes from false to true with native installation. The real async FSDP resume from step 25 to 50 also passed with external NVRx imports blocked before Megatron import on both ranks (model/fsdp-comparison/noexternal.json).

#### MY-010 — `@@ -73,6 +74,7 @@ def _install_async_queue_bindings() -> None:`

**Change:** Register native async capability after installing the native worker initializer and queue finalization callback.

**Why:** The new Megatron guard equates capability with an optional external NVRx API. Native fulfills the capability through its replacement queue, so async fsdp_dtensor must be allowed to reach that queue.

**Without it:** Without the predicate registration, async FSDP fails c7601db's configuration assertion in an environment without the external package even though native async save is usable.

**How it addresses that:** Override only the native-installed process's predicate at the existing adapter boundary; the same function already installs the actual implementation that satisfies it.

**Evidence:** tests/test_megatron_integration.py::test_install_patches_only_native_call_sites checks the capability changes from false to true with native installation. The real async FSDP resume from step 25 to 50 also passed with external NVRx imports blocked before Megatron import on both ranks (model/fsdp-comparison/noexternal.json). The product predicate caller is c7601db megatron/training/config/training_config.py:858, :872-880.

### `megatron/load.py`

#### MY-011 — `@@ -6,9 +6,12 @@`

**Change:** Import Namespace, SimpleNamespace, and deepcopy for isolated typed load destinations.

**Why:** The load-into adapter must preserve Namespace identity/structure without filling the live runtime arguments object directly.

**Without it:** The new destination-type checks and copy operations would raise NameError without these imports; reusing live objects instead allows saved load/output arguments to overwrite the running invocation.

**How it addresses that:** Use standard-library types and copying already familiar to Megatron rather than adding new template or schema classes.

**Evidence:** The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json). Template isolation is a static consequence of using deepcopy; there is no standalone unit assertion for all Namespace fields. The real model resumes exercise the resulting bootstrap path.

#### MY-012 — `@@ -40,26 +43,23 @@ def _wrap_load(function: Callable[..., Any]) -> Callable[..., Any]:`

**Change:** Route every metadata.json-marked legacy checkpoint to the original DCP loader regardless of planner type; clone and normalize args templates; use the StateTree instance load API instead of the removed module reconstruction API.

**Why:** Format is established by the checkpoint representation, not whether the planner is custom. Native loading requires a typed destination but must preserve the caller's runtime Namespace. The binding now follows the requested describe/read/restore local-registry model.

**Without it:** The previous custom-planner-only fallback lets planner=None legacy bootstrap enter the raw loader with a BytesIO common-state destination, which the raw restore path does not support. Aliasing the bootstrap template mutates live args (including args.load), while an unvalidated CLI template lacks derived dtype/sequence identity. Keeping checkpoint.load_checkpoint calls an API removed during the C++ simplification.

**How it addresses that:** Move the explicit legacy-format check before planner handling, deep-copy both bootstrap and populated Namespace destinations, validate only an unvalidated FSDP copy, and create a local StateTree whose load_checkpoint reads/restores requested leaves. Rank/world queries are local; the planner contributes only its partial-load policy.

**Evidence:** tests/test_dcp_load.py::test_common_state_is_embedded_and_fresh_for_each_checkpoint installs this load wrapper and reads two real metadata.json-marked legacy bundles with planner=None. The native torch_dist fresh/resume control matched 275 training values, 199 tensor chunks, 53 decoded blob objects, and all six TrainState fields (model/torchdist-control-results.json). The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json). The template normalization/aliasing consequences are static analysis; the fixture regression directly tests planner=None legacy routing, and full models exercise native bootstrap. No generic reconstruction from missing architecture fields is promised.

### `megatron/save.py`

#### MY-013 — `@@ -155,7 +155,7 @@ def save_state_dict_checkpoint(  # noqa: PLR0913, PLR0917`

**Change:** Store the existing TorchDist common archive as bytes instead of wrapping it in memoryview.

**Why:** The unified scanner now treats ordinary Python bytes as opaque blobs. The former wrapper was used to bypass the removed generic object codec, so it no longer expresses a required distinction.

**Without it:** There is no demonstrated runtime failure from a memoryview here; retaining it is an obsolete type-routing workaround and makes this legacy archive look like a special scanner mode.

**How it addresses that:** Pass the torch.save buffer's ordinary immutable bytes directly, preserving the archive content and legacy key while removing the redundant wrapper.

**Evidence:** tests/test_megatron_save.py::test_common_state_serialization_uses_each_save_values and test_state_dict_api_roundtrips_complete_async_snapshots exercise the common bundle. tests/test_dcp_load.py::test_common_state_is_embedded_and_fresh_for_each_checkpoint installs this load wrapper and reads two real metadata.json-marked legacy bundles with planner=None. The native torch_dist fresh/resume control matched 275 training values, 199 tensor chunks, 53 decoded blob objects, and all six TrainState fields (model/torchdist-control-results.json).

#### MY-014 — `@@ -236,9 +236,10 @@ def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR09`

**Change:** Retain the run config in a local variable before projecting its checkpoint policy.

**Why:** Pinned Megatron's FSDP preprocessing takes config.model.transformer, so the same run config used for checkpoint policy is also needed later in the save.

**Without it:** The subsequent transformer-config access has no config local without this change. Fetching the config again would work but duplicate the access; this hunk is the minimal supporting data-flow adjustment.

**How it addresses that:** Read the config once and reuse config.checkpoint for the unchanged policy projection and config.model.transformer for preprocessing.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. The helper's concrete config reads are at c7601db megatron/training/checkpointing.py:2044-2073.

#### MY-015 — `@@ -260,7 +261,7 @@ def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR09`

**Change:** Replace the hardcoded torch_dist argument to _build_sharded_state_dict_metadata with the selected checkpoint format.

**Why:** The new pin selects distributed optimizer sharding metadata from this argument; fsdp_dtensor must advertise its actual optimizer representation.

**Without it:** A FSDP save receives the TorchDist dp_reshardable/fully_reshardable optimizer metadata branch, which then feeds model/optimizer state generation. Correcting only the outer writer format is insufficient.

**How it addresses that:** Pass the existing format selector so the upstream helper emits distrib_optim_sharding_type=fsdp_dtensor when applicable.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. Upstream c7601db megatron/training/checkpointing.py:738-751 shows the distinct metadata branches. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json).

#### MY-016 — `@@ -289,16 +290,17 @@ def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR09`

**Change:** Pass the selected format to generate_state_dict, pass config.model.transformer to FSDP preprocessing, and capture rank-zero TrainState outside the TorchDist-only metadata branch.

**Why:** These are three concrete c7601db contracts: state generation selects format-specific model/optimizer paths; preprocessing reads the typed activation/MoE configuration; resume reads training progress from sidecars for either format.

**Without it:** The prior hardcoded generation argument constructs the wrong representation. The prior argparse argument does not provide the new helper's activation_func contract. The prior elif rank==0 skips FSDP TrainState capture, so its existing finalizer cannot publish train_state.pt/latest_train_state.pt and resume can use stale legacy args counters.

**How it addresses that:** Carry the chosen format through generation, supply the upstream transformer configuration, and separate rank-zero TrainState capture from the TorchDist-only content_metadata insertion. Reuse the existing sidecar publication after durability rather than introducing a second publication path.

**Evidence:** tests/test_megatron_save.py::test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api covers both checkpoint formats and both sync/async modes; it asserts the selected-format arguments, transformer-config identity, preprocessing, content metadata, submission, and publication order. tests/test_megatron_save.py::test_save_publishes_training_state_after_durability checks both formats/modes and both sidecars. The two-GPU, eight-expert FSDP fresh run and independent synchronous/asynchronous resumes from step 25 matched 1,100 training values, 768 model/optimizer chunks, RNG state, and six TrainState fields at steps 50/75 (model/fsdp-comparison/results.json). Real checkpoint 25 records 200 consumed samples and resumed step 75 records 600.

### `scripts/registry_tree.py`

#### MY-017 — `@@ -302,6 +302,8 @@ def _ndim(ndim: int) -> int:`

**Change:** The registry inspector renders Unknown-type, zero-payload primitive leaves as None with no intrinsic scalar width.

**Why:** The unified scanner now represents None with the existing Primitives64Bit null/Unknown value instead of a Python serialization blob. Diagnostics must display that defined leaf meaning.

**Without it:** No checkpoint runtime failure occurs if the inspector stays unchanged; such leaves are merely displayed as unknown hexadecimal primitives, obscuring expected None values during review.

**How it addresses that:** The special case requires both zero type bits and zero payload, preserving the existing diagnostic fallback for other unknown bit patterns. The disk record still occupies eight bytes; the displayed width is its semantic primitive width.

**Evidence:** Passing native cases “registry serialization retains scalar values types and replicas”; “checkpoint scalars occupy eight typed bytes beside opaque blobs”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json. The None representation is covered natively; this change has no dedicated inspector-None regression case.

### `src/benchmark/ckpttest.cpp`

#### MY-018 — `@@ -1144,13 +1144,14 @@ static std::string SerializedStateRegistry(StateTree const& tree)`

**Change:** The scalar registry roundtrip fixture grows from seven cases to eight by including StateNode::Scalar(nullptr).

**Why:** None uses the existing Unknown/zero primitive representation and must survive exact registry serialization, cloning and replica-set preservation just like bool or signed zero.

**Without it:** This is a regression test addition, so removing it does not alter runtime. It drops the explicit check that an Unknown scalar value is preserved rather than scrubbed or rejected.

**How it addresses that:** The new value goes through the same type/value/replica and cloned-tree assertions as the boundary numeric values; no special test-side repair is used.

**Evidence:** Passing native cases “registry serialization retains scalar values types and replicas”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MY-019 — `@@ -1193,6 +1194,7 @@ TEST_CASE("checkpoint scalars occupy eight typed bytes beside opaque blobs", "[d`

**Change:** The exact scalar-file fixture registers a g_none leaf owned by rank 0.

**Why:** The revised scan/load contract keeps None as an independent primitive leaf, so the real writer must accept it alongside ints, bool, float and an opaque blob.

**Without it:** Deleting the fixture leaf does not directly break production; it removes direct writer coverage for the formerly rejected Unknown primitive.

**How it addresses that:** The subsequent exact byte-count and metadata assertions exercise the real null-scalar encoding with the other independently addressed leaves.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MY-020 — `@@ -1201,8 +1203,8 @@ TEST_CASE("checkpoint scalars occupy eight typed bytes beside opaque blobs", "[d`

**Change:** The scalar-file expected size and comparison array increase from 48 to exactly 56 bytes.

**Why:** The added None leaf contributes exactly one eight-byte raw record, with no torch.save framing or reconstruction schema.

**Without it:** The prior 48-byte assertion fails on the intended 56-byte file; a looser minimum-size check would conceal extra serialized overhead or a missing/null record.

**How it addresses that:** The zero-initialized expected array retains every prior exact byte and requires eight final zero bytes for None.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MY-021 — `@@ -1210,11 +1212,12 @@ TEST_CASE("checkpoint scalars occupy eight typed bytes beside opaque blobs", "[d`

**Change:** The scalar-file test now requires no metadata.json marker for native leaves and expects the new g_none metadata tag to be none.

**Why:** Native independent raw leaves use their C++ reader, whereas the torch_dist marker selects a loader expecting the legacy common-state bundle. None also needs its distinct primitive wire category despite an all-zero payload.

**Without it:** The previous positive marker assertion encodes the wrong routing rule and would send raw scalar data through a torch.load-oriented path. Without the added expected tag, writing an untyped zero blob can pass the byte equality test.

**How it addresses that:** The test independently checks marker absence, all primitive metadata tags, absence of a scalar tag on the raw blob, and exact eight-byte storage lengths.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MY-022 — `@@ -1224,9 +1227,11 @@ TEST_CASE("checkpoint scalars occupy eight typed bytes beside opaque blobs", "[d`

**Change:** The format-marker fixture replaces the private native-schema sentinel with the real legacy common_state/shard_0_1 FQN, requires marker creation for that tree, then rewrites native metadata and requires marker removal.

**Why:** The new load-into design has no per-rank schema blob. The format distinction is the actual pre-existing common-state bundle, and directory reuse must not preserve a stale torch_dist marker.

**Without it:** The former fake-schema fixture tests a format discriminator that no longer exists; it would neither guard the legacy bundle route nor catch stale metadata.json files on a later native write.

**How it addresses that:** One directory is written as native, legacy and native again so both sides of the routing rule and marker cleanup are exercised without a synthetic schema convention.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MY-023 — `@@ -1364,7 +1369,7 @@ TEST_CASE("shared scalar values and growing local blobs survive saves", "[server`

**Change:** The two-daemon scalar/blob save test expects native metadata without metadata.json.

**Why:** Its tree consists of independent tensor, scalar and raw blob leaves, with no common_state/shard_0_1 bundle; the format marker must reflect that actual layout.

**Without it:** The old assertion fails after the corrected writer behavior and would otherwise require mislabeling a native checkpoint as torch_dist. The saved-value assertions themselves do not change.

**How it addresses that:** Marker absence is checked for both repeated checkpoints while the existing independent reader checks continue to verify changing scalar values and growing peer-owned blobs.

**Evidence:** Passing native cases “shared scalar values and growing local blobs survive saves”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MY-024 — `@@ -4979,6 +4984,9 @@ TEST_CASE("distcp reader assembles local ranges across writer files", "[distcp][`

**Change:** The cross-writer reader fixture saves an additional rank-0 None scalar named nothing.

**Why:** Native loading must decode the all-zero None representation into a primitive node even when the pre-existing C++ test request slot is an untyped DynamicSizeBlob. The saved primitive tag, not the placeholder variant, identifies None.

**Without it:** This test fixture addition has no direct production effect. Without it the reader’s new none branch could be absent or reject Unknown values while the numeric and blob cases still pass.

**How it addresses that:** The saved leaf uses the same WriteRankShard/WriteMetadata path as the existing step, UINT64_MAX and Boolean leaves, then participates in the explicit destination/load assertions.

**Evidence:** Passing native cases “distcp reader assembles local ranges across writer files”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MY-025 — `@@ -5001,8 +5009,13 @@ TEST_CASE("distcp reader assembles local ranges across writer files", "[distcp][`

**Change:** The reader test explicitly creates destination leaves for step, maximum, enabled, nothing and payload before ReadCheckpoint; the tensor assignment is only realigned.

**Why:** The reader now fills a local registry created by scanning the caller’s destination rather than adding every byte entry discovered in metadata. The fixture must request the values it checks.

**Without it:** With only the weight request, a correct requested-tree reader leaves those scalar/blob keys absent and the subsequent lookups fail. The old fixture unintentionally depended on read-all tree reconstruction.

**How it addresses that:** Numeric placeholders deliberately differ from the saved types/values (including signed zero placeholder for UINT64_MAX), while raw slots request None and the peer-owned blob. This verifies metadata primitive decoding and fill-existing behavior without introducing unrequested keys.

**Evidence:** Passing native cases “distcp reader assembles local ranges across writer files”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MY-026 — `@@ -5021,6 +5034,7 @@ TEST_CASE("distcp reader assembles local ranges across writer files", "[distcp][`

**Change:** The reader test requires the loaded nothing node to have Primitives64Bit::Type::Unknown().

**Why:** An eight-byte zero blob or uint64 zero is numerically indistinguishable from None’s payload but semantically different for the binding’s restoration pass.

**Without it:** Removing the assertion has no direct runtime consequence; it would allow loss of the None category to escape this reader test.

**How it addresses that:** The assertion checks the loaded node variant/type after the disk roundtrip, so success requires the none tag to produce the intended primitive representation.

**Evidence:** Passing native cases “distcp reader assembles local ranges across writer files”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

### `src/checkpoint/distcp.cpp`

#### MY-027 — `@@ -938,6 +938,7 @@ static std::string_view ScalarTypeName(StateNode::Scalar const& scalar)`

**Change:** ScalarTypeName maps the existing Unknown primitive category to the disk tag none.

**Why:** The scanner represents supported Python None using Primitives64Bit(nullptr); it is a defined null leaf rather than an unsupported numeric type.

**Without it:** WriteMetadata throws “distcp: unsupported scalar type” for a registered None even if the shard bytes were otherwise written successfully.

**How it addresses that:** The explicit tag lets the reader distinguish null from integer zero or an opaque zero-filled blob while preserving failure for genuinely unsupported categories.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; “distcp reader assembles local ranges across writer files”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MY-028 — `@@ -1033,10 +1034,7 @@ static std::array<char, sizeof(uint64_t)> EncodeScalar(StateNode::Scalar const&`

**Change:** EncodeScalar accepts the Unknown primitive category and leaves its initialized uint64 payload at zero; other unsupported categories still throw.

**Why:** A registered None has no numeric conversion but still occupies one independent eight-byte scalar record under the agreed format.

**Without it:** WriteRankShard throws “distcp: unsupported scalar type” for None before it can emit the checkpoint. Allowing every unknown category indiscriminately would hide unsupported encodings.

**How it addresses that:** Only the defined Unknown null type bypasses the error, yielding eight zero bytes whose none metadata tag establishes its meaning.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

#### MY-029 — `@@ -1288,22 +1286,9 @@ void WriteMetadata(std::filesystem::path const&                     ckptDir,`

**Change:** Format-marker selection uses the actual common_state/shard_0_1 node instead of scanning root blob names for a private __nvrx_native_state_rank_<n>__ schema convention.

**Why:** The simplified implementation has no native reconstruction-schema blob. Native independent leaves and the existing torch_dist common-state bundle remain distinct formats, and the caller can route them through the marker.

**Without it:** With the schema removed, the old code labels every native checkpoint torch_dist. Conversely, omitting the marker for a legacy io.BytesIO common-state bundle sends it through the raw native loader. Directory reuse also needs to remove an obsolete marker.

**How it addresses that:** A legacy bundle creates the existing JSON marker, and its absence removes that marker and returns after .metadata. This directly matches the existing legacy payload rather than adding a new native mode or per-rank schema.

**Evidence:** Passing native cases “checkpoint scalars occupy eight typed bytes beside opaque blobs”; “shared scalar values and growing local blobs survive saves”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json. The legacy fresh/save/resume control passes in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/model/torchdist-control-results.json.

#### MY-030 — `@@ -1906,26 +1891,6 @@ static ByteStorage ReadTensorArchive(ByteStorage const& bytes, Tensor::DimRange`

**Change:** The helper that split saved dotted names and created missing Dict/leaf nodes is deleted.

**Why:** The caller’s scanned destination already supplies the exact registered addresses and containers. The reader now fills those existing nodes rather than treating checkpoint keys as instructions to build a new object tree.

**Without it:** Keeping an unused helper has no observed runtime failure, but preserves redundant schema/reconstruction behavior and invites later reintroduction of unrequested keys or conflicting dotted-path structures.

**How it addresses that:** ReadCheckpoint works directly with node references from localRegistry.WalkNodes, so no path splitting, node addition or overlapping-address reconstruction helper remains necessary.

**Evidence:** Passing native cases “distcp reader assembles local ranges across writer files”; “distcp reader rejects missing tensors and truncated payloads”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json. The destination entries added in that fixture make the fill-existing requirement explicit.

#### MY-031 — `@@ -2013,70 +1978,70 @@ std::vector<ByteStorage> ReadCheckpoint(std::filesystem::path const& ckptDir, St`

**Change:** ReadCheckpoint stops reading all byte definitions followed by copied tensor requests and instead traverses existing non-Dict destination nodes once, looks up each FQN, handles strict/partial missing values uniformly, fills raw/scalar nodes directly (including none), and obtains each tensor request from the node being filled.

**Why:** The load-into model supplies local structure, requested leaves and typed destinations before reading; unrequested checkpoint entries should not be materialized. This also removes duplicate traversal/reconstruction and makes missing-key behavior consistent between tensors and non-tensors.

**Without it:** The old read-all loop creates checkpoint-only keys and reads unused peer blobs, and its separate request loop only applies missing-key policy to tensors. It cannot decode the new none tag. The removed temporary tensor-request list is necessary only when the reader mutates/extends the tree.

**How it addresses that:** A missing strict request raises a value- or tensor-specific error; a partial omission becomes Invalid so restoration leaves the original Python slot unchanged. Existing byte entries are read from their indexed writer file, and exactly eight tagged bytes reconstruct signed, unsigned, float, validated bool or zero None; untagged bytes remain opaque with ownership retained in buffers. Tensor metadata requires an existing DTensor request, validates full shape, and retains the established chunk assembly path. Filling the current node avoids synthesizing a second tree and allows saved UINT64_MAX to replace a signed-zero placeholder without inferring numeric category from that placeholder.

**Evidence:** Passing native cases “distcp reader assembles local ranges across writer files”; “distcp reader rejects missing tensors and truncated payloads”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json. Full FSDP resume validation passes in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/model/fsdp-comparison/results.json.

#### MY-032 — `@@ -2132,8 +2097,8 @@ std::vector<ByteStorage> ReadCheckpoint(std::filesystem::path const& ckptDir, St`

**Change:** The fully assembled DTensor is moved into the current traversed node, and the reader closes the localRegistry.WalkNodes callback instead of a separate request loop.

**Why:** The tree scan has already identified the exact tensor destination and no longer creates nodes from saved names. The same tree is restored into Python on the next binding pass.

**Without it:** The removed LoadedNode helper cannot be called, and preserving that assignment would either fail to compile or require retaining the unwanted reconstruction machinery.

**How it addresses that:** Direct node replacement preserves handles/addresses and completes the single requested-leaf traversal; returned buffers continue to own loaded shard data.

**Evidence:** Passing native cases “distcp reader assembles local ranges across writer files”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/native-results.json.

### `src/checkpoint/distcp.h`

#### MY-033 — `@@ -12,7 +12,6 @@`

**Change:** The public writer comment no longer mentions an empty Blob-map parameter.

**Why:** WriteRankShard accepts a registry and storage, not an independently supplied Blob map; raw/scalar payload selection is derived from that registry.

**Without it:** No runtime failure results from leaving the sentence, but it documents an argument and ownership input the API does not expose.

**How it addresses that:** Removing only that inaccurate sentence keeps the remaining shard-file contract and all function declarations unchanged relative to my/dtensor.

**Evidence:** Declaration/call-site inspection in src/checkpoint/distcp.h and src/checkpoint/distcp.cpp; no behavioral test is required for this comment-only cleanup.

### `src/python/binding.h`

#### MY-034 — `@@ -16,15 +16,6 @@`

**Change:** Remove the tuple-wide homogeneous-type helper.

**Why:** The shared walker now visits list/tuple elements as individual leaves. Its dispatch no longer needs to decide that an entire sequence is a string or numeric blob.

**Without it:** No standalone runtime failure: leaving the unused template would only retain dead code for the removed sequence-blob implementation.

**How it addresses that:** Deleting the unused helper reduces the public binding header and avoids maintaining an obsolete second sequence classification rule.

**Evidence:** src/python/bindings.cpp: RegisterStateDictRecr recursively visits each sequence index. tests/test_sharded_tensor_registration.py: test_state_registration_accepts_integer_enum_list and test_register_state_dict_matches_nested_optimizer_bucket_lists.

#### MY-035 — `@@ -73,18 +64,13 @@ class PyStateDictAccessor`

**Change:** Declare the dtype inverse mapping, metadata-only Torch load registration, and sharded-wrapper type predicate; remove the old externally declared dictionary walker and its obsolete sequence-helper comment.

**Why:** The common walker needs narrowly scoped Torch hooks: identify wrappers whose own checkpoint key is authoritative, describe a requested tensor without capturing its payload, and reconstruct a dtype from its stored ID. The walker itself now depends on the private accessor operation and stays in bindings.cpp.

**Without it:** Static consequence: the new cross-file calls have no declarations and do not compile. Keeping the old walker declaration advertises an interface with no matching implementation. Removing the comment has no runtime consequence.

**How it addresses that:** The header exports only the required Torch-specific helpers while the save/load traversal remains one private implementation. Existing sharded tensor/object registration hooks remain available.

**Evidence:** src/python/torch_bindings.cpp: IsTorchShardedState, TryRegisterTorchLoadStateDict, TorchDtypeObject. tests/test_sharded_tensor_registration.py: test_nested_shards_use_absolute_checkpoint_keys and test_register_load_factory_uses_dotted_checkpoint_key. Artifact test: test_torch_dtype_generator_device_and_empty_tensor_identity in the native-leaf-contracts directory.

### `src/python/bindings.cpp`

#### MY-036 — `@@ -1,6 +1,7 @@`

**Change:** Include the native distcp reader declaration in the Python extension implementation.

**Why:** The load entry point now calls checkpoint::distcp::ReadCheckpoint directly to fill the requested StateTree before restoring Python values.

**Without it:** Static consequence: reverting this include alone leaves the new native reader call undeclared and prevents compilation.

**How it addresses that:** The existing distcp interface supplies the reader and its returned payload owners; no extra Python serialization layer is introduced.

**Evidence:** src/python/bindings.cpp: LoadPythonCheckpoint calls ReadCheckpoint. src/benchmark/ckpttest.cpp: "distcp reader assembles local ranges across writer files" and "distcp reader rejects missing tensors and truncated payloads".

#### MY-037 — `@@ -12,12 +13,24 @@`

**Change:** Add direct standard-library dependencies, a byte-buffer alias, a dictionary-key signature alias, and the private Python-type lookup declaration.

**Why:** The shared accessor stores copied blob bytes, checks fixed container keys, copies memoryview data, and resolves supported Python types in one place.

**Without it:** Static consequence: removing these definitions while retaining their uses prevents compilation. The aliases themselves do not change checkpoint semantics.

**How it addresses that:** The declarations make the actual buffer ownership and map/set-based structure checks explicit rather than relying on transitive includes or duplicate type lists.

**Evidence:** src/python/bindings.cpp: RegisterBlob, RecordContainer, FinishRegistration, StatePythonTypes, and the memoryview CaptureState branch. tests/test_sharded_tensor_registration.py: test_register_state_dict_rejects_changed_dictionary_keys and test_register_state_dict_accepts_empty_dynamic_blob.

#### MY-038 — `@@ -75,7 +88,7 @@ struct PythonStateTree`

**Change:** Initialize the accessor with its supported Python module/type table.

**Why:** The same accessor operations need to recognize Namespace, Enum, NumPy values, tensors, dtype, Generator, and device consistently during capture, request description, and restoration.

**Without it:** Static consequence: the added operations would query an empty type dictionary and fail type lookup; this is initialization for those operations, not a second registration mode.

**How it addresses that:** Each accessor obtains its Python type table while the caller holds the GIL, and the table lives with that accessor across its traversal.

**Evidence:** src/python/bindings.cpp: StatePythonTypes and Accessor CaptureState/DescribeState/RestoreState. Artifact tests: test_nested_containers_and_non_string_keys, test_enum_and_numpy_scalar_types, and test_torch_dtype_generator_device_and_empty_tensor_identity.

#### MY-039 — `@@ -87,9 +100,22 @@ struct PythonStateTree`

**Change:** Extend the existing accessor with capture/describe/restore leaf operations, container/path validation, retained raw-blob registration, per-scan type/key/path tables, and the explicit partial-load flag.

**Why:** The user-requested flow has one traversal over the supplied dictionary for save and load. Different leaf operations let that traversal capture current values, describe requested tensor ranges, or fill the original Python objects. Key/path sets enforce the fixed registration structure and unambiguous leaf addresses.

**Without it:** Static consequence: the new walker has no leaf operations or structural bookkeeping without these declarations. A separate load-side object model would otherwise duplicate traversal; missing partial policy would not distinguish requested absent leaves from errors.

**How it addresses that:** The accessor owns the small operation-specific state while retaining the existing StateTree registration methods. Partial load only permits requested missing leaves to retain their caller-supplied value; it does not relax malformed-data validation.

**Evidence:** src/python/bindings.cpp: the same ScanStateDictionary dispatches to CaptureState, DescribeState, and RestoreState. tests/test_sharded_tensor_registration.py: test_register_state_dict_rejects_changed_dictionary_keys, test_register_state_dict_rejects_cyclic_tensor_lists. Artifact tests: test_missing_strict_and_partial_load and test_nested_containers_and_non_string_keys.

#### MY-040 — `@@ -134,6 +160,11 @@ struct PythonStateTree`

**Change:** Record whether Python state has been registered and reject a first registration after registry synchronization.

**Why:** Finalizing an empty model state is useful for load. It must not later accept a first save registration against an already fixed, empty registry, where every incoming leaf would be absent from the capture plan.

**Without it:** Static consequence: without this guard, first registration after finalization can be silently filtered to no registered leaves. This is an invariant check; no separately reproduced late-registration failure is claimed.

**How it addresses that:** The guard rejects that ordering with a concrete error, and the registration flag lets finalization skip scanning a dictionary that was never supplied.

**Evidence:** src/python/bindings.cpp: RegisterStateDict checks _localRegistry.IsFinalized; Scan returns immediately when !_registered. Artifact native-leaf-contracts tests construct load-capable roots and exercise actual save/load. tests/test_sharded_tensor_registration.py: test_state_registration_runs_asynchronously covers the preserved asynchronous registration contract.

#### MY-041 — `@@ -198,7 +229,13 @@ struct PythonStateTree`

**Change:** Store the registration/key-signature state on PythonStateTree and declare the common leaf-operation member-pointer type and dictionary scan.

**Why:** The signature must survive between initial registration and later saves so changed keys can be rejected. A single operation signature allows save capture and both load passes to use the existing accessor and one walker.

**Without it:** Static consequence: container validation would have no prior signature, and operation-based traversal declarations would be missing. These are local bookkeeping fields, not a new checkpoint format or user-facing mode.

**How it addresses that:** The model owns the persistent registration signature; each scan supplies one of the three accessor leaf operations.

**Evidence:** src/python/bindings.cpp: RecordContainer compares _dictionaryKeys after finalization and FinishRegistration returns the new signature. tests/test_sharded_tensor_registration.py: test_register_state_dict_rejects_changed_dictionary_keys and test_save_rejects_omitted_registered_value.

#### MY-042 — `@@ -240,6 +277,11 @@ StateNode* PythonStateTree::Accessor::RegisterStateByFQN(std::string_view fqn, S`

**Change:** Route dotted child names through the existing fully-qualified-path registration method.

**Why:** The unified walker supplies full addresses from the root. Existing Torch dtype/Generator helpers call RegisterState with that address, while tensor helpers already register by FQN; both must create the same parent/leaf structure.

**Without it:** Static consequence: a dotted dtype or Generator name can become one literal child, disagreeing with the nested tree addressed by later FQN lookup. No model-specific failure is fabricated for this isolated hunk.

**How it addresses that:** The parent prefix is combined with the supplied name once and then normalized by RegisterStateByFQN; ordinary non-dotted children keep the existing code path.

**Evidence:** src/python/torch_bindings.cpp: TryRegisterTorchStateDict registers dtype and Generator through RegisterState. tests/test_snapshot_planning.py: test_capture_updates_normalized_dotted_paths. Artifact test: test_torch_dtype_generator_device_and_empty_tensor_identity; nested-address behavior is additionally covered by test_nested_containers_and_non_string_keys.

#### MY-043 — `@@ -255,7 +297,6 @@ StateNode* PythonStateTree::Accessor::RegisterState(StateNode::Handle parent, st`

**Change:** Remove an unused local test for FixedSizeBlob during shard refresh.

**Why:** The variable has no reads and does not participate in the retained metadata checks or RefreshTensorShard call.

**Without it:** No runtime failure: retaining it only leaves dead code and may trigger an unused-variable diagnostic under strict builds.

**How it addresses that:** Delete the dead assignment while preserving the entire shard-refresh operation and validation.

**Evidence:** src/python/bindings.cpp: the following shard loop still refreshes or adds each shard. tests/test_sharded_tensor_registration.py: test_register_state_dict_repoints_sharded_tensor_data and test_register_state_dict_refreshes_sharded_tensor_factory_outputs.

#### MY-044 — `@@ -345,10 +386,11 @@ void PythonStateTree::ReleasePythonObjects_()`

**Change:** Have Scan acquire the GIL once, run the shared capture traversal, store its verified container signature, and skip scans before any state dictionary is registered.

**Why:** The model still builds the StateTree on first registration and refreshes its selected values later. The new traversal performs Python reference/type operations throughout, and fixed dictionary keys must be checked after every refresh.

**Without it:** Static consequence: calling the removed walker would not compile; omitting the GIL violates the Python API contract; omitting signature finalization fails to detect removed containers. The early return permits load-only roots with no saved dictionary.

**How it addresses that:** The scan creates the existing accessor, selects CaptureState on the common walker, and records FinishRegistration rather than introducing a second save registration API.

**Evidence:** tests/test_sharded_tensor_registration.py: test_register_state_dict_is_the_only_state_registration_method, test_register_state_dict_refreshes_when_the_same_dictionary_is_reused, test_register_state_dict_rejects_changed_dictionary_keys, test_register_state_dict_rejects_missing_registered_path. tests/test_snapshot_planning.py: test_capture_refreshes_only_selected_values_using_checkpoint_keys.

#### MY-045 — `@@ -359,356 +401,359 @@ void PythonStateTree::SaveCheckpoint(cipc::SnapshotId iteration, std::filesystem`

**Change:** Replace the save-only tuple/list/RNG/blob codecs and heterogeneous dispatch with one accessor-based recursive walker and native load-into. The leaf codecs store bool/int64/uint64/float64/None independently; store UTF-8 strings, bytes, memoryviews, primitive NumPy arrays, and device names as raw dynamic blobs; and reuse the Torch tensor/dtype/Generator handlers. Add capture, request-description, and restoration implementations plus the concrete LoadPythonCheckpoint and reference-safe registration wrapper.

**Why:** The supplied destination dictionary provides Python container and object identity, so load does not need a serialized object schema or torch.save object envelope. One walker preserves dict/Namespace keys and list/tuple indices across save and both load passes. Capture must retain copied payloads until snapshot completion, refresh variable-length blobs, normalize Enum/NumPy scalars, avoid leaf-path overlap, and enforce the agreed fixed container keys. Tensor requests need global/local geometry without capturing their current contents. Restore must update existing tensor/array/Generator objects and replace immutable Python values as the traversal returns.

**Without it:** Static consequences of retaining the removed implementation: there is no functioning native dictionary load; None is skipped; heterogeneous nested tuples/lists cannot be represented by the homogeneous sequence codecs; sequence and RNG byte layouts do not supply the independently addressable leaves used by the new native reader; unsigned values above INT64_MAX cannot use its signed-only scalar conversion; the wide-character string codec does not match the raw UTF-8 restore contract. The old visited-container set also suppresses repeated aliases rather than rejecting only active recursion. Slice-specific save encoding is removed; the current supported load-into contract rejects unsupported value types instead of silently persisting an unimplemented restoration representation. Omitting new ownership storage would leave native handles pointing into destroyed temporary byte buffers. Omitting the second traversal would leave destination scalars unchanged after a successful file read.

**How it addresses that:** The common RegisterStateDictRecr uses CaptureState, DescribeState, or RestoreState as a member-pointer operation. It checks active recursion/depth, traverses dicts and namespaces in place, updates lists in place, and rebuilds tuples/namedtuples only when an immutable child changes. Non-sharded leaves reserve unique normalized addresses; sharded wrappers keep their existing authoritative checkpoint keys. Capture makes stable byte copies through RetainBlobData and represents zero-sized tensors as empty blobs. Describe builds a rank-local request tree with tensor geometry or non-tensor placeholders. Load waits for queued work, releases the GIL for ReadCheckpoint, keeps its returned ByteStorage owners alive, then restores through the same walker. Tensor bytes are copied into the original destination, preserving dtype conversion through copy_; arrays use destination dtype/shape, Generators use set_state, raw archive-looking bytes stay opaque, and Enum/NumPy scalar classes come from the destination. Missing leaves error unless explicit partial loading or an out-of-mesh DTensor makes the leaf inapplicable. No collectives or generic pickle decoding are introduced in this binding. Mapping assignments reuse the original Python key objects, preserving integer and tuple dictionary keys; only the registry address uses their string form. Namespace classes and mutable container identities are retained. Primitive descriptor types, including None versus numeric scalars, remain fixed after registration; updated values and dynamic blob lengths refresh on each capture. Enum and NumPy scalar classes are reconstructed from the caller’s prototype rather than persisted type hints.

**Evidence:** Committed tests: tests/test_sharded_tensor_registration.py::test_register_state_dict_matches_optimizer_tuple_keys, test_register_state_dict_accepts_factory_shards_inside_nested_lists, test_register_state_dict_accepts_mixed_nested_optimizer_shards, test_state_registration_accepts_integer_enum_list, test_register_state_dict_rejects_cyclic_tensor_lists, test_register_state_dict_accepts_empty_dynamic_blob, test_register_state_dict_refreshes_dynamic_blob_size, test_register_state_dict_rejects_changed_dictionary_keys, test_register_state_dict_accepts_empty_tensor, test_save_releases_retained_python_objects, and test_nested_shards_use_absolute_checkpoint_keys. tests/test_debug_semantic_objects.py::test_native_raw_archive_bytes_remain_opaque. The artifact-only native-leaf-contracts/test_leaf_contracts.py additionally has test_exact_primitive_and_raw_blob_roundtrip, test_nested_containers_and_non_string_keys, test_enum_and_numpy_scalar_types, test_numpy_array_dtype_shape_and_identity, test_torch_dtype_generator_device_and_empty_tensor_identity, test_tensor_load_converts_file_dtype_into_destination, test_missing_strict_and_partial_load, test_truncated_payload_raises, and test_changed_scalar_type_rejected. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

#### MY-046 — `@@ -724,9 +769,6 @@ static void SaveAsync(PythonStateTree& self, int iteration, std::filesystem::pat`

**Change:** Remove the empty LoadPythonCheckpoint stub after adding its concrete implementation above.

**Why:** The base exposes a stub that returns without reading or filling anything. This branch implements the requested scan/read/restore flow once in the same translation unit.

**Without it:** Static consequence: retaining both definitions produces a redefinition error. Keeping only the old stub would report apparent success while leaving every requested destination value unchanged.

**How it addresses that:** The single concrete implementation performs the actual native read and second traversal; the Python binding refers to it directly.

**Evidence:** src/python/bindings.cpp: concrete LoadPythonCheckpoint above RegisterStateDict. Artifact native-leaf-contracts tests perform actual saves and inspect restored values. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

#### MY-047 — `@@ -737,7 +779,6 @@ NB_MODULE(checkpoint, m)    // NOLINT`

**Change:** Remove one blank line between module helper registration and the model_state class binding.

**Why:** This is incidental whitespace within the edited module-registration block.

**Without it:** No runtime, build, ownership, or checkpoint-format consequence. This hunk is cosmetic and is not required for functionality.

**How it addresses that:** The whitespace change has no functional fix; it merely follows the surrounding formatting.

**Evidence:** Exact diff inspection: the hunk removes only an empty line. No test can attribute functional behavior to this deletion.

#### MY-048 — `@@ -827,14 +868,5 @@ NB_MODULE(checkpoint, m)    // NOLINT`

**Change:** Replace the load binding lambda that releases the GIL around the entire loader with a direct binding to the concrete implementation; remove the redundant trailing semicolon.

**Why:** The implemented loader traverses and updates Python objects before and after I/O, so it needs the GIL during those phases. It already releases the GIL internally around asynchronous waiting and ReadCheckpoint.

**Without it:** Static consequence: keeping the whole-call GIL release executes Python type checks, attribute lookups, reference operations, and dictionary updates without the GIL. The extra semicolon has no runtime effect.

**How it addresses that:** The direct binding enters with the normal GIL contract and delegates the narrowly scoped releases to LoadPythonCheckpoint. The three named, required arguments retain the intended API.

**Evidence:** src/python/bindings.cpp: LoadPythonCheckpoint has explicit gil_scoped_release blocks only around WaitForAsyncCalls and ReadCheckpoint. Artifact tests: test_nested_containers_and_non_string_keys and test_torch_dtype_generator_device_and_empty_tensor_identity. The final validation report /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation-final.json records two-GPU, eight-expert FSDP fresh steps 1–75 and independent sync/async resumes from 25: 1,100 training values, 768 model/optimizer tensor chunks, 2,744 scalar leaves, RNG state, and all six TrainState fields match at steps 50/75.

### `src/python/distcp_shim.cpp`

#### MY-049 — `@@ -92,37 +92,7 @@ static std::vector<std::pair<std::string, std::vector<char>>> ParseObjects(nb::l`

**Change:** The test-only shim removes the unused AddScalars Python-to-primitive converter and the extra scalars argument from WriteRankShardImpl.

**Why:** Scalar writer/reader coverage now exercises the production StateTree/binding path and native tests directly. No repository caller uses this additional shim argument, which otherwise duplicates bool/int/float classification without covering None.

**Without it:** Keeping it has no observed runtime failure. It retains an unused alternate scalar-construction API and conversion logic, increasing the review surface without testing the real scanner.

**How it addresses that:** The shim returns to constructing tensor/blob fixtures only, preserving all existing tensor/archive and object test callers. Production independent scalar saving remains in WriteRankShard and the registration binding.

**Evidence:** Passing Python cases “test_per_tensor_torch_load_roundtrip”; “test_single_tensor_archive_is_byte_identical_to_torch_save”; “test_dcp_load_roundtrip”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json. The removed shim converter has no call site; native scalar tests cover the real implementation.

#### MY-050 — `@@ -156,7 +126,6 @@ static nb::list WriteRankShardImpl(std::string const& outDir,`

**Change:** WriteRankShardImpl no longer calls the removed AddScalars helper after building its fixture StateTree.

**Why:** The shim’s callers provide tensor entries and optional opaque objects, not a separate scalar dictionary; scalar tests construct production registry nodes directly.

**Without it:** There is no behavior loss for existing callers. Leaving the call after the argument/helper removal would fail compilation; retaining the entire unused path would only add complexity.

**How it addresses that:** The fixture proceeds directly to its existing DTensor/blob construction, with no extra scalar registration surface.

**Evidence:** Passing Python cases “test_per_tensor_torch_load_roundtrip”; “test_dcp_load_roundtrip”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json.

#### MY-051 — `@@ -246,7 +215,7 @@ static Tensor::DimRange ParseSharddim(nb::sequence const& sd)`

**Change:** The test-only WriteMetadataImpl signature drops the unused scalar-dictionary parameter.

**Why:** All metadata shim callers build tensor/blob reference checkpoints, while scalar format checks are in native production-path tests. There is no need for another Python scalar classification boundary.

**Without it:** Removing the parameter causes no runtime failure for the checked callers because none supply it; retaining it preserves an unneeded test API introduced by the previous draft.

**How it addresses that:** The signature matches its actual tensor/object inputs and the corresponding nanobind declaration.

**Evidence:** Passing Python cases “test_smoke_single_float32_tensor_dcp_load”; “test_multi_tensor_mixed_dtype_dcp_load”; “test_dcp_load_roundtrip”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json.

#### MY-052 — `@@ -256,7 +225,6 @@ static void WriteMetadataImpl(std::string const& outDir, nb::list const& tensors`

**Change:** WriteMetadataImpl no longer populates its fixture tree through AddScalars.

**Why:** The unused converter and its scalar argument are removed together; ordinary tensor/blob metadata parity tests do not depend on them.

**Without it:** No current test loses a scalar input, and production behavior does not change. Retaining this call after removing the converter/argument would make the shim fail to build.

**How it addresses that:** The tree is populated solely by the existing tensor and object fixtures before the single WriteMetadata call.

**Evidence:** Passing Python cases “test_multi_tensor_mixed_dtype_dcp_load”; “test_dcp_load_roundtrip”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json.

#### MY-053 — `@@ -345,7 +313,6 @@ NB_MODULE(_distcp_shim, m)    // NOLINT`

**Change:** The shim’s write_rank_shard binding no longer advertises an optional scalars keyword dictionary.

**Why:** The underlying test helper no longer has that unused parameter, and the production API owns scalar registration rather than this verification shim.

**Without it:** Existing repository callers are unchanged. Leaving the binding descriptor would mismatch the C++ function signature; keeping both parameter and converter would retain unnecessary test-only API.

**How it addresses that:** The remaining binding arguments exactly describe existing entries and optional opaque objects; the removed keyword is not part of the supported production checkpoint interface.

**Evidence:** Passing Python cases “test_per_tensor_torch_load_roundtrip”; “test_single_tensor_archive_is_byte_identical_to_torch_save”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json.

#### MY-054 — `@@ -355,7 +322,6 @@ NB_MODULE(_distcp_shim, m)    // NOLINT`

**Change:** The shim’s write_metadata binding also drops the optional scalars keyword dictionary.

**Why:** Its C++ test helper accepts only tensor and object fixtures after the unused scalar construction path is removed.

**Without it:** There is no observed runtime failure from the former unused keyword. Leaving its descriptor after the signature cleanup breaks binding arity consistency; supported fixture callers need no changes.

**How it addresses that:** The nanobind declaration now matches the simplified helper and leaves all native scalar implementation/tests independent of this shim.

**Evidence:** Passing Python cases “test_smoke_single_float32_tensor_dcp_load”; “test_multi_tensor_mixed_dtype_dcp_load”; “test_dcp_load_roundtrip”; recorded in /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/units-c760/results.xml and/or /home/coder/workspace/build/nvrx-dtensor-rebase-20261210/validation/integration-c760-results.json.

### `src/state.h`

#### MY-055 — `@@ -673,6 +673,7 @@ template <> struct fmt::formatter<StateNode::Variant> : fmt::formatter<std::stri`

**Change:** Format the native Unknown scalar sentinel as null before numeric casts.

**Why:** The native primitive constructor already represents Python None using the Unknown type and zero payload; registry diagnostics must print that valid scalar rather than try to convert it to bool.

**Without it:** Static consequence: formatting a None-valued registry node falls through the numeric categories and reaches Cast<bool>(), which throws Unsupported Cast for Unknown.

**How it addresses that:** The explicit sentinel branch emits node:scalar null and leaves numeric/Boolean diagnostics unchanged.

**Evidence:** src/state.h: fmt::formatter<StateNode::Variant>. src/benchmark/ckpttest.cpp: "registry serialization retains scalar values types and replicas" includes None. tests/test_debug_semantic_objects.py: test_native_none_scalar_requires_zero_payload. The throwing formatter fallback is established by source inspection, not a separately claimed test failure.

### `src/stateserdes.h`

#### MY-056 — `@@ -298,7 +298,8 @@ struct StateSerDes`

**Change:** Print a None-valued scalar as null in the StateTree text serializer.

**Why:** The registry’s diagnostic text representation must handle the same valid Unknown sentinel as its formatter and binary serialization.

**Without it:** Static consequence: a None-valued node falls through the existing numeric checks to Cast<bool>() and throws instead of producing the text dump.

**How it addresses that:** The explicit first branch prints the sentinel without attempting a numeric conversion; other categories keep their existing rendering.

**Evidence:** src/stateserdes.h: DebugDumpLocalStateTreeKVP scalar branch. src/benchmark/ckpttest.cpp: "registry serialization retains scalar values types and replicas" and "checkpoint scalars occupy eight typed bytes beside opaque blobs" include None. The text-dump fallback consequence is from source inspection; no independent failing text-dump test is claimed.

### `tests/test_dcp_load.py`

#### MY-057 — `@@ -328,7 +328,7 @@ def test_registered_tensor_properties_match_dcp_sources(`

**Change:** Use a zero-dimensional destination for the saved scalar tensor.

**Why:** A scalar tensor retains shape () in the native registry and DCP metadata.

**Without it:** The test requests shape (1,) and compares a reshaped value, concealing the shape contract instead of testing the saved scalar.

**How it addresses that:** The destination now has the same rank as the source, so the existing metadata and load assertions exercise a genuine scalar round trip.

**Evidence:** Existing test_registered_tensor_properties_match_dcp_sources; native and Python validation suites.

#### MY-058 — `@@ -337,11 +337,14 @@ def test_registered_tensor_properties_match_dcp_sources(`

**Change:** Compare the scalar without reshaping and install the Megatron load wrapper in the embedded common-state test.

**Why:** The scalar assertion must preserve shape. Installing the wrapper makes the legacy common-state test exercise its metadata.json-based delegation to original DCP, including the planner=None bootstrap request.

**Without it:** The scalar assertion accepts the obsolete expanded shape. Without the monkeypatch, the existing stock-DCP common-state test still works, but cannot catch the integration hook incorrectly routing a legacy io.BytesIO destination through the native reader.

**How it addresses that:** The direct comparison checks scalar dimensionality. The scoped monkeypatch runs both checkpoint iterations through the real wrapper; their legacy marker selects original DCP and confirms that the hook preserves the existing common-state load.

**Evidence:** Existing test_registered_tensor_properties_match_dcp_sources and test_common_state_is_embedded_and_fresh_for_each_checkpoint.

### `tests/test_debug_semantic_objects.py`

#### MY-059 — `@@ -7,8 +7,10 @@ from __future__ import annotations`

**Change:** Import SimpleNamespace and pytest for two new semantic-byte tests.

**Why:** The None-marker fixture needs a lightweight metadata object, and rejection assertions need pytest.

**Without it:** The added tests cannot construct their metadata or report unexpected deserialization without these imports; production behavior is unaffected by this hunk alone.

**How it addresses that:** The imports supply only the dependencies used by the following tests.

**Evidence:** New test_native_raw_archive_bytes_remain_opaque and test_native_none_scalar_requires_zero_payload.

#### MY-060 — `@@ -116,3 +118,33 @@ def test_native_server_blob_claim_uses_exact_archive_bytes(tmp_path: Path) -> No`

**Change:** Add regressions for opaque archive-shaped raw bytes and the zero-payload None encoding.

**Why:** Native blob contents may happen to be a torch archive; format interpretation comes from metadata rather than byte sniffing. None has exactly one valid eight-byte representation.

**Without it:** An accidental torch.load on a raw byte leaf, or acceptance of nonzero bytes as None, could pass the older semantic-object tests unnoticed.

**How it addresses that:** The raw test replaces a DCP byte range with archive bytes, makes torch.load fail if called, and checks both returned bytes and trace hash. The None test accepts zero and rejects a nonzero payload.

**Evidence:** Both new tests pass in the Python suite; no deserializer is used for the opaque-byte case.

### `tests/test_megatron_integration.py`

#### MY-061 — `@@ -247,6 +247,7 @@ def _load_integration(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, Simp`

**Change:** Give the fake Megatron training package its new async-capability utility, initially returning false.

**Why:** The pinned Megatron validates async FSDP through this utility; the integration now imports and overrides it when installing the native queue.

**Without it:** The fake package omits the imported module and cannot exercise the actual capability transition.

**How it addresses that:** The fixture matches the new import contract and starts from a negative capability so the override is observable.

**Evidence:** test_install_patches_only_native_call_sites; two-GPU async FSDP resume also passes with external NVRx imports blocked.

#### MY-062 — `@@ -284,6 +285,7 @@ def _load_integration(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, Simp`

**Change:** Expose the fake training utilities through the fixture result.

**Why:** The installation test must inspect the same utility object the integration patches.

**Without it:** The test has no direct assertion target for the new capability registration; this is a test-observability gap, not an independent production failure.

**How it addresses that:** The fixture returns that exact object, avoiding a second fake or an assertion against a different module.

**Evidence:** The capability assertion in test_install_patches_only_native_call_sites.

#### MY-063 — `@@ -295,6 +297,7 @@ def test_install_patches_only_native_call_sites(monkeypatch: pytest.MonkeyPatch)`

**Change:** Assert native installation advertises async-checkpoint support.

**Why:** The new upstream config rejects async FSDP unless this predicate succeeds, even though the native queue already implements the capability.

**Without it:** Removing the production override could leave the existing queue-hook assertions green while real async FSDP is rejected at startup.

**How it addresses that:** The false-to-true assertion ties queue installation to the capability Megatron checks.

**Evidence:** Integration unit test and successful native async resume with external NVRx unavailable.

### `tests/test_megatron_save.py`

#### MY-064 — `@@ -55,8 +55,9 @@ def save(monkeypatch: pytest.MonkeyPatch) -> Generator[ModuleType]:`

**Change:** Extend the fake checkpointing module with FSDP preprocessing and the fake run config with its transformer configuration.

**Why:** The pinned preprocessing API receives model.transformer, and parametrized save tests now enter that path.

**Without it:** The FSDP test variant fails because its fake dependencies omit the API and configuration that production Megatron provides.

**How it addresses that:** The no-op fixture supplies the shape of the upstream interface; a later spy verifies the exact arguments.

**Evidence:** Parametrized publication and shared-API tests in test_megatron_save.py.

#### MY-065 — `@@ -773,11 +774,13 @@ def test_async_finalize_publishes_inside_its_iteration_span(`

**Change:** Run the durability/publication test for both checkpoint formats and both sync/async saves.

**Why:** TrainState sidecars must be published after durability for fsdp_dtensor as well as torch_dist.

**Without it:** The existing test covers only torch_dist, so moving TrainState capture inside that branch can regress FSDP resume counters undetected.

**How it addresses that:** The format parameter reuses the same ordering assertions for all four cases.

**Evidence:** Existing test_save_publishes_training_state_after_durability, expanded to four combinations.

#### MY-066 — `@@ -801,6 +804,7 @@ def test_save_publishes_training_state_after_durability(`

**Change:** Set the fixture checkpoint format from the new test parameter.

**Why:** Parametrization only exercises both production paths when the checkpoint policy selects the requested format.

**Without it:** Both nominal variants still follow the fixture default and leave FSDP publication untested.

**How it addresses that:** The shared test arguments now select the corresponding format before save.

**Evidence:** Four combinations in test_save_publishes_training_state_after_durability.

#### MY-067 — `@@ -810,7 +814,7 @@ def test_save_publishes_training_state_after_durability(`

**Change:** Pass a one-element model list to the publication test.

**Why:** FSDP preprocessing receives the first model partition, matching Megatron's save interface.

**Without it:** The newly enabled FSDP test supplies an unsubscriptable object and fails before reaching the durability assertions.

**How it addresses that:** The minimal list fixture represents one partition and preserves the original test purpose.

**Evidence:** Both FSDP publication variants pass.

#### MY-068 — `@@ -1013,6 +1017,7 @@ def test_common_state_serialization_uses_each_save_values(`

**Change:** Assert serialized common-state values are bytes before comparing their per-save contents.

**Why:** The common-state compatibility boundary supplies raw bytes to native registration, not an intermediate BytesIO or another object codec.

**Without it:** The freshness assertion alone does not explicitly document or enforce the type handed to the writer.

**How it addresses that:** The added type assertion checks that boundary for every captured save without introducing a separate fixture.

**Evidence:** Existing test_common_state_serialization_uses_each_save_values.

#### MY-069 — `@@ -1098,14 +1103,17 @@ def test_state_dict_save_retries_failed_owner_initialization(`

**Change:** Parametrize the shared save-API delegation test by format and supply the one-partition model list.

**Why:** Both formats must retain shared staging/publication behavior, while FSDP additionally preprocesses its DTensors.

**Without it:** The test only proves torch_dist delegation and the old single object cannot be used by FSDP preprocessing.

**How it addresses that:** The same test covers both formats and sync/async variants with the model shape expected by Megatron.

**Evidence:** Expanded test_megatron_save_delegates_complete_state_and_publication_to_the_shared_api.

#### MY-070 — `@@ -1116,13 +1124,24 @@ def test_megatron_save_delegates_complete_state_and_publication_to_the_shared_ap`

**Change:** Assert selected-format forwarding; spy on metadata construction and transformer preprocessing; expect the format in the shared save call.

**Why:** The new pin requires the selected format at generation/metadata/staging boundaries and transformer configuration for preprocessing.

**Without it:** Hardcoding torch_dist or passing the argparse Namespace can escape a generic payload assertion, despite producing the wrong state or failing the real FSDP API.

**How it addresses that:** The spies assert exact format/config/model arguments and record preprocessing order while leaving durability behavior under the existing test.

**Evidence:** Exact-argument assertions in the shared save-API test; successful c7601db two-GPU FSDP save/resume.

#### MY-071 — `@@ -1133,7 +1152,8 @@ def test_megatron_save_delegates_complete_state_and_publication_to_the_shared_ap`

**Change:** Install the strict metadata and preprocessing spies.

**Why:** The assertions introduced in the previous hunk only execute when the test uses these replacements.

**Without it:** The permissive metadata lambda ignores incorrect arguments and the default preprocessing stub cannot validate transformer selection.

**How it addresses that:** The test patches the two imported call sites with the checked spies.

**Evidence:** Shared save-API test verifies metadata and preprocessing arguments for each format.

#### MY-072 — `@@ -1142,8 +1162,8 @@ def test_megatron_save_delegates_complete_state_and_publication_to_the_shared_ap`

**Change:** Check content_metadata only for torch_dist and require preprocessing before staging for fsdp_dtensor.

**Why:** The two formats have different state preparation but share the same publication sequence.

**Without it:** The old unconditional content_metadata assertion rejects the intended FSDP payload and does not check preprocessing order.

**How it addresses that:** The assertions express each format's actual contract, then reuse the common async-finalization assertions.

**Evidence:** Sync and async shared save-API cases for both formats.

#### MY-073 — `@@ -1191,9 +1211,10 @@ def test_legacy_save_completes_omitted_runtime_state_after_loader_sidecar(`

**Change:** Accept and assert the default torch_dist format in the legacy save callback spy.

**Why:** The shared save API now always receives the explicit selected format, including the legacy default.

**Without it:** The old spy rejects the added keyword and cannot check that the legacy path retains its expected format.

**How it addresses that:** The callback accepts only the documented extra argument and asserts its exact value.

**Evidence:** Existing test_legacy_save_completes_omitted_runtime_state_after_loader_sidecar.

### `tests/test_registry_tree.py`

#### MY-074 — `@@ -106,6 +106,8 @@ def _blob_payload(payload: object, version: int) -> bytes:`

**Change:** Encode version-8 synthetic shard fixtures using the historical version-3 shard layout.

**Why:** Version 8 carries the scalar-kind header but uses the older full shard record; version 9 combines scalar kinds with compact strided records.

**Without it:** The test writer would synthesize a version-8 binary layout different from the reader's actual protocol, making compatibility results misleading.

**How it addresses that:** Only the fixture shard encoder maps version 8 to its real layout; the outer registry still declares version 8.

**Evidence:** Version-parameterized registry parser tests.

#### MY-075 — `@@ -436,7 +438,7 @@ def test_script_runs_without_torch_or_numpy(tmp_path: Path) -> None:`

**Change:** Include registry versions 8 and 9 in blob-size/replica-rank coverage.

**Why:** The parser now accepts both scalar-kind metadata versions in addition to existing versions.

**Without it:** The new accepted versions can misalign blob or replica fields without the older-version matrix noticing.

**How it addresses that:** The existing binary-fixture assertions run against both added versions.

**Evidence:** test_metadata_registries_retain_blob_sizes_and_replica_ranks across versions 2 through 9.

#### MY-076 — `@@ -487,7 +489,7 @@ def test_metadata_counts_local_membership_without_replica_hints(`

**Change:** Include version 9 in the strided-shard parsing matrix.

**Why:** The current writer emits the compact strided layout under version 9.

**Without it:** The default new layout is absent from the test that detects corruption of following registry entries.

**How it addresses that:** The existing shape/stride cases and following-entry assertions also validate version 9.

**Evidence:** test_strided_shards_preserve_following_registry_entries.

#### MY-077 — `@@ -519,7 +521,7 @@ def test_strided_shards_preserve_following_registry_entries(`

**Change:** Include version 9 in compact-shard size coverage.

**Why:** The scalar-kind protocol bump preserves the compact shard record size.

**Without it:** An accidental re-expansion or misparse in the current version is not covered by the old versions alone.

**How it addresses that:** The existing eight-byte-per-shard reduction assertion now applies to version 9 too.

**Evidence:** Existing test_compact_shards_remove_eight_wire_bytes_per_shard.

#### MY-078 — `@@ -581,6 +583,6 @@ def test_counted_shards_reject_invalid_stride_count(tmp_path: Path, count: int)`

**Change:** Use version 10 as the unsupported registry-version fixture.

**Why:** Version 8 is now a supported historical layout and version 9 is the current writer format.

**Without it:** The test expects rejection of a valid input and fails for the wrong reason.

**How it addresses that:** The fixture uses the next unsupported version and keeps exact diagnostic matching.

**Evidence:** Existing test_registry_reader_rejects_unknown_metadata_version.

### `tests/test_sharded_tensor_registration.py`

#### MY-079 — `@@ -129,10 +129,10 @@ def paused_find_spec(name, *args, **kwargs):`

**Change:** Signal the concurrent scanner test from a string key's conversion instead of an overridden dictionary keys method.

**Why:** The shared C++ accessor iterates dictionary entries directly and converts keys for registry addresses; it need not invoke a Python keys override.

**Without it:** The concurrency fixture waits for a method the scanner does not call and times out instead of exercising simultaneous first use of the type cache.

**How it addresses that:** The string subclass signals at an operation that the actual scanner performs, preserving the controlled overlap.

**Evidence:** Existing subprocess test_concurrent_first_registration_initializes_type_cache.

#### MY-080 — `@@ -140,7 +140,7 @@ try:`

**Change:** Use the instrumented string key in the second registration.

**Why:** The concurrency signal introduced above must be attached to an entry visited by the second scanner.

**Without it:** The new signal is unused and the paused first initialization cannot be released.

**How it addresses that:** A normal dictionary with one instrumented key drives the same cold/warm cache assertions without relying on dict-method dispatch.

**Evidence:** Cold and warm registrations complete with exactly one type-cache initialization.

#### MY-081 — `@@ -561,7 +561,7 @@ def test_register_state_dict_rebinds_a_complete_nested_state() -> None:`

**Change:** Give the tuple-key optimizer registration test a temporary checkpoint directory.

**Why:** The test now covers save/load in addition to registration and needs an isolated destination.

**Without it:** The following round-trip additions have no path fixture; the production implementation itself is unaffected by this signature change.

**How it addresses that:** Pytest supplies the path used by the new save and load calls.

**Evidence:** Expanded test_register_state_dict_matches_optimizer_tuple_keys.

#### MY-082 — `@@ -573,6 +573,21 @@ def test_register_state_dict_matches_optimizer_tuple_keys() -> None:`

**Change:** Save refreshed tuple-key optimizer state, load it twice, then save/load the original values and check the original key object.

**Why:** Load-into must update existing dictionary values while preserving non-string optimizer keys and support repeated restoration/capture.

**Without it:** Registration-only coverage can miss failed write-back, stale restored values or replacement of a tuple/dtype key with a checkpoint string.

**How it addresses that:** The test resets the target before each load, checks the complete value, and asserts key identity across both checkpoint generations.

**Evidence:** Expanded tuple-key optimizer integration test; both rounds and repeated loads pass.

#### MY-083 — `@@ -622,12 +637,11 @@ def _float16_optimizer_state(offset: float) -> dict:`

**Change:** Count only tensor bytes in the float16 optimizer snapshot expectation.

**Why:** Parameter indices are individual scalar leaves held in registry metadata; they consume no tensor/blob snapshot allocation.

**Without it:** The old expectation adds two eight-byte snapshot slots that the independent-leaf implementation does not allocate.

**How it addresses that:** The test still asserts the exact tensor size and checks that refresh preserves it.

**Evidence:** Existing test_register_state_dict_accepts_float16_optimizer_master_weights.

#### MY-084 — `@@ -688,7 +702,7 @@ def test_register_state_dict_rejects_cyclic_tensor_lists() -> None:`

**Change:** Expect the shared accessor's ValueError diagnostic for a recursive list.

**Why:** The unified walker rejects recursive containers during traversal using the existing container-safety contract.

**Without it:** The test expects an obsolete custom-scanner exception type/message and fails despite correct rejection.

**How it addresses that:** It asserts the actual shared recursive-container error; it does not weaken the rejection requirement.

**Evidence:** Existing test_register_state_dict_rejects_cyclic_tensor_lists.

#### MY-085 — `@@ -774,8 +788,8 @@ def test_register_state_dict_includes_all_object_shards(replica_id: int | tuple[`

**Change:** Add empty readonly and writable memoryviews to dynamic-blob registration coverage.

**Why:** Zero-byte views are valid blobs whose buffer pointer can be null.

**Without it:** The string/bytes-only matrix misses null-pointer buffer handling for memoryviews.

**How it addresses that:** Both buffer-access modes run through the same empty-payload registration assertions.

**Evidence:** Expanded test_register_state_dict_accepts_empty_dynamic_blob.

#### MY-086 — `@@ -818,7 +832,7 @@ def test_register_load_factory_uses_dotted_checkpoint_key() -> None:`

**Change:** Provide a temporary path for the integer-enum test's new round trip.

**Why:** The test now needs to persist its enum list before checking load-into conversion.

**Without it:** The subsequent save/load code lacks a destination fixture; this signature has no independent production effect.

**How it addresses that:** Pytest supplies an isolated checkpoint directory.

**Evidence:** Expanded test_state_registration_accepts_integer_enum_list.

#### MY-087 — `@@ -834,10 +848,17 @@ def test_state_registration_accepts_integer_enum_list() -> None:`

**Change:** Expect enum leaves to occupy no snapshot bytes and save/load them into an existing enum-typed list.

**Why:** Integer enums use scalar registry slots, and the destination value supplies the enum class during restoration.

**Without it:** The old test incorrectly counts scalar snapshot bytes and proves neither restoration nor enum identity semantics.

**How it addresses that:** The checkpoint round trip loads different enum values into the target and compares the resulting sequence with the declared members.

**Evidence:** Expanded integer-enum test passes with native asynchronous save.

#### MY-088 — `@@ -894,7 +915,7 @@ def test_save_roundtrips_sharded_rng_state_with_changing_serialized_size(tmp_pat`

**Change:** Register both aliases of the normalized sharded-tensor key from the initial pass.

**Why:** Dictionary keys stay fixed after registration; repeated normalized checkpoint addresses may still refer to one shard.

**Without it:** The refresh adds the direct alias only on the second pass, testing an unsupported structure change instead of normalized-key deduplication.

**How it addresses that:** The initial and refreshed dictionary structures match while the existing single-allocation assertion still checks alias handling.

**Evidence:** Existing test_register_state_dict_accepts_repeated_normalized_paths.

#### MY-089 — `@@ -916,7 +937,7 @@ def test_register_state_dict_accepts_repeated_normalized_paths() -> None:`

**Change:** Rename the changed-key test to state the fixed dictionary-key contract.

**Why:** The unified scanner validates dictionary structure after registration instead of silently ignoring new paths.

**Without it:** The old name promises behavior the user explicitly ruled out and contradicts the assertions in the next hunk.

**How it addresses that:** The name now describes the error being tested; this rename alone changes no runtime behavior.

**Evidence:** Changed-key parameter matrix in test_register_state_dict_rejects_changed_dictionary_keys.

#### MY-090 — `@@ -924,39 +945,51 @@ def test_register_state_dict_ignores_unselected_paths(fresh: dict) -> None:`

**Change:** Reject extra/missing dictionary keys and omitted scalar/blob leaves; accept and round-trip an empty tensor.

**Why:** Registered structure is fixed, so omissions cannot silently reuse stale values. Empty tensors are valid typed tensor leaves with zero data bytes.

**Without it:** The previous tests require stale-value retention and rejection of a valid empty tensor, contradicting the agreed registry/load-into model.

**How it addresses that:** The tests wait for deferred key-validation errors, verify normal successive saves before omission, and save/load an empty tensor while asserting destination identity.

**Evidence:** Changed-key/missing-path/omitted-value tests and test_register_state_dict_accepts_empty_tensor pass.

### `tests/test_snapshot_planning.py`

#### MY-091 — `@@ -271,7 +271,13 @@ def test_capture_updates_normalized_dotted_paths(tmp_path: Path) -> None:`

**Change:** Keep the blob and tensor entries present when testing an illegal scalar-type change.

**Why:** The fixed-key check runs before leaf update; the scalar-type test must preserve dictionary structure to reach its intended error.

**Without it:** The test drops registered keys and fails with a dictionary-key error before checking the changed scalar type.

**How it addresses that:** The full registered shape is retained while only the scalar changes from integer to float.

**Evidence:** Existing test_capture_updates_normalized_dotted_paths retains exact changed-scalar-type matching.

#### MY-092 — `@@ -322,12 +328,10 @@ def test_capture_refreshes_only_selected_values_using_checkpoint_keys(tmp_path:`

**Change:** Keep all registered keys on non-owner ranks and replace their unselected values with deliberately wrong-shaped/larger payloads.

**Why:** Fixed dictionary structure applies on every rank, while tensor/blob capture still follows daemon-selected checkpoint ownership.

**Without it:** Deleting non-owned keys violates structure validation and no longer isolates the property that unselected data must not be captured.

**How it addresses that:** The fixture retains the keys but changes non-owned data, so successful output equality still proves selected-owner capture.

**Evidence:** Existing test_capture_refreshes_only_selected_values_using_checkpoint_keys; tensor/object content and full file coverage assertions pass.
