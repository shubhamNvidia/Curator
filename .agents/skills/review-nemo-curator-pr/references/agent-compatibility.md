# Agent compatibility checks

Use this when the diff touches the agent, stage contracts, execution, reusable outputs, or modules advertised to the agent. Select cases that exercise the actual changed behavior.

## Trace the configured route

Follow the path from public recipe to resulting artifacts. For the audio agent, start with the current exports in `nemo_curator.stages.audio.audio_agent.verbs`, the recipe builder, `Pipeline`, and the adapter or executor used by the scenario. Read the real definitions on the pinned revisions.

| Boundary | Evidence to gather |
| --- | --- |
| Discovery and construction | Verify stage registration, constructor arguments and aliases, effective configured defaults, and resource requirements. Check existing recipes and public Python construction when the diff changes dataclasses, inheritance, parameter serialization, or dispatch. |
| Validation and build | Exercise the public validator and real pipeline build with a representative valid recipe and a realistic near-miss. Inspect issue codes and warnings even when the verdict says runnable. Follow composite expansion, file versus memory residency, required and alternative reads, optional or conditional writes, removed keys, nested row shape, and source-column checks. |
| Agent execution | Run a bounded case through the normal agent path and the relevant installed backend when feasible. Use the existing Curator environment or project image. Isolate test outputs and run state. Honor normal confirm, workspace, and resource gates. If real corpus work is requested, follow the checkout's applicable curation skill. |
| Runtime data and outputs | Inspect rows and artifacts. Check successful, skipped, failed, and mixed batches when behavior changes. Verify stable task identities, expected row counts, and file contents or sidecar presence. A completed verdict can include fallback or skipped rows. A constructor check or fake model does not demonstrate native inference. |
| Durability and reuse | Check actual output publication, run history, artifact eligibility, and the caller's checkpoint rules. Exercise the public reuse scan after changing a relevant file without changing its configured path. Check documented lower-level Python callers separately when the public agent guards their path. |

Keep test state separate from existing runs. Where supported, set `AUDIO_AGENT_WORKSPACE` and `AUDIO_AGENT_RUNS_DIR` for the test process and use disposable local data. Verify the variable names on the tested revision. Use repository fixtures and approved test assets. Where models or binaries are unavailable, use controlled calls at those boundaries for the orchestration check and disclose the limit. Do not install or sync a new environment without authorization.

## High-value scenarios

### Existing recipes and documented Python callers

- Start with one shipped or representative existing pipeline that uses the changed shared code. Verify actual output, not only discovery or static conformance. Trace changes to `AudioTask`, manifest I/O, fan-out specs, or adapters through a real consumer. Compare effective behavior when a backend defaults a missing field.
- For an identity or resume change, compare fingerprints for the same configured stages on official main, the untouched PR, and the proposed fix if applicable. Check stock callers and supported custom stages. A stage representation change must not remove serialization support another caller relies on. When the public run refuses an atomic sink with source checkpoints, inspect the documented programmatic preparation path separately before calling it an agent execution regression.

### Producer, consumer, and sink

- Model a real source row, the producer's configured output, the consumer's input, and the final artifact. For a text-to-WAV and alignment chain, exercise a dedicated generated WAV key such as `synthetic_wav`. A failed synthesis must not make alignment pick up an earlier source recording. Test a wrong or missing consumer key as a rejection control.
- A filter can guarantee a field on its emitted rows only if every emitted row actually has it. Test a success after a failure in the same batch. If the backend associates outputs with original batch positions, preserve empty slots for dropped rows. Check default behavior when a new flag is off.
- Test collisions between renamed output fields and fields cleaned up by the stage. Verify that the good recipe produces the expected aligned sidecars and that an invalid binding is caught early. Check output status flags such as `mfa_skipped` as well as the overall run result.
- When a stage consumes a nested list, check a valid prepared row and a row with a missing or renamed required inner field. A flat per-turn manifest may need grouping before merge. Prefer reusing the module's validator at a suitable preflight boundary for requests where early rejection is supported.

### Reuse and external dependencies

- For model weights, reference directories, and nested path fields, try a completed run followed by an in-place input edit. Exercise `reuse_scan` with the same recipe. Record whether the old result is found, selected, or offered for approval. An unchanged plan key establishes a risk. A public scan that returns `already_done` establishes the reuse decision. Record the matching artifact and whether a later call actually served it or ran fresh. Repeat the same probe on the appropriate baseline when supported. For newly exposed stages, report a readiness gap if the baseline has no comparable agent route.
- Follow what files the stage really resolves and reads, including model name resolution and optional sidecars. Declare dependencies through existing module or card mechanisms when they represent those inputs. Require fresh execution for unverified dependencies. Check nondeterministic settings where the agent represents them. A nondeterminism warning does not resolve an untracked dependency.
- For publishing and retry changes, check legitimate empty output, a failure after work starts, and the completion or rollback state relevant to the diff. Verify which exact API can reach a suspected failure before assigning its impact.

## Record results

Capture the revision and the actual route exercised, such as a public agent run, an in-process adapter check, a scheduled backend run, or a stage test. Record which dependencies were real or controlled, and which tests or CI jobs were skipped, timed out, failed, or unavailable. Reuse prior evidence only when the relevant code and assumptions still match.
