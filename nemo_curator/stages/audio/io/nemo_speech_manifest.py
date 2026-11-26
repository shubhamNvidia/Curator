# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Opt-in, manifest-based adapters for NeMo speech decoding and publication.

The native YAML/tar source and receipt-only sink keep their original APIs.
These adapters accept one nonempty local JSONL of absolute audio-file references
and expose a JSONL result with one row per returned task. Checkpoint/delta resume
is deliberately disabled: private receipt state must not be reconstructed from
an ordinary metadata manifest.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import KW_ONLY, dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import urlsplit

from nemo_curator.stages.audio._agent._agent_ready import (
    AgentReady,
    ConditionalWrite,
    Gates,
    IOSpec,
    StageContract,
    StaticHints,
)
from nemo_curator.stages.audio.common.manifest_writer import ManifestWriterStage
from nemo_curator.stages.audio.io._nemo_speech_paths import contained_output_path, validate_local_output_dir
from nemo_curator.stages.audio.io.nemo_speech_reader import NeMoSpeechReaderStage, _read_manifest_rows
from nemo_curator.stages.audio.io.nemo_speech_writer import (
    NeMoSpeechWriterStage,
    _registered_shards,
    finalize_nemo_speech_output,
)
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import AudioTask, EmptyTask, FileGroupTask

if TYPE_CHECKING:
    from nemo_curator.backends.base import NodeInfo, WorkerMetadata


@dataclass
class NeMoSpeechManifestReaderStage(AgentReady, ProcessingStage[EmptyTask, AudioTask]):
    """Decode exactly the rows in a local, non-tarred NeMo JSONL manifest.

    Input columns follow the native NeMo schema, including absolute
    ``audio_filepath``, offset/duration in seconds and optional text/custom
    metadata. Missing/undecodable files become native ``read_error`` placeholders.
    The waveform is the row-local mono cut; its path can still name the full
    recording. Use resident consumers to avoid silently reloading the recording.

    A bounded/rebound manifest is a distinct selected-input scope. No original
    shard is reopened or marked complete on behalf of omitted rows.
    """

    manifest_path: str
    max_audio_duration_sec: float | None = 12 * 60 * 60
    keep_waveform: bool = True
    name: str = "nemo_speech_manifest_reader"
    batch_size: int = 1
    is_resumable: ClassVar[bool] = False
    _: KW_ONLY
    audio_filepath_key: str = "audio_filepath"
    original_file_key: str = "original_file"
    sampling_rate_key: str = "sampling_rate"
    sample_rate_key: str = "sample_rate"
    duration_key: str = "duration"
    num_channels_key: str = "num_channels"
    corpus_key: str = "corpus"
    waveform_key: str = "waveform"
    source_lang_key: str = "source_lang"
    read_error_key: str = "read_error"
    audio_too_long_key: str = "audio_too_long"
    KEY_ROLE_OVERRIDES = NeMoSpeechReaderStage.KEY_ROLE_OVERRIDES
    INTERNAL_KEY_FIELDS = NeMoSpeechReaderStage.INTERNAL_KEY_FIELDS

    def __post_init__(self) -> None:
        if not isinstance(self.manifest_path, str) or not self.manifest_path.strip():
            msg = "manifest_path must name a local JSONL file"
            raise ValueError(msg)
        if urlsplit(self.manifest_path).scheme or Path(self.manifest_path).suffix not in {".jsonl", ".json"}:
            msg = "manifest_path must name a local JSON/JSONL file, not a YAML configuration or archive"
            raise ValueError(msg)
        self._reader()

    def _reader(self) -> NeMoSpeechReaderStage:
        keys = {
            definition.name: getattr(self, definition.name)
            for definition in fields(self)
            if definition.name.endswith("_key")
        }
        return NeMoSpeechReaderStage(
            max_audio_duration_sec=self.max_audio_duration_sec, keep_waveform=self.keep_waveform, **keys
        )

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return self._reader().outputs()

    def describe(self) -> StageContract:
        reader = self._reader()
        remapped = [
            definition.name.removesuffix("_key")
            for definition in fields(self)
            if definition.name.endswith("_key")
            and getattr(self, definition.name) != definition.name.removesuffix("_key")
        ]
        return replace(
            reader.describe(),
            wrappable=True,
            preserves_upstream_keys=True,
            removes_keys=remapped,
            invalidates_prior_writes=IOSpec(
                data_keys=[
                    self.waveform_key,
                    self.sample_rate_key,
                    self.sampling_rate_key,
                    self.num_channels_key,
                ]
            ),
            gates=Gates(per_row_independent=False),
        )

    def process(self, task: EmptyTask) -> list[AudioTask]:
        rows = _read_manifest_rows(self.manifest_path)
        if not rows:
            msg = "NeMo speech managed manifests must contain at least one audio row"
            raise ValueError(msg)
        for row in rows:
            path = row.get("audio_filepath")
            if not isinstance(path, str) or not Path(path).is_absolute() or urlsplit(path).scheme:
                msg = "Managed manifest audio_filepath values must be absolute local audio references"
                raise ValueError(msg)
        digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        source = FileGroupTask(
            dataset_name=task.dataset_name,
            data=[self.manifest_path],
            reader_config={
                "manifest_path": self.manifest_path,
                "tar_path": None,
                "shard_key": f"managed/{digest}",
                "corpus": "managed",
                "language": "",
            },
            _metadata=dict(task._metadata),
            _stage_perf=list(task._stage_perf),
        )
        return self._reader().process(source)


@dataclass
class NeMoSpeechManifestWriterStage(NeMoSpeechWriterStage):
    """Persist native shard receipts and publish a complete per-item JSONL result.

    Call ``prepare_on_driver`` before workers, then ``finalize`` after they stop;
    the audio agent invokes these existing hooks. Every execution has a fresh
    receipt namespace below output_dir, so earlier receipts cannot hide missing
    current source rows. Failed attempts retain diagnostic artifacts. Successful
    unchanged-run reuse is owned by the agent's artifact checks, not native done
    marker skipping. Pipeline checkpoints/delta replay are unsupported.

    Returns one JSON-safe AudioTask per committed receipt, with absolute saved
    clip paths. Failed/no-speech rows have empty clip paths and remain audit rows.
    The result manifest is published only after all source rows are accounted for.
    """

    _: KW_ONLY
    output_manifest: str
    name: str = "nemo_speech_manifest_writer"
    is_sink_stage = False
    is_resumable: ClassVar[bool] = False
    AGENT_ATOMIC_OUTPUT_PARAMS: ClassVar[tuple[str, ...]] = ("output_manifest",)
    AGENT_STATIC: ClassVar[StaticHints] = StaticHints(
        gates=Gates(
            writes_to_disk=True,
            output_path_params=["output_dir", "output_manifest"],
            lifecycle_side_effects=True,
            sanitizes_output=True,
            requires_stable_task_id=True,
            per_row_independent=False,
        )
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        path = validate_local_output_dir(self.output_manifest)
        if path.suffix not in {".json", ".jsonl"}:
            msg = "output_manifest must be an absolute local JSON/JSONL file"
            raise ValueError(msg)

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [
            "audio_filepath",
            "original_file",
            "original_offset",
            "duration",
            "sample_rate",
            "sampling_rate",
        ]

    def describe(self) -> StageContract:
        contract = super().describe()
        canonical = ["audio_filepath", "original_file", "original_offset", "duration", "sample_rate", "sampling_rate"]
        cleared = [
            self.waveform_key,
            self.audio_filepath_key,
            self.output_audio_filepath_key,
            self.original_audio_filepath_key,
            self.original_offset_key,
            self.original_file_key,
            self.sample_rate_key,
            self.sampling_rate_key,
            self.duration_key,
            self.duration_sec_key,
            self.start_ms_key,
            self.end_ms_key,
            self.offset_key,
            self.original_sampling_rate_key,
            self.original_channels_key,
            self.vad_empty_key,
            self.read_error_key,
            self.audio_too_long_key,
            "waveform",
            "duration_sec",
            "start_ms",
            "end_ms",
            "offset",
            "output_audio_filepath",
            "original_audio_filepath",
            "original_offset",
            "original_sampling_rate",
            "original_channels",
            "vad_empty",
            "read_error",
            "audio_too_long",
            "num_channels",
            "num_samples",
            "diar_segments",
        ]
        return replace(
            contract,
            cardinality="1:1",
            preserves_upstream_keys=True,
            writes=IOSpec(data_keys=canonical, produces=["disk"]),
            conditional_writes=[
                ConditionalWrite(
                    writes=IOSpec(
                        data_keys=[
                            "original_audio_filepath",
                            "offset",
                            "original_end",
                            "original_sampling_rate",
                            "original_channels",
                            "vad_empty",
                            "read_error",
                            "audio_too_long",
                        ]
                    ),
                    condition="the corresponding native provenance, timing or placeholder field applies",
                ),
            ],
            invalidates_prior_writes=IOSpec(data_keys=list(dict.fromkeys(cleared))),
            removes_keys=[
                key for key in dict.fromkeys([self.waveform_key, "waveform", "diar_segments"]) if key not in canonical
            ],
            gates=replace(contract.gates, output_path_params=["output_dir", "output_manifest"]),
        )

    def prepare_on_driver(self, *, checkpoint_path: str | None = None) -> None:
        if checkpoint_path is not None:
            msg = "NeMo managed output does not support Pipeline checkpoint resume"
            raise ValueError(msg)
        if getattr(self, "_prepared", False):
            msg = "NeMo managed writer is already prepared"
            raise RuntimeError(msg)
        lifecycle = ManifestWriterStage(self.output_manifest)
        lifecycle.prepare_on_driver()
        self._lifecycle = lifecycle
        self._prepared = True
        self._finalized = False
        try:
            self._attempt_dir = contained_output_path(Path(self.output_dir), f"managed_runs/{uuid.uuid4().hex}")
            config = {
                definition.name: getattr(self, definition.name)
                for definition in fields(NeMoSpeechWriterStage)
                if definition.init
            }
            config["output_dir"] = str(self._attempt_dir)
            self._delegate = NeMoSpeechWriterStage(**config)
        except Exception:
            self.abort_on_driver()
            raise

    def _require_prepared(self) -> None:
        if not getattr(self, "_prepared", False) or getattr(self, "_finalized", False):
            msg = "NeMo managed writer requires active driver preparation"
            raise RuntimeError(msg)
        self._lifecycle.setup_on_node()

    def setup_on_node(
        self, _node_info: NodeInfo | None = None, _worker_metadata: WorkerMetadata | None = None
    ) -> None:
        self._require_prepared()
        self._delegate.setup_on_node(_node_info, _worker_metadata)

    def setup(self, _worker_metadata: WorkerMetadata | None = None) -> None:
        self._require_prepared()
        self._delegate.setup(_worker_metadata)

    def _result_entry(self, entry: dict[str, Any], shard_key: str) -> dict[str, Any]:
        result = dict(entry)
        if self.save_audio and result["audio_filepath"]:
            parent = contained_output_path(self._attempt_dir, f"{shard_key}.jsonl").parent
            result["audio_filepath"] = str((parent / result["audio_filepath"]).resolve())
        result["original_file"] = result.get("original_audio_filepath", "")
        result.setdefault("original_offset", float(result.get("offset", 0.0)))
        return result

    def process(self, task: AudioTask) -> AudioTask:
        self._require_prepared()
        receipt = self._delegate._write_receipt(task)
        return AudioTask(
            dataset_name=task.dataset_name,
            data=self._result_entry(receipt["entry"], receipt["shard_key"]),
            _metadata=dict(task._metadata),
            _stage_perf=list(task._stage_perf),
        )

    def finalize(self) -> None:
        if getattr(self, "_finalized", False):
            return
        self._require_prepared()
        try:
            shards = _registered_shards(self._attempt_dir)
            if not shards:
                msg = "No source rows reached NeMo managed output; refusing empty completion"
                raise ValueError(msg)  # noqa: TRY301
            finalize_nemo_speech_output(str(self._attempt_dir))
            # Retry-deduplicated native receipts, not actor return order, define rows.
            for shard_key, _expected, _receipts in shards:
                manifest = contained_output_path(self._attempt_dir, f"{shard_key}.jsonl")
                with manifest.open(encoding="utf-8") as source:
                    for line in source:
                        entry = self._result_entry(json.loads(line), shard_key)
                        self._lifecycle.write_jsonl_batch(json.dumps(entry, ensure_ascii=False) + "\n")
            self._lifecycle.finalize()
            self._finalized = True
        except Exception:
            # Retrying a partially serialized result needs a new owned attempt.
            self.abort_on_driver()
            raise

    def abort_on_driver(self) -> None:
        lifecycle = getattr(self, "_lifecycle", None)
        if lifecycle is not None:
            lifecycle.abort_on_driver()
        self._prepared = False

    def reset_for_retry(self) -> None:
        self.abort_on_driver()
