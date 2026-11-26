# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from cloudpickle import dumps, loads

from nemo_curator.stages.audio import agent
from nemo_curator.stages.audio._agent._agent_ready import AgentReady, IOSpec, StageContract
from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio._agent._planning import validate_pipeline
from nemo_curator.stages.audio.audio_agent import _verb_outputs
from nemo_curator.stages.audio.common import GetAudioDurationStage
from nemo_curator.stages.audio.io.nemo_speech_manifest import (
    NeMoSpeechManifestReaderStage,
    NeMoSpeechManifestWriterStage,
)
from nemo_curator.stages.audio.tagging.resample_audio import ResampleAudioStage
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import AudioTask, EmptyTask


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    audio = tmp_path / "recording.wav"
    sf.write(audio, np.linspace(-0.2, 0.2, 16000, dtype=np.float32), 16000, subtype="FLOAT")
    path = tmp_path / "source.jsonl"
    rows = [
        {"audio_filepath": str(audio), "offset": 0.1, "duration": 0.25, "text": "first", "custom": "kept"},
        {"audio_filepath": str(audio), "offset": 0.5, "duration": 0.4, "text": "second"},
        {"audio_filepath": str(tmp_path / "missing.wav"), "duration": 0.2, "text": "failed"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _tasks(manifest: Path, **keys: object) -> list[AudioTask]:
    tasks = NeMoSpeechManifestReaderStage(str(manifest), **keys).process(EmptyTask())
    for i, task in enumerate(tasks):
        task._metadata["_shard_output_id"] = f"row:{i}"
    return tasks


def _writer(tmp_path: Path, **kwargs: object) -> NeMoSpeechManifestWriterStage:
    return NeMoSpeechManifestWriterStage(
        output_dir=str(tmp_path / "artifacts"), output_manifest=str(tmp_path / "result.jsonl"), **kwargs
    )


def test_cut_decode_placeholder_and_source_lineage(manifest: Path) -> None:
    tasks = _tasks(manifest)
    assert len(tasks) == 3
    assert len(tasks[0].data["waveform"]) == 4000
    assert len(tasks[1].data["waveform"]) == 6400
    assert tasks[0].data["offset"] == 0.1
    assert tasks[0].data["custom"] == "kept"
    assert tasks[2].data["read_error"] is True
    assert [t._metadata["_shard_input_id"] for t in tasks] == ["0", "1", "2"]
    assert {t._metadata["_shard_total"] for t in tasks} == {3}


def test_receipts_finalize_to_playable_result_and_exact_retry(manifest: Path, tmp_path: Path) -> None:
    tasks = _tasks(manifest)
    stage = _writer(tmp_path)
    stage.prepare_on_driver()
    stage.setup()
    worker = loads(dumps(stage))
    worker.setup()
    returned = [worker.process(t) for t in tasks]
    worker.process(tasks[0])
    assert Path(stage.output_manifest).read_text() == ""
    stage.finalize()
    rows = [json.loads(line) for line in Path(stage.output_manifest).read_text().splitlines()]
    assert rows == [t.data for t in returned]
    assert len(rows) == 3
    assert rows[0]["text"] == "first"
    assert rows[0]["custom"] == "kept"
    assert rows[0]["offset"] == 0
    assert rows[0]["original_offset"] == 0.1
    assert rows[0]["original_file"] == tasks[0].data["original_file"]
    assert rows[2]["audio_filepath"] == ""
    assert rows[2]["read_error"] is True
    assert all("waveform" not in row for row in rows)
    measured = GetAudioDurationStage().process(returned[0])
    assert measured.data["duration"] == pytest.approx(0.25, abs=0.02)
    before = Path(stage.output_manifest).read_bytes()
    stage.finalize()
    assert Path(stage.output_manifest).read_bytes() == before


def test_previous_success_cannot_hide_dropped_rows_in_fresh_attempt(manifest: Path, tmp_path: Path) -> None:
    tasks = _tasks(manifest)
    first = _writer(tmp_path)
    first.prepare_on_driver()
    first.setup()
    for task in tasks:
        first.process(task)
    first.finalize()
    second = _writer(tmp_path)
    second.prepare_on_driver()
    second.setup()
    assert first._attempt_dir != second._attempt_dir
    second.process(tasks[0])
    with pytest.raises(ValueError, match="incomplete"):
        second.finalize()
    assert not Path(second.output_manifest + "._RUN").exists()
    with pytest.raises(RuntimeError, match="driver preparation"):
        second.finalize()


def test_failed_finalization_keeps_previous_atomically_staged_manifest(manifest: Path, tmp_path: Path) -> None:
    stage = _writer(tmp_path)
    final = Path(stage.output_manifest)
    final.write_text('{"previous":true}\n')
    staged = _verb_outputs._prepare_staged_file_outputs([stage])
    try:
        stage.prepare_on_driver()
        stage.setup()
        stage.process(_tasks(manifest)[0])
        with pytest.raises(ValueError, match="incomplete"):
            stage.finalize()
        assert final.read_text() == '{"previous":true}\n'
        assert list(stage._attempt_dir.rglob("*.json"))
        assert not list(stage._attempt_dir.rglob("*.done"))
    finally:
        stage.abort_on_driver()
        _verb_outputs._restore_staged_file_outputs(staged)
        _verb_outputs._discard_staged_file_outputs(staged)


def test_no_rows_and_checkpoint_preparation_fail_safely(tmp_path: Path) -> None:
    stage = _writer(tmp_path)
    with pytest.raises(ValueError, match="checkpoint"):
        stage.prepare_on_driver(checkpoint_path="checkpoint")
    assert not Path(stage.output_manifest).exists()
    stage.prepare_on_driver()
    with pytest.raises(ValueError, match="No source rows"):
        stage.finalize()
    assert not Path(stage.output_manifest + "._RUN").exists()


def test_worker_requires_driver_preparation(tmp_path: Path) -> None:
    stage = _writer(tmp_path)
    with pytest.raises(RuntimeError, match="driver preparation"):
        stage.setup()
    assert not Path(stage.output_dir).exists()


def test_custom_carriers_emit_canonical_manifest(manifest: Path, tmp_path: Path) -> None:
    keys = {
        "waveform_key": "samples",
        "sample_rate_key": "rate",
        "sampling_rate_key": "rate_alias",
        "audio_filepath_key": "path",
        "original_file_key": "recording",
    }
    stage = _writer(tmp_path, **keys)
    stage.prepare_on_driver()
    stage.setup()
    for task in _tasks(manifest, **keys):
        output = stage.process(task)
        assert "audio_filepath" in output.data
        assert "original_file" in output.data
        assert "samples" not in output.data
        assert "path" not in output.data
    stage.finalize()


@pytest.mark.parametrize("name", ["source.yaml", "source.tar", "s3://source.jsonl"])
def test_unsupported_native_entry_forms_are_explicit(name: str) -> None:
    with pytest.raises(ValueError, match="local JSON"):
        NeMoSpeechManifestReaderStage(name)


def test_empty_and_relative_audio_sources_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "input.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="at least one"):
        NeMoSpeechManifestReaderStage(str(path)).process(EmptyTask())
    path.write_text('{"audio_filepath":"relative.wav","duration":1}\n')
    with pytest.raises(ValueError, match="absolute local"):
        NeMoSpeechManifestReaderStage(str(path)).process(EmptyTask())


def test_discovery_contract_and_actual_source_conformance(manifest: Path) -> None:
    assert "NeMoSpeechManifestReaderStage" in agent.list_agent_ready_stages()
    stage = NeMoSpeechManifestReaderStage(str(manifest))
    assert_agent_ready(stage, fixture_factory=EmptyTask)
    assert stage.is_resumable is False


def test_manifest_only_preserves_playback_and_source_offsets(manifest: Path, tmp_path: Path) -> None:
    stage = _writer(tmp_path, save_audio=False)
    stage.prepare_on_driver()
    stage.setup()
    outputs = [stage.process(task) for task in _tasks(manifest, keep_waveform=False)]
    stage.finalize()
    assert outputs[0].data["audio_filepath"] == outputs[0].data["original_file"]
    assert outputs[0].data["offset"] == outputs[0].data["original_offset"] == 0.1
    assert not list(stage._attempt_dir.rglob("*.opus"))


def test_resident_resampler_and_file_consumer_use_the_cut(manifest: Path, tmp_path: Path) -> None:
    rows = [json.loads(line) for line in manifest.read_text().splitlines()][:2]
    sf.write(rows[0]["audio_filepath"], np.linspace(-0.2, 0.2, 48000, dtype=np.float32), 48000)
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    resample = ResampleAudioStage(
        resampled_audio_dir=str(tmp_path / "unused"),
        input_residency="waveform",
        keep_waveform_in_task=True,
        write_to_disk=False,
    )
    writer = _writer(tmp_path)
    writer.prepare_on_driver()
    writer.setup()
    for task, expected in zip(_tasks(manifest), (0.25, 0.4), strict=True):
        converted = resample.process(task)
        output = writer.process(converted)
        output.data.pop("duration")
        measured = GetAudioDurationStage().process(output)
        assert measured.data["duration"] == pytest.approx(expected, abs=0.02)
        assert output.data["sample_rate"] == 16000
    writer.finalize()


def test_public_agent_validation_accepts_adapter_and_rejects_tensor_sink(manifest: Path, tmp_path: Path) -> None:
    from nemo_curator.stages.audio import audio_agent as aa

    source = {"ref": "NeMoSpeechManifestReaderStage", "params": {"manifest_path": str(manifest)}}
    sink = {
        "ref": "NeMoSpeechManifestWriterStage",
        "params": {"output_dir": str(tmp_path / "artifacts"), "output_manifest": str(tmp_path / "result.jsonl")},
    }
    criteria = [{"id": "text", "type": "output_completeness", "check": {"field": "text"}, "severity": "must"}]
    valid = aa.validate({"stages": [source, sink], "acceptance_criteria": criteria})
    assert valid["runnable"], valid["issues"]
    assert valid["card_violations"] == []
    invalid = aa.validate(
        {"stages": [source, {"ref": "ManifestWriterStage", "params": {"output_path": str(tmp_path / "bad.jsonl")}}]}
    )
    assert not invalid["runnable"]
    assert any(issue["code"] == "tensor_into_sink" for issue in invalid["issues"])


def test_writer_configured_contract_matches_native_receipt_execution(manifest: Path, tmp_path: Path) -> None:
    stage = _writer(tmp_path)
    stage.prepare_on_driver()
    try:
        assert_agent_ready(stage, fixture_factory=lambda: _tasks(manifest)[0], setup=True)
    finally:
        stage.abort_on_driver()


@dataclass
class _RequiresKey(AgentReady, ProcessingStage[AudioTask, AudioTask]):
    key: str

    def describe(self) -> StageContract:
        return StageContract(reads=IOSpec(data_keys=[self.key]))

    def process(self, task: AudioTask) -> AudioTask:
        task.data[self.key]
        return task


@pytest.mark.parametrize(
    ("field", "key", "value"),
    [
        ("original_offset_key", "source_start", 0.5),
        ("original_audio_filepath_key", "recording_ref", "/data/source.wav"),
        ("output_audio_filepath_key", "clip_dest", "selected.opus"),
        ("vad_empty_key", "empty", False),
    ],
)
def test_sanitized_alias_cannot_satisfy_downstream_reader(
    manifest: Path, tmp_path: Path, field: str, key: str, value: object
) -> None:
    writer = _writer(tmp_path, **{field: key})
    task = _tasks(manifest)[0]
    dropped = "vad_empty" if field == "vad_empty_key" else key
    if field == "output_audio_filepath_key":
        value = task._metadata["_shard_key"] + "/selected.opus"
    task.data[dropped] = value
    initial = set(task.data)
    writer.prepare_on_driver()
    writer.setup()
    try:
        result = writer.process(task)
        assert dropped not in result.data
        bad = validate_pipeline([writer, _RequiresKey(dropped)], initial_keys=initial)
        if field == "vad_empty_key":
            assert any(issue.code == "conditional_read" for issue in bad.issues)
            assert dropped not in bad.produced_keys
        else:
            assert not bad.ok
        good = validate_pipeline([writer, _RequiresKey("original_offset")], initial_keys=initial)
        assert good.ok
        assert good.produced_keys
    finally:
        writer.abort_on_driver()
