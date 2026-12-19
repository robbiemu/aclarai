"""Freeze observable differences between the service API and standalone Claimify."""

from dataclasses import asdict
from unittest.mock import Mock

from aclarai_shared.claimify import (
    ClaimifyConfig,
    ClaimifyContext,
    ClaimifyGraphIntegration,
    ClaimifyPipeline,
    ClaimifyResult,
    NodeType,
    SelectionAgent,
    SentenceChunk,
    load_claimify_config_from_file,
)
from aclarai_shared.claimify.data_models import ClaimCandidate
from aclarai_shared.graph.models import ClaimInput, SentenceInput


def test_legacy_threshold_and_config(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text(
        "model: {fallback_plugin: local}\n"
        "window: {claimify: {p: 2, f: 0}}\n"
        "processing: {claimify: {max_retries: 1, logging: {log_timing: false}}}\n"
    )
    config = load_claimify_config_from_file(str(path))
    assert config == ClaimifyConfig(
        2, 0, default_model="local", max_retries=1, log_timing=False
    )
    chunk = SentenceChunk("A.", "source", "chunk", 0)
    llm = Mock()
    llm.complete.return_value = '{"selected":true}'
    rejection = SelectionAgent(llm, config).process(ClaimifyContext(chunk))
    assert not rejection.is_selected
    assert rejection.confidence == 0.0
    llm.complete.return_value = "{}"
    assert (
        SelectionAgent(llm).process(ClaimifyContext(chunk)).reasoning
        == "No reasoning provided"
    )


def test_positional_dataclasses_and_graph_io():
    chunk = SentenceChunk("Sensor {context_text} failed.", "source", "chunk", 0)
    llm = Mock()
    llm.complete.side_effect = [
        '{"selected":true,"confidence":0.7}',
        "{}",
        '{"claim_candidates":[{"text":"A.","is_atomic":true,"is_self_contained":true,'
        '"is_verifiable":true,"passes_criteria":true},{"text":"B.","confidence":0.7}]}',
    ]
    pipeline = ClaimifyPipeline(ClaimifyConfig(), llm, llm, llm)
    (result,) = pipeline.process_sentences([chunk])
    assert isinstance(result, ClaimifyResult)
    assert result.original_chunk is chunk
    assert result.context.current_sentence is chunk
    assert result.disambiguation_result.disambiguated_text == chunk.text
    assert result.disambiguation_result.confidence == 0.8
    assert result.final_claims == [
        ClaimCandidate("A.", True, True, True, 0.9, "No reasoning provided")
    ]
    assert result.final_sentences[0].node_type is NodeType.SENTENCE
    assert asdict(result)["original_chunk"] == asdict(chunk)
    assert len(llm.complete.call_args_list) == 3
    for call in llm.complete.call_args_list:
        assert chunk.text in call.args[0]
        assert call.kwargs == {"temperature": 0.1, "max_tokens": 1000}

    graph = Mock()
    graph.create_claims.return_value = ["accepted"]
    graph.create_sentences.return_value = ["rejected"]
    assert ClaimifyGraphIntegration(graph).persist_claimify_results([result]) == (
        1,
        1,
        [],
    )
    (claim,) = graph.create_claims.call_args.args[0]
    (sentence,) = graph.create_sentences.call_args.args[0]
    assert isinstance(claim, ClaimInput) and claim.block_id == chunk.source_id
    assert isinstance(sentence, SentenceInput) and sentence.failed_decomposition


def test_shared_pipeline_uses_installed_claimify():
    from aclarai_claimify.agents import SelectionAgent as InstalledSelection
    from aclarai_claimify.integration import ClaimifyGraphIntegration as InstalledGraph
    from aclarai_claimify.pipeline import ClaimifyPipeline as InstalledPipeline

    assert ClaimifyPipeline.process_sentences is InstalledPipeline.process_sentences
    assert SelectionAgent.process is InstalledSelection.process
    assert (
        ClaimifyGraphIntegration._convert_result_to_inputs
        is InstalledGraph._convert_result_to_inputs
    )


def test_service_templates_can_be_installed_and_overridden(tmp_path):
    from aclarai_shared.utils.prompt_installer import install_default_prompt

    for stage in ("selection", "disambiguation", "decomposition"):
        name = "claimify_" + stage
        path = tmp_path / (name + ".yaml")
        assert install_default_prompt(name, prompts_dir=tmp_path)
        original = path.read_bytes()
        assert b"Respond with valid JSON only:" in original
        path.write_text("custom: true\n")
        assert not install_default_prompt(name, prompts_dir=tmp_path)
        assert path.read_text() == "custom: true\n"
        assert install_default_prompt(name, force=True, prompts_dir=tmp_path)
        assert path.read_bytes() == original
