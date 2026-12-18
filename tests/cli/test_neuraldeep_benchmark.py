import json
from argparse import Namespace

from people_context.cli import neuraldeep_benchmark as benchmark


def test_probe_uses_only_frozen_projection_and_one_attempt(tmp_path, monkeypatch, capsys):
    from people_context.adapters import neuraldeep_embeddings

    class FakeProvider:
        attempts = 1
        errors = 0
        input_bytes = 1

        def __init__(self, endpoint, api_key, max_total_attempts, timeout):
            assert max_total_attempts == 1
            assert (tmp_path / "output" / "manifest.json").exists()

        def embed(self, texts):
            assert texts == [benchmark._records(str(tmp_path))[0].text]
            return [[1.0]]

    monkeypatch.setenv("NEURALDEEP_PRIMARY_KEY", "secret")
    monkeypatch.setattr(neuraldeep_embeddings, "NeuralDeepEmbeddingProvider", FakeProvider)
    assert benchmark.run(Namespace(manifest=str(tmp_path / "output"), probe=True)) == 0
    assert json.loads(capsys.readouterr().out)["attempts"] == 1


def test_source_contains_facts_and_roles(tmp_path):
    records = benchmark._records(str(tmp_path))
    assert {r.kind for r in records} == {"fact", "affiliation"}
    assert len(records) == benchmark.manifest()["records"]


def test_full_cli_ranks_and_refuses_existing_directory(tmp_path, monkeypatch, capsys):
    from people_context.adapters import neuraldeep_embeddings
    from people_context.cli.main import main

    class FakeProvider:
        attempts = 0
        errors = 0
        input_bytes = 0

        def __init__(self, **kwargs):
            pass

        def embed(self, texts):
            self.attempts += 1
            return [[1.0, float(i + 1)] for i, _ in enumerate(texts)]

        def embed_query(self, text):
            self.attempts += 1
            return [1.0, 1.0]

    monkeypatch.setenv("NEURALDEEP_PRIMARY_KEY", "secret")
    monkeypatch.setattr(neuraldeep_embeddings, "NeuralDeepEmbeddingProvider", FakeProvider)
    directory = tmp_path / "out"
    assert main(["neuraldeep-benchmark", "--manifest", str(directory)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["attempts"] == 9
    assert 0 <= result["hit_at_5"] <= 1
    original = (directory / "manifest.json").read_bytes()
    assert main(["neuraldeep-benchmark", "--manifest", str(directory)]) == 1
    assert (directory / "manifest.json").read_bytes() == original
