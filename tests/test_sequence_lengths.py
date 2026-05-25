import pytest

from mlx_embedding_models.embedding import EmbeddingModel, sequence_lengths


def _model_with_buckets(max_length):
    model = object.__new__(EmbeddingModel)
    model.max_length = max_length
    model.seq_lens = sequence_lengths(max_length)
    return model


def test_sequence_lengths_preserve_512_default_buckets():
    buckets = sequence_lengths(512)

    assert buckets[-1] == 512
    assert 16 in buckets
    assert 128 in buckets
    assert 480 in buckets


def test_sequence_lengths_extend_to_bge_m3_window():
    buckets = sequence_lengths(8192)

    assert 512 in buckets
    assert 1024 in buckets
    assert 4096 in buckets
    assert buckets[-1] == 8192


def test_sequence_lengths_include_non_multiple_max_length():
    buckets = sequence_lengths(1536)

    assert buckets[-1] == 1536
    assert 1024 in buckets


def test_round_sequence_length_uses_model_specific_buckets():
    model = _model_with_buckets(8192)

    assert model._round_sequence_length(512) == 512
    assert model._round_sequence_length(513) == 1024
    assert model._round_sequence_length(8192) == 8192


def test_round_sequence_length_rejects_inputs_above_model_window():
    model = _model_with_buckets(8192)

    with pytest.raises(ValueError, match="exceeds max_length=8192"):
        model._round_sequence_length(8193)
