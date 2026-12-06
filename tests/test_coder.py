import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hel.coder import Decoder, Encoder, Model, SIntModel, UIntModel


@given(st.lists(st.tuples(st.integers(0, 3), st.integers(0, 1)), max_size=400))
@settings(max_examples=60, deadline=None)
def test_adaptive_bits_round_trip(bits: list[tuple[int, int]]) -> None:
    enc, model = Encoder(), Model(4)
    for ctx, b in bits:
        enc.bit(model, ctx, b)
    data = enc.finish()
    dec, model = Decoder(data), Model(4)
    assert [dec.bit(model, ctx) for ctx, _ in bits] == [b for _, b in bits]


@given(st.lists(st.integers(-(2**31), 2**31), max_size=200), st.lists(st.integers(0, 2**20), max_size=50))
@settings(max_examples=60, deadline=None)
def test_integers_and_direct_bits_round_trip(signed: list[int], direct: list[int]) -> None:
    enc, s, u = Encoder(), SIntModel(), UIntModel()
    for v in signed:
        s.encode(enc, v)
        u.encode(enc, abs(v))
    for v in direct:
        enc.direct(v, 21)
    dec, s, u = Decoder(enc.finish()), SIntModel(), UIntModel()
    out = []
    for _ in signed:
        out.append(s.decode(dec))
        assert u.decode(dec) == abs(out[-1])
    assert out == signed
    assert [dec.direct(21) for _ in direct] == direct


def test_skewed_source_compresses() -> None:
    enc, model = Encoder(), Model(1)
    for i in range(10000):
        enc.bit(model, 0, int(i % 50 == 0))
    assert len(enc.finish()) < 10000 / 8 * 0.25


def test_carry_propagation_with_long_runs_of_ones() -> None:
    enc, model = Encoder(), Model(1)
    seq = [1] * 5000 + [0] + [1] * 5000
    for b in seq:
        enc.bit(model, 0, b)
    dec, model = Decoder(enc.finish()), Model(1)
    assert [dec.bit(model, 0) for _ in seq] == seq


def test_truncated_stream_raises() -> None:
    enc, u = Encoder(), UIntModel()
    for v in range(2000):
        u.encode(enc, v * 7919)
    data = enc.finish()[:10]
    dec, u = Decoder(data), UIntModel()
    with pytest.raises(ValueError):
        for _ in range(2000):
            u.decode(dec)
