"""Adaptive binary arithmetic (range) coder.

A carry-propagating 32-bit range coder with 11-bit adaptive probabilities, in the style of the
LZMA coder. Each context is a slot in a :class:`Model`; probabilities move towards each coded bit
with a 1/32 step. Integers are binarised with adaptive Exp-Golomb codes (:class:`UIntModel`,
:class:`SIntModel`), so every symbol in the format goes through the same small engine.
"""

from __future__ import annotations

PROB_BITS = 11
PROB_ONE = 1 << PROB_BITS
PROB_INIT = PROB_ONE // 2
ADAPT = 5
TOP = 1 << 24
MASK32 = 0xFFFFFFFF


class Model:
    """A bank of adaptive bit probabilities (probability that the bit is 0)."""

    __slots__ = ("p",)

    def __init__(self, size: int) -> None:
        self.p = [PROB_INIT] * size


class Encoder:
    __slots__ = ("cache", "cache_size", "low", "out", "range")

    def __init__(self) -> None:
        self.low = 0
        self.range = MASK32
        self.cache = 0
        self.cache_size = 1
        self.out = bytearray()

    def _shift_low(self) -> None:
        low = self.low
        if low < 0xFF000000 or low > MASK32:
            carry = low >> 32
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (low >> 24) & 0xFF
        self.cache_size += 1
        self.low = (low & 0x00FFFFFF) << 8

    def bit(self, model: Model, ctx: int, bit: int) -> None:
        p = model.p[ctx]
        bound = (self.range >> PROB_BITS) * p
        if bit:
            self.low += bound
            self.range -= bound
            model.p[ctx] = p - (p >> ADAPT)
        else:
            self.range = bound
            model.p[ctx] = p + ((PROB_ONE - p) >> ADAPT)
        while self.range < TOP:
            self.range = (self.range << 8) & MASK32
            self._shift_low()

    def direct(self, value: int, nbits: int) -> None:
        """Equiprobable bits, most significant first."""
        for i in range(nbits - 1, -1, -1):
            self.range >>= 1
            if (value >> i) & 1:
                self.low += self.range
            while self.range < TOP:
                self.range = (self.range << 8) & MASK32
                self._shift_low()

    def finish(self) -> bytes:
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


class Decoder:
    __slots__ = ("code", "data", "pos", "range")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.range = MASK32
        self.code = 0
        for _ in range(5):
            self.code = ((self.code << 8) | self._byte()) & 0xFFFFFFFFFF
        self.code &= MASK32

    def _byte(self) -> int:
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        self.pos += 1
        if self.pos > len(self.data) + 8:
            raise ValueError("truncated arithmetic-coded stream")
        return 0

    def bit(self, model: Model, ctx: int) -> int:
        p = model.p[ctx]
        bound = (self.range >> PROB_BITS) * p
        if self.code < bound:
            self.range = bound
            model.p[ctx] = p + ((PROB_ONE - p) >> ADAPT)
            bit = 0
        else:
            self.code -= bound
            self.range -= bound
            model.p[ctx] = p - (p >> ADAPT)
            bit = 1
        while self.range < TOP:
            self.range = (self.range << 8) & MASK32
            self.code = ((self.code << 8) | self._byte()) & MASK32
        return bit

    def direct(self, nbits: int) -> int:
        value = 0
        for _ in range(nbits):
            self.range >>= 1
            if self.code >= self.range:
                self.code -= self.range
                bit = 1
            else:
                bit = 0
            value = (value << 1) | bit
            while self.range < TOP:
                self.range = (self.range << 8) & MASK32
                self.code = ((self.code << 8) | self._byte()) & MASK32
        return value


MAX_PREFIX = 40


class UIntModel:
    """Adaptive Exp-Golomb code for non-negative integers.

    The unary prefix (bit length of ``v + 1``) is coded with one adaptive context per position; the
    suffix bits are coded with adaptive contexts for the first ``adaptive_suffix`` bits after the
    leading one and as direct bits after that.
    """

    __slots__ = ("adaptive_suffix", "prefix", "suffix")

    def __init__(self, adaptive_suffix: int = 2) -> None:
        self.prefix = Model(MAX_PREFIX + 1)
        self.adaptive_suffix = adaptive_suffix
        self.suffix = Model((MAX_PREFIX + 1) * (1 << adaptive_suffix))

    def encode(self, enc: Encoder, value: int) -> None:
        if value < 0:
            raise ValueError("UIntModel codes non-negative integers")
        v = value + 1
        nb = v.bit_length() - 1
        if nb > MAX_PREFIX:
            raise ValueError("integer too large for the coder")
        for i in range(nb):
            enc.bit(self.prefix, i, 1)
        if nb < MAX_PREFIX:
            enc.bit(self.prefix, nb, 0)
        self._suffix_encode(enc, v, nb)

    def _suffix_encode(self, enc: Encoder, v: int, nb: int) -> None:
        node = 1
        for i in range(nb - 1, -1, -1):
            b = (v >> i) & 1
            depth = nb - 1 - i
            if depth < self.adaptive_suffix:
                enc.bit(self.suffix, (nb << self.adaptive_suffix) + node, b)
                node = (node << 1) | b
            else:
                enc.direct(v & ((1 << (i + 1)) - 1), i + 1)
                return

    def decode(self, dec: Decoder) -> int:
        nb = 0
        while nb < MAX_PREFIX and dec.bit(self.prefix, nb):
            nb += 1
        v = 1
        node = 1
        for i in range(nb - 1, -1, -1):
            depth = nb - 1 - i
            if depth < self.adaptive_suffix:
                b = dec.bit(self.suffix, (nb << self.adaptive_suffix) + node)
                node = (node << 1) | b
                v = (v << 1) | b
            else:
                v = (v << (i + 1)) | dec.direct(i + 1)
                break
        return v - 1


class SIntModel:
    """Signed integers: an adaptive zero flag, an adaptive sign, then the magnitude minus one."""

    __slots__ = ("flags", "mag")

    def __init__(self) -> None:
        self.flags = Model(2)
        self.mag = UIntModel()

    def encode(self, enc: Encoder, value: int) -> None:
        if value == 0:
            enc.bit(self.flags, 0, 0)
            return
        enc.bit(self.flags, 0, 1)
        enc.bit(self.flags, 1, 1 if value < 0 else 0)
        self.mag.encode(enc, abs(value) - 1)

    def decode(self, dec: Decoder) -> int:
        if not dec.bit(self.flags, 0):
            return 0
        neg = dec.bit(self.flags, 1)
        m = self.mag.decode(dec) + 1
        return -m if neg else m
