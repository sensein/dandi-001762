"""zarr-python 3 codec `jpegxl` as proposed in zarr-extensions PR 70: array -> bytes, chunk [H,W] or [H,W,3], uint8.
Decoding uses only the codestream; the configuration records how it was written."""
import asyncio
from dataclasses import dataclass
import imagecodecs, numpy as np
from zarr.abc.codec import ArrayBytesCodec
from zarr.registry import register_codec

@dataclass(frozen=True)
class JpegXL(ArrayBytesCodec):
    is_fixed_size = False
    lossless: bool = False
    distance: float = 1.0
    effort: int = 7
    decodingspeed: int = 0
    photometric: str = "rgb"
    primaries: str = "srgb"
    transfer: str = "srgb"
    bitspersample: int = 8
    usecontainer: bool = False
    @classmethod
    def from_dict(cls, data): return cls(**data.get("configuration", {}))
    def to_dict(self): return {"name": "jpegxl", "configuration": {k: getattr(self, k) for k in self.__dataclass_fields__}}
    def evolve_from_array_spec(self, array_spec): return self
    def _dec(self, b, spec):
        a = imagecodecs.jpegxl_decode(b.as_numpy_array(), keeporientation=True)
        return spec.prototype.nd_buffer.from_numpy_array(a.reshape(spec.shape))
    def _enc(self, a, spec):
        a = np.ascontiguousarray(a.as_numpy_array())
        return spec.prototype.buffer.from_bytes(imagecodecs.jpegxl_encode(a, distance=self.distance, lossless=self.lossless, effort=self.effort, decodingspeed=self.decodingspeed, usecontainer=self.usecontainer))
    async def _decode_single(self, b, spec): return await asyncio.to_thread(self._dec, b, spec)
    async def _encode_single(self, a, spec): return await asyncio.to_thread(self._enc, a, spec)
    def compute_encoded_size(self, n, spec): raise NotImplementedError
register_codec("jpegxl", JpegXL)

from zarr.abc.codec import ArrayArrayCodec
from dataclasses import replace as _r
import math

@dataclass(frozen=True)
class Reshape(ArrayArrayCodec):
    """Registered codec `reshape` (zarr-extensions), not yet in zarr-python 3.4."""
    is_fixed_size = True
    shape: tuple = ()
    @classmethod
    def from_dict(cls, data): return cls(shape=tuple(tuple(s) if isinstance(s, list) else s for s in data["configuration"]["shape"]))
    def to_dict(self): return {"name": "reshape", "configuration": {"shape": [list(s) if isinstance(s, tuple) else s for s in self.shape]}}
    def _out(self, a):
        o = [math.prod(a[i] for i in s) if isinstance(s, tuple) else s for s in self.shape]
        if -1 in o: o[o.index(-1)] = math.prod(a) // -math.prod(o)
        return tuple(o)
    def resolve_metadata(self, spec): return _r(spec, shape=self._out(spec.shape))
    async def _decode_single(self, a, spec): return a.reshape(spec.shape)
    async def _encode_single(self, a, spec): return a.reshape(self._out(spec.shape))
    def compute_encoded_size(self, n, spec): return n
register_codec("reshape", Reshape)
