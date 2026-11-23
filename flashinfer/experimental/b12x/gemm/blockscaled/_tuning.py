"""Complete packed-call precision decisions and fixed wrapper contracts."""

from __future__ import annotations

from b12x._lib.quant.block_codec import BLOCK_CODECS, block_codec

from dataclasses import asdict, dataclass, field, replace

from b12x.preparation import BackendConfig, FrozenMapping, make_fixed_contract
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)
from b12x.preparation.tuning import (
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.gemm._tuning import _codegen_snapshot

MXFP8_PREFILL_MIN_ROWS = 2048


@dataclass(frozen=True, kw_only=True)
class BlockscaledQuery:
    recipe: str
    num_tokens: int
    in_features: int
    padded_in_features: int
    out_features: int
    activation_mode: str = "auto"
    source_activation: str = "identity"
    allow_bf16_atomic_reduction: bool = True
    activation_scale_available: bool = False
    global_scale_kind: str | None = None
    source_contiguous: bool = True
    source_aligned: bool = True
    output_mode: str = "functional"
    workspace_form: str = "owned"
    workspace_nbytes: int | None = None
    expected_m: int | None = None
    codegen: FrozenMapping | None = None
    autotune_effort: str = field(default_factory=capture_autotune_effort)
    # (logical output rows, first stored row, exclusive end of stored rows).
    output_partition: tuple[int, int, int] | None = None
    reference_rows: int | None = None

    def __post_init__(self):
        if isinstance(self.output_partition, list):
            object.__setattr__(self, "output_partition", tuple(self.output_partition))
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )
        if self.global_scale_kind is None:
            object.__setattr__(
                self,
                "global_scale_kind",
                "multiplier" if self.recipe == "nvfp4" else "none",
            )
        object.__setattr__(
            self,
            "codegen",
            _codegen_snapshot()
            if self.codegen is None
            else FrozenMapping(self.codegen),
        )


@dataclass(frozen=True, kw_only=True)
class BlockscaledConfig:
    """A16 launch knobs or a quantized dense GEMM configuration.

    Quantized candidates carry the native dense configuration so the
    precision race times activation quantization and the selected GEMM together.
    A null dense configuration uses the dense heuristic. ``a16_backend="packed"``
    retains the packed-weight kernel at every row count; ``"auto"`` may expand
    MXFP8 weights for a BF16 GEMM when caller scratch and capacity permit it.
    """

    mode: str
    tile_m: int | None = None
    tile_n: int | None = None
    tile_k: int | None = None
    split_k: int | None = None
    mma_warps: int | None = None
    dense_config: FrozenMapping | None = None
    a16_backend: str = "auto"
    fuse_swiglu: bool = False

    def __post_init__(self):
        if self.dense_config is not None:
            object.__setattr__(self, "dense_config", FrozenMapping(self.dense_config))

    @classmethod
    def from_config(cls, payload):
        if set(payload) != {
            "mode",
            "tile_m",
            "tile_n",
            "tile_k",
            "split_k",
            "mma_warps",
            "dense_config",
            "a16_backend",
            "fuse_swiglu",
        }:
            raise ValueError(
                "packed precision config requires mode, A16 backend/knobs, and dense_config"
            )
        return cls(**dict(payload))

    def to_dict(self):
        payload = asdict(self)
        payload["dense_config"] = (
            None if self.dense_config is None else self.dense_config.to_dict()
        )
        return payload


def quantized_query(query, *, expected_m):
    from b12x.gemm._tuning import DenseGemmQuery

    functional = functional_mxfp8_quantization(
        query, BlockscaledConfig(mode="quantized")
    )
    return DenseGemmQuery(
        recipe=query.recipe,
        entry_point="gemm.blockscaled.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=query.num_tokens,
        allow_bf16_atomic_reduction=query.allow_bf16_atomic_reduction,
        in_features=query.padded_in_features,
        out_features=query.out_features,
        output_mode="functional" if functional else "provided",
        alpha_mode="unit" if functional else "tensor",
        expected_m=expected_m,
        codegen=query.codegen,
        autotune_effort=query.autotune_effort,
    )


def quantized_expected_m(query):
    return (
        query.num_tokens
        if query.recipe == "mxfp8"
        and query.expected_m is None
        and query.num_tokens >= MXFP8_PREFILL_MIN_ROWS
        else query.expected_m
    )


def _validate_query(query, device):
    if not isinstance(query, BlockscaledQuery) or query.recipe not in (
        "nvfp4",
        "mxfp4",
        "mxfp8",
        "iq2_xs",
        "iq2_xxs",
        "q8_0",
    ):
        raise ValueError(
            "packed BF16 execution requires NVFP4, MXFP8, or IQ2_XS weights"
        )
    if type(query.allow_bf16_atomic_reduction) is not bool:
        raise TypeError("packed BF16 atomic reduction permission must be bool")
    if not query.allow_bf16_atomic_reduction and query.recipe != "mxfp8":
        raise ValueError("FP32 split-K reduction is qualified for MXFP8 only")
    if query.source_activation not in ("identity", "swiglu_bf16"):
        raise ValueError("unsupported packed source activation")
    if query.source_activation == "swiglu_bf16" and (
        query.recipe != "nvfp4"
        or not query.source_contiguous
        or not query.source_aligned
    ):
        raise ValueError(
            "rounded SwiGLU requires contiguous aligned BF16 gate-first NVFP4 input"
        )
    if any(
        type(value) is not int or value <= 0
        for value in (
            query.num_tokens,
            query.in_features,
            query.padded_in_features,
            query.out_features,
        )
    ):
        raise ValueError("packed call dimensions must be positive integers")
    if query.in_features > query.padded_in_features or query.in_features % 8:
        raise ValueError("packed logical K must be aligned and fit its stored K")
    if query.padded_in_features % (16 if query.recipe == "nvfp4" else 32):
        raise ValueError("stored K must match the weight scale group")
    if query.recipe in BLOCK_CODECS:
        if (
            query.in_features != query.padded_in_features
            or query.in_features % block_codec(query.recipe).block_weights
        ):
            raise ValueError("IQ2_XS requires unpadded K divisible by 256")
        if query.activation_mode == "quantized" or query.activation_scale_available:
            raise ValueError(
                "IQ2_XS requires BF16 activations without activation scaling"
            )
    if query.recipe == "mxfp4" and (
        query.activation_mode == "a16" or query.activation_scale_available
    ):
        raise ValueError("MXFP4 requires quantized activations without a global scale")
    if query.activation_mode not in ("auto", "a16", "quantized"):
        raise ValueError("activation mode must be auto, a16, or quantized")
    if query.output_mode not in (
        "functional",
        "provided",
    ) or query.workspace_form not in ("provided", "owned"):
        raise ValueError("unknown packed output or workspace form")
    kinds = ("multiplier", "reciprocal") if query.recipe == "nvfp4" else ("none",)
    if query.global_scale_kind not in kinds:
        raise ValueError("weight global-scale semantics do not match the recipe")
    if any(
        type(value) is not bool
        for value in (
            query.activation_scale_available,
            query.source_contiguous,
            query.source_aligned,
        )
    ):
        raise TypeError("packed availability and layout coordinates must be boolean")
    if query.expected_m is not None and (
        type(query.expected_m) is not int or query.expected_m <= 0
    ):
        raise ValueError("expected_m must be positive or None")
    if query.workspace_nbytes is not None and (
        type(query.workspace_nbytes) is not int or query.workspace_nbytes < 0
    ):
        raise ValueError("workspace limit must be nonnegative or None")
    if query.codegen != _codegen_snapshot():
        raise ValueError("packed declaration code-generation snapshot changed")
    if query.reference_rows is not None and (
        type(query.reference_rows) is not int
        or query.reference_rows < query.num_tokens
        or query.recipe != "mxfp8"
        or query.activation_mode != "a16"
        or query.source_activation != "identity"
        or query.output_partition is not None
        or query.output_mode != "provided"
        or query.workspace_form != "provided"
        or not query.source_contiguous
        or not query.source_aligned
        or query.in_features != query.padded_in_features
        or query.num_tokens < MXFP8_A16_DEQUANT_MIN_ROWS
        or query.expected_m != query.num_tokens
    ):
        raise ValueError("reference rows require exact expanded MXFP8 A16 geometry and caller storage")
    if query.output_partition is not None:
        partition = query.output_partition
        if (
            not isinstance(partition, tuple)
            or len(partition) != 3
            or any(type(value) is not int for value in partition)
        ):
            raise ValueError("output partition requires three integer row bounds")
        logical, first, end = partition
        if (
            not 0 <= first < end <= logical
            or end - first != query.out_features
            or logical % 8
        ):
            raise ValueError(
                "output partition must cover the stored rows within logical N8"
            )
        if (
            query.recipe != "mxfp8"
            or query.activation_mode != "a16"
            or query.source_activation != "identity"
            or query.output_mode != "provided"
            or query.workspace_form != "provided"
            or not query.source_contiguous
            or not query.source_aligned
            or query.in_features != query.padded_in_features
            or query.num_tokens < MXFP8_A16_DEQUANT_MIN_ROWS
            or query.expected_m != query.num_tokens
        ):
            raise ValueError(
                "output partitions require exact-M MXFP8 A16 with M>=128, unpadded K, "
                "contiguous aligned BF16 source and caller-provided output/workspace"
            )


def _automatic_a16(query, device):
    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.in_features == query.padded_in_features
        and query.in_features % 32 == 0
        and query.out_features % 8 == 0
        and query.source_contiguous
        and query.source_aligned
        and query.num_tokens <= 8
    )


def _tc_gemv_default_config(query):
    sk = mxfp8_a16_tc_gemv_splits(query)[0]
    chunks_per_split = (query.padded_in_features // 64) // sk
    warps = 2 if chunks_per_split <= 4 else 4
    return BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=sk,
        mma_warps=warps,
        a16_backend="tc_gemv",
    )


def _default_config(query, device):
    if query.activation_mode == "quantized" or query.recipe == "mxfp4":
        return BlockscaledConfig(mode="quantized")
    if mxfp8_a16_tc_gemv_eligible(query, device) and (
        not query.source_contiguous or query.num_tokens <= 28
    ):
        return _tc_gemv_default_config(query)
    if _automatic_a16(query, device) or (
        query.recipe == "nvfp4" and not query.activation_scale_available
    ):
        return _a16_default_config(query, device)
    if query.activation_mode == "a16" or query.recipe in BLOCK_CODECS:
        return _a16_default_config(query, device)
    return BlockscaledConfig(mode="quantized")


def _a16_default_config(query, device):
    if query.recipe == "mxfp8" or device is None:
        if _automatic_a16(query, device):
            return BlockscaledConfig(mode="a16", tile_n=128, tile_k=64, split_k=4)
        return BlockscaledConfig(mode="a16", tile_n=64, tile_k=64, split_k=1)
    m, n, k = query.num_tokens, query.out_features, query.in_features
    sms = device.sm_count
    iq2 = query.recipe in ("iq2_xs", "iq2_xxs")
    if query.recipe in BLOCK_CODECS and m <= 8:
        # SIMT avoids tile staging for N8 packing and low-reuse GEMVs.
        if n % 128 or (m <= 2 and ((iq2 and n >= k) or k <= 1024)):
            rows = max(1, m // 4) if n % 128 else 1 << (m - 1).bit_length()
            return BlockscaledConfig(
                mode="a16",
                tile_m=rows,
                tile_n=4,
                tile_k=256,
                split_k=1,
            )
        if n >= 128 * sms:
            return BlockscaledConfig(
                mode="a16",
                tile_m=8,
                tile_n=64,
                tile_k=256,
                split_k=1,
            )
    tile_m = 16 if iq2 else max(16, min(64, 1 << (m.bit_length() - 1)))
    if query.recipe == "nvfp4" and m > 16 and (n + 127) // 128 >= sms / 2:
        tile_m = 32
    rows = (m + tile_m - 1) // tile_m
    wide = rows * ((n + 127) // 128) >= sms / 2
    tile_n = (
        128
        if (
            query.recipe == "nvfp4"
            or (m > 16 and (iq2 or n % 128 or wide))
            or (query.recipe == "q8_0" and n >= k)
        )
        else 64
    )
    tile_k = (128 if m <= 16 else 256) if iq2 else 64
    grid = rows * ((n + tile_n - 1) // tile_n)
    splits = [1]
    if grid < sms:
        for split in (2, 4, 8):
            workspace = split * m * n * 4
            if k // split >= 512 and (
                query.workspace_nbytes is None or workspace <= query.workspace_nbytes
            ):
                splits.append(split)
    # Extra partitions must offset their partial-output and reduction overhead.
    reduction_penalty = 0.005 if iq2 else 0.025
    split_k = min(
        splits,
        key=lambda split: (
            ((grid * split + sms - 1) // sms) / split + reduction_penalty * (split - 1)
        ),
    )
    if query.recipe == "nvfp4" and m <= 16 and split_k == 1:
        tile_k = 128
    return BlockscaledConfig(
        mode="a16",
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        split_k=split_k,
    )


# The A16 warp-MMA kernel converts each MXFP8 weight tile per 16-row M tile, which
# caps it near 150 TFLOPS on SM120 (BF16 GEMM ~420). From this many rows a prepared
# A16 call expands the weight into caller scratch once and runs a BF16 GEMM instead.
MXFP8_A16_DEQUANT_MIN_ROWS = 128
# The expanded weight lives in shared caller scratch; larger weights (e.g. an
# A16 MXFP8 LM head) keep the warp-MMA lowering instead of reserving it.
MXFP8_A16_DEQUANT_MAX_BYTES = 256 << 20
# The packed A16 backend keeps the warp-MMA lowering at every row count. A
# 2026-11-10 TP9 K3.1 audit measured it 9-51% ahead of the expanded lowering on
# 7 of 11 block-scaled shapes in the 128-row verification bucket, and 2.2-2.6x
# behind in the 4,608-row prefill bucket where the BF16 expansion is amortized.
# Default-tier searches therefore race the packed backend up to this row count
# and keep it audit-only above it.
MXFP8_A16_PACKED_MAX_ROWS = 512


def mxfp8_a16_dequant(query, config):
    """Whether an A16 MXFP8 plan carries the expanded-weight lowering.

    It needs the caller-provided workspace (a plan-owned copy per layer would
    duplicate the weight in BF16), an unpadded K and a BF16 weight that fits both
    the caller's workspace limit and MXFP8_A16_DEQUANT_MAX_BYTES.
    """
    limit = MXFP8_A16_DEQUANT_MAX_BYTES
    if query.workspace_nbytes is not None:
        limit = min(limit, query.workspace_nbytes)
    return (
        query.recipe == "mxfp8"
        and config.mode == "a16"
        and config.a16_backend == "auto"
        and query.workspace_form == "provided"
        and query.num_tokens >= MXFP8_A16_DEQUANT_MIN_ROWS
        and query.in_features <= query.padded_in_features
        and query.in_features % 16 == 0
        and (
            query.in_features == query.padded_in_features
            or (query.output_partition is None and query.reference_rows is None)
        )
        and (
            query.out_features
            if query.output_partition is None
            else query.output_partition[0]
        )
        * query.in_features
        * 2
        <= limit
    )


def functional_mxfp8_quantization(query, config):
    return (
        query.recipe == "mxfp8"
        and config.mode == "quantized"
        and query.output_mode == "functional"
        and query.workspace_form == "owned"
    )


def effective_a16_config(query, config):
    return (
        config.tile_n,
        config.tile_k,
        min(config.split_k, (query.in_features + config.tile_k - 1) // config.tile_k),
    )


def mxfp8_a16_tc_gemv_eligible(query, device):
    from ._mxfp8_tc_gemv import MXFP8_TC_GEMV_MAX_ROWS

    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.recipe == "mxfp8"
        and query.num_tokens <= MXFP8_TC_GEMV_MAX_ROWS
        and query.in_features % 16 == 0
        and query.padded_in_features % 64 == 0
        and query.out_features % 8 == 0
        and query.source_aligned
        and query.output_partition is None
        and query.reference_rows is None
    )


def mxfp8_a16_tc_gemv_splits(query):
    from ._mxfp8_tc_gemv import mxfp8_tc_gemv_workspace_bytes

    n_blocks = (query.out_features + 15) // 16
    chunks = query.padded_in_features // 64
    cands = []
    if n_blocks >= 48 or chunks <= 2:
        cands.append(1)
    for sk in (2, 4, 7, 8, 16):
        if chunks % sk != 0:
            continue
        if query.workspace_nbytes is not None:
            needed = mxfp8_tc_gemv_workspace_bytes(
                query.num_tokens, query.out_features, sk
            )
            if query.workspace_nbytes < needed:
                continue
        if (
            64 <= n_blocks * sk <= 448
            or (sk == 2 and n_blocks <= 224)
            or (sk == 7 and query.num_tokens >= 17 and n_blocks <= 224)
        ):
            cands.append(sk)
    if not cands:
        cands.append(1)
    return tuple(cands)


def _validate_config(query, config, device):
    if not isinstance(config, BlockscaledConfig) or config.mode not in (
        "a16",
        "quantized",
    ):
        raise ValueError("invalid packed precision configuration")
    if type(config.fuse_swiglu) is not bool or (
        config.fuse_swiglu
        and (query.source_activation != "swiglu_bf16" or config.mode != "quantized")
    ):
        raise ValueError(
            "fused SwiGLU packing requires a rounded SwiGLU quantized projection"
        )
    if query.activation_mode != "auto" and config.mode != query.activation_mode:
        raise ValueError("configuration conflicts with caller activation precision")
    if query.output_partition is not None or query.reference_rows is not None:
        if not mxfp8_a16_dequant(query, config):
            raise ValueError(
                "output partitions require the expanded BF16 MXFP8 A16 lowering"
            )
        if query.workspace_nbytes is not None:
            from ._preparation import _workspace_bytes

            if query.workspace_nbytes < _workspace_bytes(query, config, device):
                raise ValueError(
                    "caller workspace is too small for the logical output extent"
                )
    if config.a16_backend not in ("auto", "packed", "tc_gemv") or (
        config.a16_backend != "auto"
        and (config.mode != "a16" or query.recipe != "mxfp8")
    ):
        raise ValueError("explicit packed A16 backend requires MXFP8 A16 execution")
    if config.a16_backend == "tc_gemv":
        from ._mxfp8_tc_gemv import mxfp8_tc_gemv_workspace_bytes

        if not mxfp8_a16_tc_gemv_eligible(query, device):
            raise ValueError("MXFP8 TC-GEMV A16 backend is ineligible for this query")
        if (
            config.tile_m not in (None, 16)
            or config.tile_n != 16
            or config.tile_k != 64
            or type(config.split_k) is not int
            or config.split_k not in (1, 2, 4, 7, 8, 16)
            or (query.padded_in_features // 64) % config.split_k != 0
            or type(config.mma_warps) is not int
            or config.mma_warps not in (2, 4, 8)
            or config.dense_config is not None
        ):
            raise ValueError("invalid MXFP8 TC-GEMV A16 configuration")
        if query.workspace_nbytes is not None:
            needed = mxfp8_tc_gemv_workspace_bytes(
                query.num_tokens, query.out_features, config.split_k
            )
            if query.workspace_nbytes < needed:
                raise ValueError("caller workspace is too small for MXFP8 TC-GEMV split-K")
        return
    if config.dense_config is not None:
        if config.mode != "quantized" or query.recipe not in (
            "nvfp4",
            "mxfp4",
            "mxfp8",
        ):
            raise ValueError("dense_config requires quantized FP4 or FP8 execution")
        from b12x.gemm._tuning import TUNING as DENSE_TUNING

        inner = quantized_query(query, expected_m=quantized_expected_m(query))
        DENSE_TUNING.validate_query(inner, device)
        DENSE_TUNING.validate_config(
            inner, DENSE_TUNING.decode_config(config.dense_config), device
        )
    if query.recipe in BLOCK_CODECS and config.mode != "a16":
        raise ValueError("IQ2_XS supports only A16 execution")
    if config.mma_warps is not None and not (
        type(config.mma_warps) is int
        and config.mma_warps in (2, 4)
        and config.mode == "a16"
        and query.recipe == "mxfp8"
        and config.tile_m in (None, 16)
    ):
        raise ValueError(
            "explicit compute warps require two- or four-warp MXFP8 A16 M16 execution"
        )
    if config.mode == "a16":
        if query.recipe == "mxfp4":
            raise ValueError("MXFP4 does not support A16 execution")
        simt = query.recipe in BLOCK_CODECS and config.tile_n == 4
        row_tiles = (
            (1, 2, 4, 8)
            if simt
            else (8, 16, 32, 64)
            if query.recipe in BLOCK_CODECS
            else (16, 32, 64)
        )
        if (
            (simt and config.tile_m is None)
            or config.tile_m is not None
            and (type(config.tile_m) is not int or config.tile_m not in row_tiles)
        ):
            raise ValueError("invalid A16 row tile")
        if query.recipe == "mxfp8" and config.tile_m not in (None, 16):
            raise ValueError("MXFP8 A16 requires a 16-row tile")
        if not simt and config.tile_m == 8 and config.split_k != 1:
            raise ValueError("transposed IQ2_XS does not support split-K")
        if (
            type(config.tile_n) is not int
            or config.tile_n
            not in (
                (4,)
                if simt
                else (32, 64, 128)
                if query.recipe == "mxfp8"
                else (64, 128)
            )
            or type(config.tile_k) is not int
            or config.tile_k
            not in (
                (256,)
                if simt
                else (64, 128, 256)
                if query.recipe in ("iq2_xs", "iq2_xxs", "q8_0", "nvfp4", "mxfp8")
                else (64, 128)
            )
            or type(config.split_k) is not int
            or config.split_k not in ((1,) if simt else (1, 2, 4, 8, 16))
        ):
            raise ValueError("invalid A16 launch geometry")
        if query.padded_in_features % 32 or query.out_features % 8:
            raise ValueError("A16 requires stored K32 and N8")
        if device is None or device.compute_capability not in ((12, 0), (12, 1)):
            raise ValueError("A16 requires SM120/SM121")
        if not query.source_contiguous or not query.source_aligned:
            raise ValueError("A16 requires contiguous 16-byte-aligned source storage")
        if query.workspace_nbytes is not None and query.output_partition is None:
            split = effective_a16_config(query, config)[2]
            needed = (
                split * query.num_tokens * query.out_features * 4 if split > 1 else 0
            )
            if query.workspace_nbytes < needed:
                raise ValueError("caller workspace is too small for A16 split-K")
    else:
        if any(
            value is not None
            for value in (config.tile_m, config.tile_n, config.tile_k, config.split_k)
        ):
            raise ValueError("quantized execution has no A16 launch knobs")
        if query.padded_in_features % (256 if query.recipe == "mxfp4" else 128):
            raise ValueError(
                "quantized execution requires K256 for MXFP4 or K128 otherwise"
            )
        if query.workspace_nbytes is not None:
            from ._preparation import _workspace_bytes

            needed = _workspace_bytes(query, config, device)
            if query.workspace_nbytes < needed:
                raise ValueError(
                    "caller workspace is too small for quantized execution"
                )
        if not functional_mxfp8_quantization(query, config):
            if query.out_features % 8:
                raise ValueError("workspace quantization requires N8")
            if not query.source_contiguous or not query.source_aligned:
                raise ValueError(
                    "workspace quantization requires contiguous aligned source storage"
                )
        if query.recipe == "nvfp4" and not query.activation_scale_available:
            raise ValueError("quantized NVFP4 requires the caller's activation scale")
        if query.recipe == "mxfp8" and query.activation_scale_available:
            raise ValueError("MXFP8 does not use an activation global scale")


def _tuning_parameters(query, device):
    dense_configs = (None,)
    if (
        query.recipe in ("nvfp4", "mxfp4", "mxfp8")
        and query.activation_mode != "a16"
        and query.autotune_effort != "off"
    ):
        from b12x.gemm._tuning import TUNING as DENSE_TUNING

        try:
            _validate_config(query, BlockscaledConfig(mode="quantized"), device)
        except ValueError:
            pass
        else:
            inner = quantized_query(query, expected_m=quantized_expected_m(query))
            dense_configs += tuple(
                DENSE_TUNING.config_payload(config)
                for _, config in DENSE_TUNING.choices(inner, device)
            )

    expanded = mxfp8_a16_dequant(query, BlockscaledConfig(mode="a16"))
    tc_gemv = mxfp8_a16_tc_gemv_eligible(query, device)
    tc_splits = mxfp8_a16_tc_gemv_splits(query) if tc_gemv else ()

    def eligible(parameters):
        if (
            expanded
            and parameters["mode"] == "a16"
            and parameters["a16_backend"] == "auto"
        ):
            return (
                parameters["tile_m"],
                parameters["tile_n"],
                parameters["tile_k"],
                parameters["split_k"],
                parameters["mma_warps"],
            ) == (16, 64, 64, 1, 4)
        if parameters["mode"] != "a16":
            return True
        if parameters["a16_backend"] == "tc_gemv":
            if not (
                tc_gemv
                and parameters["tile_m"] == 16
                and parameters["tile_n"] == 16
                and parameters["tile_k"] == 64
                and parameters["split_k"] in tc_splits
            ):
                return False
            chunks_per_split = (query.padded_in_features // 64) // parameters["split_k"]
            if chunks_per_split <= 4:
                return parameters["mma_warps"] in (2, 4)
            return parameters["mma_warps"] in (4, 8)
        if parameters["tile_n"] == 16 or parameters["mma_warps"] == 8 or parameters["split_k"] == 7:
            return False
        if parameters["tile_n"] == 32 and not (
            query.recipe == "mxfp8"
            or query.recipe == "q8_0"
            and query.num_tokens <= 32
            and parameters["tile_m"] == 16
        ):
            return False
        if parameters["tile_n"] == 4:
            return (
                query.recipe in BLOCK_CODECS
                and parameters["tile_m"] in (1, 2, 4, 8)
                and parameters["tile_k"] == 256
                and parameters["split_k"] == 1
            )
        if parameters["tile_m"] == 8:
            return query.recipe in BLOCK_CODECS and parameters["split_k"] == 1
        return (
            parameters["tile_m"] in (16, 32, 64)
            and parameters["tile_k"]
            in (
                (64, 128, 256)
                if query.recipe in ("iq2_xs", "iq2_xxs", "q8_0", "nvfp4", "mxfp8")
                else (64, 128)
            )
            and (parameters["tile_m"] == 16 or query.recipe != "mxfp8")
        )

    def row_padding(parameters):
        return (
            parameters["mode"] != "a16"
            or parameters["tile_m"] <= max(16, query.num_tokens)
            or (
                query.recipe == "nvfp4"
                and parameters["tile_m"] == 32
                and query.num_tokens > 16
                and device is not None
                and (query.out_features + 127) // 128 >= device.sm_count / 2
            )
        )

    def narrow_output(parameters):
        return (
            parameters["mode"] != "a16"
            or parameters["tile_n"] != 128
            or query.out_features > 64
            or query.recipe == "nvfp4"
            or (query.recipe == "mxfp8" and _automatic_a16(query, device))
            or (query.recipe in BLOCK_CODECS and query.num_tokens > 16)
            or (query.recipe == "q8_0" and query.out_features >= query.in_features)
        )

    def expanded_a16(parameters):
        # The expanded BF16 lowering pays off once the GEMM is compute bound;
        # on verification-sized rows the packed warp-MMA kernel is the faster
        # choice, so admit it to the default search there instead of hiding it
        # behind audit-only pruning.
        return (
            parameters["a16_backend"] in ("auto", "tc_gemv")
            or query.num_tokens <= MXFP8_A16_PACKED_MAX_ROWS
        )

    def dense_tile_n(parameters):
        dense = parameters["dense_config"]
        return dense is None or dense["tile_n"] != 16

    def prefer_tc_gemv(parameters):
        # Single-launch TC-GEMV streams MXFP8 weights once directly from DRAM
        # without separate activation quantization or SplitKReduce, beating
        # quantized/A16 dense GEMMs under cold-DRAM decode/draft replay (M <= 28)
        # even when hot-L2 single-layer autotuning favors dense GEMM.
        return (
            not tc_gemv
            or query.num_tokens > 28
            or query.activation_mode == "quantized"
            or (
                parameters["mode"] == "a16"
                and parameters["a16_backend"] == "tc_gemv"
            )
        )

    a16_backends = ("auto",)
    if expanded:
        a16_backends = (*a16_backends, "packed")
    if tc_gemv:
        a16_backends = (*a16_backends, "tc_gemv")

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "mode": ("quantized",)
            if query.recipe == "mxfp4"
            else ("a16",)
            if query.recipe in BLOCK_CODECS
            else ("a16", "quantized")
            if query.activation_mode == "auto"
            else (query.activation_mode,),
            "mma_warps": (
                (2, 4, 8) if tc_gemv else (2, 4)
            )
            if query.recipe == "mxfp8"
            else (None,),
            "dense_config": dense_configs,
            "fuse_swiglu": (False, True)
            if query.source_activation == "swiglu_bf16"
            else (False,),
            "a16_backend": ("auto",) if query.output_partition is not None else a16_backends,
        },
        predicates=(
            eligible,
            lambda parameters: (
                parameters["mode"] != "a16"
                or parameters["tile_n"] != 4
                or query.num_tokens <= 8
            ),
        ),
        autotune_effort=query.autotune_effort,
        efficiency_predicates=(
            row_padding,
            narrow_output,
            expanded_a16,
            dense_tile_n,
            prefer_tc_gemv,
        ),
    )


def _equivalence(query, device, config):
    if config.mode == "quantized":
        dense = config.dense_config
        if dense is None and query.recipe in ("nvfp4", "mxfp4", "mxfp8"):
            from b12x.gemm._tuning import TUNING as DENSE_TUNING

            inner = quantized_query(query, expected_m=quantized_expected_m(query))
            dense = DENSE_TUNING.config_payload(
                DENSE_TUNING.default_config(inner, device)
            )
        return {
            "mode": "quantized",
            "fuse_swiglu": config.fuse_swiglu,
            "dense_config": None if dense is None else dense.to_dict(),
        }
    if config.a16_backend == "tc_gemv":
        from ._mxfp8_tc_gemv import effective_mxfp8_tc_gemv_warps

        return {
            "mode": "a16",
            "backend": "tc_gemv",
            "split_k": config.split_k,
            "warps": effective_mxfp8_tc_gemv_warps(
                query.padded_in_features, config.split_k, config.mma_warps or 8
            ),
        }
    if mxfp8_a16_dequant(query, config):
        return {"mode": "a16", "backend": "dequant"}
    n, k, split = effective_a16_config(query, config)
    return {
        "mode": "a16",
        "tile_m": config.tile_m or 16,
        "tile_n": n,
        "tile_k": k,
        "split_k": split,
        "mma_warps": (config.mma_warps or 4) if query.recipe == "mxfp8" else None,
    }


TUNING = TuningContract(
    component_id="gemm.blockscaled_precision",
    query_schema_version=25,
    config_schema_version=27,
    query_fields=frozenset(BlockscaledQuery.__dataclass_fields__),
    config_fields=frozenset(BlockscaledConfig.__dataclass_fields__),
    encode_query=lambda query: {
        name: getattr(query, name)
        for name in query.__dataclass_fields__
        if (name != "output_partition" or query.output_partition is not None)
        and (name != "reference_rows" or query.reference_rows is not None)
    },
    encode_config=BlockscaledConfig.to_dict,
    decode_config=BlockscaledConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    candidate_contract_version=59,
    knobs=(
        Knob(
            name="mode", values=("a16", "quantized"), binding=ParameterBinding.COMPILE
        ),
        Knob(
            name="tile_m",
            values=(1, 2, 4, 8, 16, 32, 64),
            when=FrozenMapping({"mode": "a16"}),
        ),
        Knob(
            name="tile_n",
            values=(4, 16, 32, 64, 128),
            when=FrozenMapping({"mode": "a16"}),
        ),
        Knob(name="tile_k", values=(64, 128, 256), when=FrozenMapping({"mode": "a16"})),
        Knob(
            name="split_k", values=(1, 2, 4, 7, 8, 16), when=FrozenMapping({"mode": "a16"})
        ),
        Knob(
            name="mma_warps",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"mode": "a16"}),
        ),
        Knob(
            name="a16_backend",
            values=("auto",),
            when=FrozenMapping({"mode": "a16"}),
            otherwise="auto",
        ),
        Knob(
            name="fuse_swiglu",
            values=(False,),
            when=FrozenMapping({"mode": "quantized"}),
            otherwise=False,
        ),
        Knob(
            name="dense_config",
            values=(None,),
            when=FrozenMapping({"mode": "quantized"}),
        ),
    ),
    parameters=_tuning_parameters,
    equivalence_key=_equivalence,
)


@dataclass(frozen=True, kw_only=True)
class FixedBlockscaledQuery:
    """Fixed kernel recipe with bounded dynamic M when expected_m is None."""

    recipe: str
    call_kind: str
    max_rows: int
    in_features: int
    padded_in_features: int
    out_features: int
    input_dtype: str
    output_dtype: str
    expected_m: int | None
    alpha_mode: str | None = None
    source_scale_form: str | None = None
    codegen: FrozenMapping | None = None

    def __post_init__(self):
        if self.alpha_mode is None:
            object.__setattr__(
                self, "alpha_mode", "tensor" if self.recipe == "tensor_fp8" else "unit"
            )
        if self.source_scale_form is None:
            form = (
                "none"
                if self.call_kind == "packed"
                and (self.recipe == "tensor_fp8" or self.input_dtype == "float16")
                else "block"
                if self.recipe == "block_fp8"
                else "swizzled"
            )
            object.__setattr__(self, "source_scale_form", form)
        object.__setattr__(
            self,
            "codegen",
            _codegen_snapshot()
            if self.codegen is None
            else FrozenMapping(self.codegen),
        )


def _validate_fixed_query(query, device):
    if not isinstance(query, FixedBlockscaledQuery):
        raise TypeError("query must be FixedBlockscaledQuery")
    if query.codegen != _codegen_snapshot():
        raise ValueError("fixed packed code-generation snapshot changed")
    if (
        min(query.max_rows, query.in_features, query.out_features) <= 0
        or (query.expected_m is not None and query.expected_m <= 0)
        or query.padded_in_features < query.in_features
        or query.output_dtype not in ("bfloat16", "float16")
        or query.alpha_mode not in ("unit", "tensor")
    ):
        raise ValueError("invalid fixed blockscaled metadata")
    if query.call_kind == "serialized":
        if (
            query.recipe not in ("nvfp4", "mxfp4", "block_fp8")
            or query.in_features != query.padded_in_features
            or query.in_features % (256 if query.recipe == "mxfp4" else 128)
            or query.out_features % (128 if query.recipe == "block_fp8" else 8)
        ):
            raise ValueError("unsupported serialized blockscaled recipe or geometry")
        dtype = "float8_e4m3fn" if query.recipe == "block_fp8" else "uint8"
        if query.input_dtype != dtype:
            raise ValueError("serialized values do not match the operand recipe")
    elif query.call_kind == "packed":
        if query.padded_in_features % 128:
            raise ValueError("packed weights require stored K128")
        if query.recipe == "tensor_fp8":
            if query.input_dtype != "float8_e4m3fn":
                raise ValueError("tensor-FP8 requires prequantized E4M3 activations")
            if query.alpha_mode != "tensor":
                raise ValueError("tensor-FP8 requires its combined scale tensor")
        elif query.recipe == "mxfp8":
            if query.input_dtype not in ("float16", "float8_e4m3fn"):
                raise ValueError("BF16 packed MXFP8 belongs to the precision contract")
            if query.input_dtype == "float16" and query.output_dtype != "float16":
                raise ValueError("plain packed MXFP8 preserves source dtype")
            if query.alpha_mode != "unit":
                raise ValueError("packed MXFP8 has no global output scale")
        else:
            raise ValueError("packed NVFP4 belongs to the BF16 precision contract")
    else:
        raise ValueError("native 3D operands belong to the native GEMM contract")
    if query.source_scale_form not in ("none", "swizzled", "mma", "compact", "block"):
        raise ValueError("unknown activation scale storage form")


FIXED_TUNING = replace(
    make_fixed_contract(
        component_id="gemm.blockscaled.fixed",
        query_type=FixedBlockscaledQuery,
        backend="cutedsl",
    ),
    query_schema_version=22,
    validate_query=_validate_fixed_query,
)
