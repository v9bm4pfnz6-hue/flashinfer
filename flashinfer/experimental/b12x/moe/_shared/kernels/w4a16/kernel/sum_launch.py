"""W4A16 top-k reduction compilation and launch bindings."""

from __future__ import annotations

from cutlass.cutlass_dsl import Int32
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import compile as b12x_compile
import cuda.bindings.driver as cuda
from b12x._lib.utils.device import current_cuda_stream
import cutlass.cute as cute
import cutlass
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.program_cache import register_program_cache
from dataclasses import replace
import torch
from b12x.moe._shared.kernels.w4a16.kernel.config import (
    _FP32_TOPK_WEIGHTS,
    _cutlass_element_dtype,
)
from b12x.moe._shared.kernels.w4a16.kernel.sum import W4A16TopKSumKernel
from b12x.moe._shared.kernels.w4a16.kernel.types import W4A16TopKSumCompileResult


_SUM_CACHE: dict[tuple, W4A16TopKSumCompileResult] = {}

register_program_cache(_SUM_CACHE)


def _output_pointer_dtype(dtype: torch.dtype):
    types = {
        torch.float32: cutlass.Float32,
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
    }
    if dtype not in types:
        raise TypeError("top-k sum output requires FP32, FP16 or BF16 storage")
    return types[dtype]


def compile_w4a16_topk_sum(
    *,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str = "bf16",
    full_rotation: bool = False,
    intermediate_hadamard: bool = False,
    num_experts: int = 0,
    route_num_experts: int = 0,
    route_ids_dtype: torch.dtype = torch.int32,
    use_expert_map: bool = False,
    broadcast_svh: bool = False,
    float32_output: bool = False,
    apply_topk_weights: bool | None = None,
    output_dtype: torch.dtype | None = None,
    fused_sum_fp32_input: bool = False,
) -> W4A16TopKSumCompileResult:
    cutlass_dtype = _cutlass_element_dtype(element_dtype)
    fused_sum_fp32_input = bool(fused_sum_fp32_input)
    default_output = (
        torch.float32
        if full_rotation or float32_output
        else torch.float16
        if element_dtype == "fp16"
        else torch.bfloat16
    )
    output_dtype = default_output if output_dtype is None else output_dtype
    output_pointer_dtype = _output_pointer_dtype(output_dtype)
    if not full_rotation and output_dtype != default_output:
        raise ValueError(
            "ordinary top-k sum output must preserve its accumulation contract"
        )
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("top-k route expert ids must be int32 or int64")
    if apply_topk_weights is None:
        apply_topk_weights = _FP32_TOPK_WEIGHTS and not full_rotation
    apply_topk_weights = bool(apply_topk_weights)
    route_cutlass_dtype = (
        cutlass.Int32 if route_ids_dtype == torch.int32 else cutlass.Int64
    )
    cache_key = (
        "w4a16_topk_sum",
        element_dtype,
        topk,
        hidden_size,
        bool(full_rotation),
        bool(intermediate_hadamard),
        None if full_rotation else int(num_experts),
        None if full_rotation else int(route_num_experts),
        str(route_ids_dtype),
        bool(use_expert_map),
        bool(broadcast_svh),
        bool(float32_output),
        apply_topk_weights,
        str(output_dtype),
        fused_sum_fp32_input,
    )
    cached = _SUM_CACHE.get(cache_key)
    if cached is not None:
        return attach_programs(
            replace(
                cached,
                num_experts=int(num_experts),
                route_num_experts=int(route_num_experts),
            ),
            cached,
        )

    fc2_fake = make_ptr(
        cutlass.Float32 if fused_sum_fp32_input else cutlass_dtype,
        16,
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    # Typed caller outputs may be contiguous slices with only element alignment.
    output_alignment = 2 if full_rotation and output_dtype != torch.float32 else 16
    output_fake = make_ptr(
        output_pointer_dtype, 16, cute.AddressSpace.gmem, assumed_align=output_alignment
    )
    topk_weights_fake = make_ptr(
        cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    route_ids_align = 4 if route_ids_dtype == torch.int32 else 8
    route_ids_fake = make_ptr(
        route_cutlass_dtype,
        route_ids_align,
        cute.AddressSpace.gmem,
        assumed_align=route_ids_align,
    )
    expert_map_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    svh_fake = make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16)
    kernel = W4A16TopKSumKernel(
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        num_experts=num_experts,
        route_num_experts=route_num_experts,
        use_expert_map=use_expert_map,
        broadcast_svh=broadcast_svh,
        float32_output=float32_output,
        apply_topk_weights=apply_topk_weights,
        fused_sum_fp32_input=fused_sum_fp32_input,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = b12x_compile(
        kernel,
        fc2_fake,
        output_fake,
        topk_weights_fake,
        route_ids_fake,
        expert_map_fake,
        svh_fake,
        Int32(num_experts),
        Int32(route_num_experts),
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.topk_sum",
            6 if fused_sum_fp32_input else 5,
            cache_key,
        ),
    )
    result = W4A16TopKSumCompileResult(
        compiled=compiled,
        m=0,
        topk=topk,
        hidden_size=hidden_size,
        full_rotation=bool(full_rotation),
        intermediate_hadamard=bool(intermediate_hadamard),
        num_experts=int(num_experts),
        route_num_experts=int(route_num_experts),
        route_ids_dtype=route_ids_dtype,
        use_expert_map=bool(use_expert_map),
        broadcast_svh=bool(broadcast_svh),
        apply_topk_weights=apply_topk_weights,
        output_dtype=output_dtype,
        fused_sum_fp32_input=fused_sum_fp32_input,
    )
    attach_programs(result, compiled)
    _SUM_CACHE[cache_key] = result
    return result


def _w4a16_topk_sum_launch_flat(
    fc2_out: torch.Tensor,
    output: torch.Tensor,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str,
    stream_int: int,
    *,
    full_rotation: bool = False,
    intermediate_hadamard: bool = False,
    num_experts: int = 0,
    topk_weights: torch.Tensor | None = None,
    route_expert_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    svh_table: torch.Tensor | None = None,
    launcher: W4A16TopKSumCompileResult | None = None,
    fused_sum_fp32_input: bool = False,
) -> None:
    full_rotation = bool(full_rotation)
    intermediate_hadamard = bool(intermediate_hadamard)
    fused_sum_fp32_input = bool(fused_sum_fp32_input)
    route_ids_dtype = (
        torch.int32 if route_expert_ids is None else route_expert_ids.dtype
    )
    if num_experts and route_expert_ids is None:
        raise ValueError("top-k sum with an expert count requires route expert IDs")
    if launcher is not None and launcher.route_ids_dtype != route_ids_dtype:
        raise ValueError("prepared top-k sum route-ID dtype differs from its binding")
    if launcher is not None:
        expected_output_dtype = launcher.output_dtype
        if expected_output_dtype is None and launcher.full_rotation:
            expected_output_dtype = torch.float32
        if expected_output_dtype is not None and expected_output_dtype != output.dtype:
            raise ValueError("prepared top-k sum output dtype differs from its binding")
    route_num_experts = 0 if expert_map is None else int(expert_map.numel())
    broadcast_svh = (
        full_rotation and svh_table is not None and svh_table.numel() == hidden_size
    )
    if launcher is not None and launcher.broadcast_svh != broadcast_svh:
        raise ValueError(
            "prepared W4A16 output rotation layout differs from the bound table"
        )
    applies_weights = (
        bool(getattr(launcher, "apply_topk_weights", False))
        if launcher is not None
        else (_FP32_TOPK_WEIGHTS and not full_rotation)
    )
    if applies_weights and topk_weights is None:
        raise RuntimeError(
            "B12X_W4A16_FP32_TOPK_WEIGHTS: this top-k sum applies router weights "
            "but none were passed"
        )
    sum_kernel = launcher or compile_w4a16_topk_sum(
        m=m,
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        num_experts=num_experts,
        route_num_experts=route_num_experts,
        route_ids_dtype=route_ids_dtype,
        use_expert_map=expert_map is not None,
        broadcast_svh=broadcast_svh,
        float32_output=output.dtype == torch.float32,
        output_dtype=output.dtype if full_rotation else None,
        fused_sum_fp32_input=fused_sum_fp32_input,
    )
    # Disabled metadata operands still require their pointer type's alignment.
    # Route storage is aligned even when the caller's typed output is a slice.
    dummy_addr = fc2_out.data_ptr()
    weights_addr = dummy_addr if topk_weights is None else topk_weights.data_ptr()
    route_ids_addr = (
        dummy_addr if route_expert_ids is None else route_expert_ids.data_ptr()
    )
    expert_map_addr = dummy_addr if expert_map is None else expert_map.data_ptr()
    svh_addr = dummy_addr if svh_table is None else svh_table.data_ptr()
    route_cutlass_dtype = (
        cutlass.Int32 if route_ids_dtype == torch.int32 else cutlass.Int64
    )
    route_align = 4 if route_ids_dtype == torch.int32 else 8
    sum_kernel.compiled(
        make_ptr(
            cutlass.Float32 if fused_sum_fp32_input else _cutlass_element_dtype(element_dtype),
            fc2_out.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            _output_pointer_dtype(output.dtype),
            output.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=2 if full_rotation and output.dtype != torch.float32 else 16,
        ),
        make_ptr(
            cutlass.Float32,
            weights_addr,
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            route_cutlass_dtype,
            route_ids_addr,
            cute.AddressSpace.gmem,
            assumed_align=route_align,
        ),
        make_ptr(
            cutlass.Int32,
            expert_map_addr,
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Float16,
            svh_addr,
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        Int32(num_experts),
        Int32(route_num_experts),
        m,
        cuda.CUstream(stream_int),
    )


@torch.library.custom_op(
    "b12x::w4a16_topk_sum_launch",
    mutates_args=("output",),
)
def _w4a16_topk_sum_launch_op(
    fc2_out: torch.Tensor,
    output: torch.Tensor,
    route_expert_ids: torch.Tensor,
    num_experts: int,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str,
    stream_int: int,
) -> None:
    _w4a16_topk_sum_launch_flat(
        fc2_out=fc2_out,
        output=output,
        m=m,
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        stream_int=stream_int,
        route_expert_ids=route_expert_ids,
        num_experts=num_experts,
    )


@_w4a16_topk_sum_launch_op.register_fake
def _w4a16_topk_sum_launch_fake(
    fc2_out: torch.Tensor,
    output: torch.Tensor,
    route_expert_ids: torch.Tensor,
    num_experts: int,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str,
    stream_int: int,
) -> None:
    return None
