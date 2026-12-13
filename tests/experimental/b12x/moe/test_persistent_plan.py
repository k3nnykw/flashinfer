# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU contract and SM120 GPU preparation/parity/graph-replay tests for b12x.moe.persistent."""

from __future__ import annotations

from pathlib import Path
import types

import pytest
import torch

import b12x
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.moe import fused_moe, persistent
from b12x.preparation import (
    CompileJob,
    DeviceIdentity,
    Plan,
    PreparationSession,
    PreparedCall,
    plan_compile_jobs,
)
from b12x.preparation.types import plan_memory_requirements


def _fake_device(ordinal: int, sm_count: int = 188):
    return types.SimpleNamespace(
        ordinal=ordinal,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 0),
            sm_count=sm_count,
            product_name="rtx pro 6000 blackwell",
        ),
    )


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    cap = torch.cuda.get_device_capability(dev)
    if cap not in ((12, 0), (12, 1)):
        pytest.skip(f"requires SM120/SM121, got {cap}")
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    if sm_count < 160:
        pytest.skip(f"requires >= 160 SMs for E=384 persistent layout, got {sm_count}")
    return dev


def test_persistent_op_registered_in_b12x_api():
    meta = b12x.find_op("moe.persistent")
    assert meta is persistent.META
    assert meta.qualname == "moe.persistent"
    assert meta.api_style == "planned"
    assert "plan" in meta.entry_points
    assert "prepared_w4a8_ffn_out" in meta.entry_points
    assert "prepared_trellismx_ffn_out" in meta.entry_points


def test_persistent_custom_op_boundaries_clean():
    from tests.experimental.b12x.preparation.test_op_boundary import (
        op_boundary_violations,
    )

    persistent_dir = (
        Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/moe/persistent"
    )
    assert op_boundary_violations(persistent_dir) == []


@pytest.mark.parametrize(
    "query",
    [
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=8,
            csf_inline=False,
        ),
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=128,
            top_k=3,
            intermediate=768,
            max_rows=16,
            csf_inline=True,
            world_size=3,
        ),
        persistent.PersistentQuery(
            kind="w4a8_layer",
            num_experts=384,
            top_k=6,
            intermediate=768,
            max_rows=96,
            mode="full_tail",
            world_size=3,
        ),
        persistent.PersistentQuery(
            kind="trellismx_pre_ffn",
            num_experts=384,
            top_k=6,
            intermediate=1152,
            max_rows=8,
            mode="ffn_only",
            p8_input_mode="rp2",
            world_size=2,
        ),
        persistent.PersistentQuery(
            kind="trellismx_post_ffn",
            num_experts=384,
            top_k=6,
            intermediate=2304,
            max_rows=96,
            mode="ffn_only",
            fp16_route_output=True,
            has_shared_out=True,
            world_size=1,
        ),
    ],
)
def test_persistent_plan_compile_jobs_are_rank_invariant(query):
    assert persistent.supports(query)
    p = persistent.plan(query)
    assert isinstance(p, Plan)

    cfg = persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2)
    jobs_r0 = plan_compile_jobs(p, cfg, _fake_device(0, sm_count=188))
    jobs_r1 = plan_compile_jobs(p, cfg, _fake_device(1, sm_count=188))
    assert len(jobs_r0) == 1
    assert jobs_r0 == jobs_r1
    assert jobs_r0[0].args[-1] == CompileJob.DEVICE_ORDINAL

    mem = plan_memory_requirements(p, cfg, _fake_device(0, sm_count=188))
    assert len(mem.scratch) == 1
    assert mem.scratch[0].nbytes == persistent.workspace_nbytes_for_query(query)
    assert mem.scratch[0].alignment == 128


def test_persistent_query_validation_rejects_invalid_configs():
    assert not persistent.supports(
        persistent.PersistentQuery(kind="unknown", num_experts=384, top_k=6)
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="w4a8_ffn", num_experts=256, top_k=6, intermediate=576, max_rows=8
        )
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=8,
            mode="full_tail",
        )
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=2304,
            max_rows=8,
        )
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="trellismx_pre_ffn",
            num_experts=384,
            top_k=6,
            intermediate=1152,
            max_rows=8,
            csf_inline=True,
        )
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=16,
            inbox_max_rows=8,
        )
    )


def test_unprepared_persistent_plan_raises_when_frozen():
    p = persistent.plan(
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=8,
        )
    )
    with kernel_resolution_guard("test_unprepared"):
        with pytest.raises((KernelResolutionFrozenError, RuntimeError)):
            persistent.bind(p, workspace=torch.zeros(16, dtype=torch.uint8))


@pytest.mark.parametrize("csf_inline", [False, True])
@pytest.mark.parametrize("intermediate,m_tokens", [(576, 4), (768, 8)])
def test_w4a8_ffn_plan_prepare_parity_and_graph_replay_sm120(
    csf_inline: bool, intermediate: int, m_tokens: int
):
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        E2M1_LUT,
        ROUTED_SCALE,
        SWIGLU_LIMIT,
        _make_layer,
        _ref_ffn,
    )

    device = _require_sm120()
    layer = _make_layer(384, device, intermediate=intermediate, sh_dn_k_align=64)
    max_rows = persistent.resolve_layer_max_rows(m_tokens)
    query = persistent.PersistentQuery(
        kind="w4a8_ffn",
        num_experts=384,
        top_k=6,
        intermediate=intermediate,
        max_rows=max_rows,
        csf_inline=csf_inline,
    )
    plan = persistent.plan(
        query,
        device=device,
        override=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
    )

    y_norm = (
        torch.randn((m_tokens, 5120), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    out = torch.empty_like(y_norm)
    ws = torch.zeros(
        persistent.workspace_nbytes_for_query(query), dtype=torch.uint8, device=device
    )
    w13_rp = layer["rep"].w13_rp
    w2_rp = layer["rep"].w2_rp
    w13_sfb = layer["csf_w13_sfb"] if csf_inline else layer["rep"].w13_sfb
    w2_sfb = layer["csf_w2_sfb"] if csf_inline else layer["rep"].w2_sfb
    sh_gu_vals = layer["sh_gu_w"].weight.values
    sh_gu_scale_mma = layer["sh_gu_w"].weight.scale_mma
    sh_dn_vals = layer["sh_dn_w"].weight.values
    sh_dn_scale_mma = layer["sh_dn_w"].weight.scale_mma

    with PreparationSession(device=device) as session:
        session.prepare(
            (
                plan.request(
                    name="persistent_w4a8_ffn",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            state.bind(
                                plan=plan,
                                workspace=ws,
                                y_norm=y_norm,
                                w_router=layer["w_router"],
                                correction_bias=layer["cb"],
                                w13_rp=w13_rp,
                                w13_sfb=w13_sfb,
                                w2_rp=w2_rp,
                                w2_sfb=w2_sfb,
                                sh_gu_vals=sh_gu_vals,
                                sh_gu_scale_mma=sh_gu_scale_mma,
                                sh_dn_vals=sh_dn_vals,
                                sh_dn_scale_mma=sh_dn_scale_mma,
                                out=out,
                                routed_scaling_factor=ROUTED_SCALE,
                                swiglu_limit=SWIGLU_LIMIT,
                            )
                        ),
                        owners=(ws, y_norm, out),
                    ),
                ),
            )
        )

        with kernel_resolution_guard("test_w4a8_ffn"):
            out.zero_()
            persistent.prepared_w4a8_ffn_out(
                y_norm,
                layer["w_router"],
                layer["cb"],
                w13_rp,
                w13_sfb,
                w2_rp,
                w2_sfb,
                sh_gu_vals,
                sh_gu_scale_mma,
                sh_dn_vals,
                sh_dn_scale_mma,
                ws,
                out,
                plan.handle,
                ROUTED_SCALE,
                SWIGLU_LIMIT,
            )
            torch.cuda.synchronize(device)
            eager_out = out.clone()

            # CUDA-graph capture and replay under frozen kernel resolution.
            graph = torch.cuda.CUDAGraph()
            out.zero_()
            with torch.cuda.graph(graph):
                persistent.prepared_w4a8_ffn_out(
                    y_norm,
                    layer["w_router"],
                    layer["cb"],
                    w13_rp,
                    w13_sfb,
                    w2_rp,
                    w2_sfb,
                    sh_gu_vals,
                    sh_gu_scale_mma,
                    sh_dn_vals,
                    sh_dn_scale_mma,
                    ws,
                    out,
                    plan.handle,
                    ROUTED_SCALE,
                    SWIGLU_LIMIT,
                )
            out.zero_()
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(out, eager_out)

        ref = _ref_ffn(
            top_k=6,
            score_func="sqrtsoftplus",
            y_norm=y_norm,
            w_router=layer["w_router"],
            cb=layer["cb"],
            vcb=None,
            image_mask=None,
            num_valid_tokens=None,
            w13_raw=layer["w13_raw"],
            w13_sf=layer["w13_sf"],
            w2_raw=layer["w2_raw"],
            w2_sf=layer["w2_sf"],
            sh_gu_q=layer["sh_gu_q"],
            sh_gu_s=layer["sh_gu_s"],
            sh_dn_q=layer["sh_dn_q"],
            sh_dn_s=layer["sh_dn_s"],
            lut=E2M1_LUT.to(device),
        )
        cos = torch.nn.functional.cosine_similarity(
            eager_out.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.998, f"cosine similarity too low: {cos}"


@pytest.mark.parametrize("m_tokens", [4, 24])
def test_trellismx_persistent_plans_prepare_parity_and_graph_replay_sm120(
    m_tokens: int,
):
    from b12x.moe.fused_moe import trellismx, trellismx_p8
    from b12x.moe.fused_moe.trellismx_p8_runtime import in_tree_p8_backend
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
    from b12x.moe._shared.p8.p8_native_kernel import P8NativeTPMoE, P8TensorSource
    from tests.experimental.b12x.moe.test_trellismx_p8_dsv41_csf_e2m1 import (
        _synthetic_per_expert_v2_dense_sidecar,
    )
    from tests.experimental.b12x.moe.test_trellismx_persistent_layer import (
        _make_non_p8_layer_weights,
        _ref_router,
        _ref_shared_expert,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        ROUTED_SCALE,
        SWIGLU_LIMIT,
    )

    device = _require_sm120()
    experts, inter, topk = 384, 1152, 6
    oa = persistent.default_trellismx_oa_for_intermediate(inter)

    tensors, metadata = _synthetic_per_expert_v2_dense_sidecar(
        experts=experts, hidden=5120, intermediate=inter, world_size=2, rank=0
    )
    gen = torch.Generator(device="cpu").manual_seed(77 + m_tokens)
    suh = (
        (torch.randint(0, 2, (5120,), generator=gen, dtype=torch.int32) * 2 - 1).float()
        * (0.75 + 0.5 * torch.rand((5120,), generator=gen))
    ).to(torch.float16)
    svh = (
        (torch.randint(0, 2, (5120,), generator=gen, dtype=torch.int32) * 2 - 1).float()
        * (0.75 + 0.5 * torch.rand((5120,), generator=gen))
    ).to(torch.float16)
    tensors["gate_up_suh_fp16"] = suh
    tensors["down_svh_fp16"] = svh
    metadata["sha256_gate_up_suh_fp16"] = tensor_sha256(suh)
    metadata["sha256_down_svh_fp16"] = tensor_sha256(svh)

    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        rp2_direct_max_tokens=16,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=device,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=5120,
        intermediate=inter,
        options=opts,
    )
    dev_payload = {k: v.to(device=device) for k, v in tensors.items()}
    base_prepared = trellismx.prepare_trellismx_experts(
        dev_payload,
        metadata,
        num_experts=experts,
        hidden_size=5120,
        intermediate_size=inter,
        top_k=topk,
        device=device,
        global_intermediate_size=inter * 2,
        verify_sha256=False,
    )
    prepared_experts = trellismx_p8.attach_trellismx_p8_runtime(
        base_prepared, rt, backend=in_tree_p8_backend()
    )

    contract = persistent.describe_p8_persistent_contract(prepared_experts, m_tokens)
    assert contract is not None
    assert contract["supports_prepacked_input"] is True

    max_rows = persistent.resolve_layer_max_rows(m_tokens)
    pre_query = persistent.PersistentQuery(
        kind="trellismx_pre_ffn",
        mode="ffn_only",
        num_experts=experts,
        top_k=topk,
        intermediate=inter,
        oa=oa,
        max_rows=max_rows,
        p8_input_mode=str(contract["p8_input_mode"]),
        world_size=1,
    )
    post_query = persistent.PersistentQuery(
        kind="trellismx_post_ffn",
        mode="ffn_only",
        num_experts=experts,
        top_k=topk,
        intermediate=inter,
        oa=oa,
        max_rows=max_rows,
        fp16_route_output=bool(contract["fp16_route_output"]),
        has_shared_out=True,
        world_size=1,
    )
    pre_plan = persistent.plan(
        pre_query,
        device=device,
        override=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
    )
    post_plan = persistent.plan(
        post_query,
        device=device,
        override=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
    )
    p8_plan = fused_moe.plan_execution(
        experts=prepared_experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=m_tokens, top_k=topk),
    )

    w = _make_non_p8_layer_weights(
        num_experts=experts,
        intermediate=inter,
        oa=oa,
        device=device,
        seed=300 + m_tokens,
    )
    y_norm = (
        torch.randn((m_tokens, 5120), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    ws = torch.zeros(
        persistent.workspace_nbytes_for_query(pre_query),
        dtype=torch.uint8,
        device=device,
    )
    topk_ids = torch.zeros((m_tokens, topk), dtype=torch.int32, device=device)
    topk_w = torch.full(
        (m_tokens, topk), 1.0 / topk, dtype=torch.float32, device=device
    )
    shared_out = torch.empty((m_tokens, 5120), dtype=torch.bfloat16, device=device)
    out = torch.empty((m_tokens, 5120), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                p8_plan.request(
                    name="p8_routed",
                    prepare_call=lambda state: (
                        lambda scratch: PreparedCall(
                            run=lambda: state.run(
                                state.bind(
                                    a=y_norm,
                                    topk_ids=topk_ids,
                                    topk_weights=topk_w,
                                    output=out,
                                    scratch=scratch,
                                )
                            ),
                            owners=(scratch, y_norm, topk_ids, topk_w, out),
                        )
                    )(
                        torch.zeros(
                            state.scratch.scratch_specs()[0].nbytes,
                            dtype=torch.uint8,
                            device=device,
                        )
                    ),
                ),
                pre_plan.request(
                    name="trellismx_pre_ffn",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: None,
                        owners=(ws,),
                    ),
                ),
                post_plan.request(
                    name="trellismx_post_ffn",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: None,
                        owners=(ws,),
                    ),
                ),
            )
        )

        p8_scratch = torch.zeros(
            p8_plan.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
        )
        with kernel_resolution_guard("test_trellismx_persistent"):
            out.zero_()
            persistent.prepared_trellismx_ffn_out(
                y_norm,
                w["w_router"],
                w["cb"],
                w["sh_gu_vals"],
                w["sh_gu_scale_mma"],
                w["sh_dn_vals"],
                w["sh_dn_scale_mma"],
                ws,
                p8_scratch,
                topk_ids,
                topk_w,
                shared_out,
                out,
                pre_plan.handle,
                p8_plan.handle,
                post_plan.handle,
                ROUTED_SCALE,
                SWIGLU_LIMIT,
            )
            torch.cuda.synchronize(device)
            eager_out = out.clone()
            eager_shared = shared_out.clone()
            eager_topk_ids = topk_ids.clone()

            # CUDA-graph capture & replay under frozen kernel resolution.
            graph = torch.cuda.CUDAGraph()
            out.zero_()
            with torch.cuda.graph(graph):
                persistent.prepared_trellismx_ffn_out(
                    y_norm,
                    w["w_router"],
                    w["cb"],
                    w["sh_gu_vals"],
                    w["sh_gu_scale_mma"],
                    w["sh_dn_vals"],
                    w["sh_dn_scale_mma"],
                    ws,
                    p8_scratch,
                    topk_ids,
                    topk_w,
                    shared_out,
                    out,
                    pre_plan.handle,
                    p8_plan.handle,
                    post_plan.handle,
                    ROUTED_SCALE,
                    SWIGLU_LIMIT,
                )
            out.zero_()
            shared_out.zero_()
            topk_ids.zero_()
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(shared_out, eager_shared)
            assert torch.equal(topk_ids, eager_topk_ids)
            graph_cos = torch.nn.functional.cosine_similarity(
                out.float().reshape(-1), eager_out.float().reshape(-1), dim=0
            ).item()
            assert graph_cos > 0.99999, f"TrellisMX graph replay drift: {graph_cos}"
            torch.testing.assert_close(
                out.float(), eager_out.float(), rtol=2e-2, atol=2e-2
            )

            # Mutate input in place and verify graph replay computes fresh outputs.
            y_norm_alt = (
                torch.randn((m_tokens, 5120), dtype=torch.bfloat16, device=device)
                * 0.25
            ).contiguous()
            y_norm.copy_(y_norm_alt)
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.equal(out, eager_out)

        # Compare against unfused P8 + reference shared expert on the same routing.
        ref_ids, ref_w = _ref_router(y_norm, w["w_router"], w["cb"], top_k=topk)
        assert torch.equal(topk_ids, ref_ids)
        ref_routed = torch.empty_like(out)
        p8_ref_scratch = torch.zeros_like(p8_scratch)
        rt(y_norm, topk_w, topk_ids, out=ref_routed, scratch=p8_ref_scratch)
        ref_sh = _ref_shared_expert(
            y_norm,
            w["sh_gu_q"],
            w["sh_gu_s"],
            w["sh_dn_q"],
            w["sh_dn_s"],
            intermediate=inter,
        )
        ref_combined = (ref_routed.float() + ref_sh.float()).to(torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), ref_combined.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.999, f"TrellisMX persistent cosine similarity too low: {cos}"


def test_w4a8_persistent_custom_op_torch_compile_fullgraph_sm120():
    from b12x.quantization import mxfp8
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        ROUTED_SCALE,
        SWIGLU_LIMIT,
        _make_layer,
    )

    device = _require_sm120()
    inter, m_tokens, experts, topk = 576, 4, 384, 6
    layer = _make_layer(experts, device, intermediate=inter, sh_dn_k_align=64)
    query = persistent.PersistentQuery(
        kind="w4a8_ffn",
        num_experts=experts,
        top_k=topk,
        intermediate=inter,
        max_rows=persistent.resolve_layer_max_rows(m_tokens),
        world_size=1,
        csf_inline=False,
    )
    plan = persistent.plan(
        query,
        device=device,
        override=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
    )
    y_norm = (
        torch.randn((m_tokens, 5120), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    ws = torch.zeros(
        persistent.workspace_nbytes_for_query(query), dtype=torch.uint8, device=device
    )
    sh_gu_scale = mxfp8.dense_scale_storage(layer["sh_gu_w"].weight.scale_mma)
    sh_dn_scale = mxfp8.dense_scale_storage(layer["sh_dn_w"].weight.scale_mma)

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="w4a8_compile",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: None, owners=(ws,)
                    ),
                ),
            )
        )
        handle = plan.handle

        def _fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            persistent.prepared_w4a8_ffn_out(
                x,
                layer["w_router"],
                layer["cb"],
                layer["rep"].w13_rp,
                layer["rep"].w13_sfb,
                layer["rep"].w2_rp,
                layer["rep"].w2_sfb,
                layer["sh_gu_w"].weight.values,
                sh_gu_scale,
                layer["sh_dn_w"].weight.values,
                sh_dn_scale,
                ws,
                out,
                handle,
                ROUTED_SCALE,
                SWIGLU_LIMIT,
            )
            return out

        compiled = torch.compile(_fn, fullgraph=True)
        with kernel_resolution_guard("test_w4a8_torch_compile"):
            eager_out = _fn(y_norm)
            compiled_out = compiled(y_norm)
            torch.cuda.synchronize(device)
            assert torch.equal(compiled_out, eager_out)


def test_w4a8_layer_plan_ffn_only_sm120():
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        E2M1_LUT,
        ROUTED_SCALE,
        SWIGLU_LIMIT,
        _make_layer,
        _ref_ffn,
    )

    device = _require_sm120()
    inter, m_tokens, experts, topk = 576, 4, 384, 6
    layer = _make_layer(experts, device, intermediate=inter, sh_dn_k_align=64)
    query = persistent.PersistentQuery(
        kind="w4a8_layer",
        mode="ffn_only",
        num_experts=experts,
        top_k=topk,
        intermediate=inter,
        max_rows=persistent.resolve_layer_max_rows(m_tokens),
        world_size=1,
        csf_inline=False,
    )
    plan = persistent.plan(
        query,
        device=device,
        override=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
    )
    y_norm = (
        torch.randn((m_tokens, 5120), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    ws = torch.zeros(
        persistent.workspace_nbytes_for_query(query), dtype=torch.uint8, device=device
    )
    out = torch.empty((m_tokens, 5120), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="w4a8_layer_ffn_only",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: None, owners=(ws,)
                    ),
                ),
            )
        )
        with kernel_resolution_guard("test_w4a8_layer_ffn_only"):
            binding = persistent.bind(
                plan,
                workspace=ws,
                y_norm=y_norm,
                w_router=layer["w_router"],
                correction_bias=layer["cb"],
                w13_rp=layer["rep"].w13_rp,
                w13_sfb=layer["rep"].w13_sfb,
                w2_rp=layer["rep"].w2_rp,
                w2_sfb=layer["rep"].w2_sfb,
                sh_gu_vals=layer["sh_gu_w"].weight.values,
                sh_gu_scale_mma=layer["sh_gu_w"].weight.scale_mma,
                sh_dn_vals=layer["sh_dn_w"].weight.values,
                sh_dn_scale_mma=layer["sh_dn_w"].weight.scale_mma,
                combined_out=out,
                routed_scaling_factor=ROUTED_SCALE,
                swiglu_limit=SWIGLU_LIMIT,
            )
            persistent.run(binding)
            torch.cuda.synchronize(device)

        ref = _ref_ffn(
            top_k=topk,
            score_func="sqrtsoftplus",
            y_norm=y_norm,
            w_router=layer["w_router"],
            cb=layer["cb"],
            vcb=None,
            image_mask=None,
            num_valid_tokens=None,
            w13_raw=layer["w13_raw"],
            w13_sf=layer["w13_sf"],
            w2_raw=layer["w2_raw"],
            w2_sf=layer["w2_sf"],
            sh_gu_q=layer["sh_gu_q"],
            sh_gu_s=layer["sh_gu_s"],
            sh_dn_q=layer["sh_dn_q"],
            sh_dn_s=layer["sh_dn_s"],
            lut=E2M1_LUT.to(device),
        )
        cos = torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.998, f"w4a8_layer ffn_only cosine similarity too low: {cos}"
