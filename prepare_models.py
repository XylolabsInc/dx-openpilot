#!/usr/bin/env python3
"""Prepare openpilot driving and driver monitoring graphs for DX-M1."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


LAYER_CAUSAL_MASKS = {
    "mul_14": -40.0,
    "mul_15": -28.0,
    "mul_16": -24.0,
    "mul_17": -24.0,
    "mul_21": -22.0,
}


def fp16_to_fp32_graph(g: onnx.GraphProto) -> None:
    for i, init in enumerate(g.initializer):
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            g.initializer[i].CopyFrom(numpy_helper.from_array(arr, name=init.name))
    for lst in (g.input, g.output, g.value_info):
        for vi in lst:
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
                vi.type.tensor_type.elem_type = TensorProto.FLOAT
    for n in g.node:
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == TensorProto.FLOAT16:
                    a.i = TensorProto.FLOAT
        for a in n.attribute:
            if a.type == onnx.AttributeProto.TENSOR and a.t.data_type == TensorProto.FLOAT16:
                arr = numpy_helper.to_array(a.t).astype(np.float32)
                a.t.CopyFrom(numpy_helper.from_array(arr, name=a.t.name))
            elif a.type == onnx.AttributeProto.GRAPH:
                fp16_to_fp32_graph(a.g)


def _prune_unused_initializers(g: onnx.GraphProto) -> None:
    used = {inp for n in g.node for inp in n.input}
    kept = [init for init in g.initializer if init.name in used]
    del g.initializer[:]
    g.initializer.extend(kept)


def lower_legacy_norms(g: onnx.GraphProto) -> None:
    # [x, -x] has zero mean and variance sum(x**2) / 512. Taking the
    # first half of its scaled LayerNorm gives x / norm(x) on the NPU.
    producers = {output: node for node in g.node for output in node.output}
    constants = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    for name, value in (
        ("dx_neg", np.array([-1], dtype=np.float32)),
        ("dx_scale", np.full(1024, 512 ** -0.5, dtype=np.float32)),
        ("dx_zero", np.array([0], dtype=np.int64)),
        ("dx_half", np.array([512], dtype=np.int64)),
        ("dx_axis", np.array([1], dtype=np.int64)),
    ):
        g.initializer.append(numpy_helper.from_array(value, name))
    nodes = []
    for node in g.node:
        if node.output[0] not in {"model/div_1", "model/div_2"}:
            nodes.append(node)
            continue
        x, denom = node.input
        expand = producers[denom]
        clip = producers[expand.input[0]]
        norm = producers[clip.input[0]]
        if not (expand.op_type == "Expand" and clip.op_type == "Clip" and
                norm.op_type == "ReduceL2" and norm.input[0] == x and
                constants[norm.input[1]].tolist() == [-1] and
                constants[expand.input[1]].tolist() == [1, 512] and
                float(constants[clip.input[1]]) == 0.0):
            raise ValueError("Unexpected legacy normalization graph")
        tag = node.output[0].replace("/", "_")
        neg, pair, unit = (tag + suffix for suffix in ("_neg", "_pair", "_unit"))
        nodes.extend([
            helper.make_node("Mul", [x, "dx_neg"], [neg], name=neg),
            helper.make_node("Concat", [x, neg], [pair], axis=1, name=pair),
            helper.make_node("LayerNormalization", [pair, "dx_scale"], [unit],
                             axis=-1, epsilon=0.0, name=unit),
            helper.make_node("Slice", [unit, "dx_zero", "dx_half", "dx_axis"],
                             list(node.output), name=tag + "_slice"),
        ])
    del g.node[:]
    g.node.extend(nodes)


def prepare_driving_supercombo(src_onnx: Path, out_onnx: Path, normalize_on_host: bool = True) -> onnx.ModelProto:
    m = onnx.load(str(src_onnx))
    fp16_to_fp32_graph(m.graph)
    g = m.graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}

    legacy = "model/p_bitwise_not" in inits
    if legacy:
        lower_legacy_norms(g)
    mask_name = "model/p_bitwise_not" if legacy else "bitwise_not"
    bmask = inits[mask_name].astype(bool)
    history = 25 if legacy else 33
    masks = {"model/p_mul": -40.0} if legacy else LAYER_CAUSAL_MASKS
    for score_name, mv in masks.items():
        add_mask = np.where(bmask, np.float32(mv), np.float32(0.0)).astype(np.float32)
        g.initializer.append(numpy_helper.from_array(add_mask, name=f"dx_causal_add_mask_{score_name}"))

    g.initializer.append(numpy_helper.from_array(np.array([history - 9], dtype=np.int64), name="dx_c24"))
    g.initializer.append(numpy_helper.from_array(np.array([history], dtype=np.int64), name="dx_c33"))
    g.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.int64), name="dx_c1"))
    g.initializer.append(numpy_helper.from_array(np.array([1, 512], dtype=np.int64), name="dx_shape_1_512"))
    for w in range(9):
        g.initializer.append(numpy_helper.from_array(np.array([w], dtype=np.int64), name=f"dx_w_s{w}"))
        g.initializer.append(numpy_helper.from_array(np.array([w + 25], dtype=np.int64), name=f"dx_w_e{w}"))

    nodes = list(g.node)
    skip_nodes: set[int] = set()
    for i, n in enumerate(nodes):
        if n.op_type == "GatherND" and n.input[1] in {"val_249", "model/p_val_6"}:
            skip_nodes.update({i - 1, i + 1})
            nodes[i] = helper.make_node(
                "Slice",
                inputs=[nodes[i - 1].input[0], "dx_c24", "dx_c33", "dx_c1", "dx_c1"],
                outputs=[nodes[i + 1].output[0]],
                name="dx_slice_last9",
            )

    id_cast_rename: dict[str, str] = {}
    final_cast_src: str | None = None
    output_names = {o.name for o in g.output}
    for i, n in enumerate(nodes):
        if i in skip_nodes or n.op_type != "Cast":
            continue
        if n.input[0] == "cat_2":
            continue
        if n.output[0] == "outputs":
            final_cast_src = n.input[0]
            skip_nodes.add(i)
        elif n.output[0] not in output_names:
            id_cast_rename[n.output[0]] = n.input[0]
            skip_nodes.add(i)

    new_nodes = []
    for i, n in enumerate(nodes):
        if i in skip_nodes:
            continue
        for j, inp in enumerate(n.input):
            if inp in id_cast_rename:
                n.input[j] = id_cast_rename[inp]
            if final_cast_src and inp == final_cast_src:
                n.input[j] = "outputs"
        if final_cast_src:
            for j, out in enumerate(n.output):
                if out == final_cast_src:
                    n.output[j] = "outputs"

        if n.op_type == "ReduceMean" and n.output[0] == "mean_2":
            new_nodes.append(helper.make_node("Reshape", [n.input[0], "dx_shape_1_512"], [n.output[0]], name="dx_reshape_mean2"))
            continue
        if n.op_type == "Where" and n.input[0] == mask_name:
            score_in = n.input[2]
            new_nodes.append(helper.make_node(
                "Add", [score_in, f"dx_causal_add_mask_{score_in}"], list(n.output), name=f"dx_causal_add_{n.output[0]}"
            ))
            continue
        if n.op_type == "Gather" and n.output[0] == "index_select":
            slice_outs = []
            for w in range(9):
                sout = f"dx_desire_win_{w}"
                slice_outs.append(sout)
                new_nodes.append(helper.make_node(
                    "Slice", [n.input[0], f"dx_w_s{w}", f"dx_w_e{w}", "dx_c1", "dx_c1"], [sout], name=f"dx_desire_slice_{w}"
                ))
            new_nodes.append(helper.make_node("Concat", slice_outs, [n.output[0]], axis=1, name="dx_desire_concat"))
            continue
        new_nodes.append(n)

    del g.node[:]
    g.node.extend(new_nodes)

    # Extract pure NPU compute graph (zero-MAC ring buffers stay in host wrapper)
    prod = {o: n for n in g.node for o in n.output}
    img_boundary = "div" if normalize_on_host else "_to_copy_4"
    boundary_map = {img_boundary: "imgs", "transpose": "desire_hist", "view_2": "feat_hist"}
    if legacy:
        if not normalize_on_host:
            raise ValueError("The 25-step graph requires normalized images")
        boundary_map = {"model/div": "imgs", "transpose": "desire_hist", "transpose_1": "feat_hist"}
    boundary_set = set(boundary_map) | {"traffic_convention", "action_t"}

    needed: set[int] = set()
    visited: set[str] = set()
    queue = ["outputs"]
    while queue:
        t = queue.pop()
        if t in visited or t in boundary_set:
            continue
        visited.add(t)
        if t in prod:
            n = prod[t]
            if id(n) not in needed:
                needed.add(id(n))
                queue.extend(n.input)

    kept_nodes = []
    for n in g.node:
        if id(n) in needed:
            for j, inp in enumerate(n.input):
                if inp in boundary_map:
                    n.input[j] = boundary_map[inp]
            kept_nodes.append(n)
    del g.node[:]
    g.node.extend(kept_nodes)

    del g.input[:]
    g.input.extend([
        helper.make_tensor_value_info("imgs", TensorProto.FLOAT, [1, 24, 128, 256]),
        helper.make_tensor_value_info("desire_hist", TensorProto.FLOAT, [1, history, 8]),
        helper.make_tensor_value_info("feat_hist", TensorProto.FLOAT, [1, 24, 512] if legacy else [1, 32, 1, 512]),
        helper.make_tensor_value_info("traffic_convention", TensorProto.FLOAT, [1, 2]),
    ])
    if not legacy:
        g.input.append(helper.make_tensor_value_info("action_t", TensorProto.FLOAT, [1, 2]))
    width = next(v.type.tensor_type.shape.dim[1].dim_value for v in g.output if v.name == "outputs")
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info("outputs", TensorProto.FLOAT, [1, width])])

    _prune_unused_initializers(g)
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out_onnx))
    return m


def prepare_dmonitoring(src_onnx: Path, out_onnx: Path) -> onnx.ModelProto:
    m = onnx.load(str(src_onnx))
    fp16_to_fp32_graph(m.graph)
    g = m.graph

    skip_outs = {"_to_copy", "_to_copy_1", "div", "view", "permute", "_unsafe_view", "permute_1"}
    g.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), name="dx_dm_s0"))
    g.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.int64), name="dx_dm_e1"))
    g.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.int64), name="dx_dm_ax1"))
    init_map = {init.name: init for init in g.initializer}

    new_nodes = []
    for n in g.node:
        if n.output[0] in skip_outs:
            continue
        for j, inp in enumerate(n.input):
            if inp == "_to_copy":
                n.input[j] = "calib"
            elif inp == "permute_1":
                n.input[j] = "img_s2d"
        if n.op_type == "Gemm" and len(n.input) == 3 and list(init_map[n.input[2]].dims) == [1]:
            W = numpy_helper.to_array(init_map[n.input[1]])
            B = numpy_helper.to_array(init_map[n.input[2]])
            w2, b2 = n.input[1] + "_pad2", n.input[2] + "_pad2"
            g.initializer.append(numpy_helper.from_array(np.concatenate([W, np.zeros_like(W)], axis=0), name=w2))
            g.initializer.append(numpy_helper.from_array(np.concatenate([B, np.zeros_like(B)], axis=0), name=b2))
            out_orig = n.output[0]
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            new_nodes.append(helper.make_node("Gemm", [n.input[0], w2, b2], [out_orig + "_pad2"], name=n.name + "_pad2", **attrs))
            new_nodes.append(helper.make_node(
                "Slice", [out_orig + "_pad2", "dx_dm_s0", "dx_dm_e1", "dx_dm_ax1", "dx_dm_e1"], [out_orig], name=out_orig + "_slice1"
            ))
            continue
        new_nodes.append(n)

    del g.node[:]
    g.node.extend(new_nodes)
    del g.input[:]
    g.input.extend([
        helper.make_tensor_value_info("img_s2d", TensorProto.FLOAT, [1, 16, 240, 360]),
        helper.make_tensor_value_info("calib", TensorProto.FLOAT, [1, 3]),
    ])
    width = next(v.type.tensor_type.shape.dim[1].dim_value for v in g.output if v.name == "outputs")
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info("outputs", TensorProto.FLOAT, [1, width])])

    _prune_unused_initializers(g)
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out_onnx))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, required=True, help="Directory holding raw openpilot ONNX files")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory to save DX-M1-ready ONNX files")
    args = ap.parse_args()

    ds_src = args.src_dir / "driving_supercombo.onnx"
    ds_out = args.out_dir / "driving_supercombo_dxm1.onnx"
    dm_src = args.src_dir / "dmonitoring_model.onnx"
    dm_out = args.out_dir / "dmonitoring_model_dxm1.onnx"

    if not ds_src.exists() and not dm_src.exists():
        ap.error("No source models found")
    if ds_src.exists():
        m_ds = prepare_driving_supercombo(ds_src, ds_out, normalize_on_host=True)
        print(f"Prepared {ds_out} ({len(m_ds.graph.node)} nodes)")

    if dm_src.exists():
        m_dm = prepare_dmonitoring(dm_src, dm_out)
        print(f"Prepared {dm_out} ({len(m_dm.graph.node)} nodes)")


if __name__ == "__main__":
    main()
