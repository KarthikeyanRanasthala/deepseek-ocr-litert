#!/usr/bin/env python3
"""Deep inspector for .litertlm bundles and embedded .tflite subgraphs.

Inspects:
- LiteRT-LM container header, system metadata, and section table
- LlmMetadataProto and ExecutorMetadataProto
- Embedded TFLite flatbuffers:
  - SignatureDefs (inputs/outputs, shapes, dtypes)
  - Builtin & Custom operator histograms
  - Decoded FlexBuffers custom_options for CUSTOM "moe" ops
  - Weight tensor quantization breakdown (dtype, quantization type, block size, external buffers)
  - Largest weight tensors (to evaluate WebGPU 128 MiB / WASM 2 GiB limits)
"""

from __future__ import annotations

import argparse
import collections
import mmap
import struct
import sys
from pathlib import Path

from flatbuffers import flexbuffers
from google.protobuf import text_format
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import tflite_schema_py_generated as tfl
from litert_lm_builder.runtime.proto import executor_metadata_pb2, llm_metadata_pb2


SECTION_DTYPE_NAMES = {
    v: k for k, v in vars(schema.AnySectionDataType).items() if not k.startswith("_")
}
BUILTIN_OP_NAMES = {
    v: k for k, v in vars(tfl.BuiltinOperator).items() if not k.startswith("_")
}
TENSOR_TYPE_NAMES = {
    v: k for k, v in vars(tfl.TensorType).items() if not k.startswith("_")
}
QUANT_DETAILS_NAMES = {
    v: k for k, v in vars(tfl.QuantizationDetails).items() if not k.startswith("_")
}


def _decode_str_kv(obj) -> dict[str, str]:
    items: dict[str, str] = {}
    for j in range(obj.ItemsLength()):
        kv = obj.Items(j)
        k = kv.Key().decode("utf-8", errors="replace")
        if kv.ValueType() == schema.VData.StringValue:
            sv = schema.StringValue()
            sv.Init(kv.Value().Bytes, kv.Value().Pos)
            items[k] = sv.Value().decode("utf-8", errors="replace")
        else:
            items[k] = f"<vdata_type={kv.ValueType()}>"
    return items


def inspect_tflite_buffer(buf: memoryview, label: str, max_sigs: int = 20) -> None:
    model = tfl.Model.GetRootAs(buf, 0)
    print(f"\n  --- TFLite Graph: {label} ({len(buf) / 1e6:.2f} MB) ---")
    print(
        f"  Version={model.Version()} Subgraphs={model.SubgraphsLength()} "
        f"Buffers={model.BuffersLength()} OpCodes={model.OperatorCodesLength()} "
        f"Signatures={model.SignatureDefsLength()}"
    )

    # OpCodes table
    opcodes: list[tuple[str, str]] = []
    for i in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(i)
        bc = oc.BuiltinCode()
        if bc == 0:
            bc = oc.DeprecatedBuiltinCode()
        bname = BUILTIN_OP_NAMES.get(bc, f"OP_{bc}")
        cname = oc.CustomCode().decode("utf-8", errors="replace") if oc.CustomCode() else ""
        opcodes.append((bname, cname))

    # Signatures
    n_sigs = model.SignatureDefsLength()
    print(f"  Signatures ({n_sigs}):")
    for s_idx in range(min(n_sigs, max_sigs)):
        sig = model.SignatureDefs(s_idx)
        key = sig.SignatureKey().decode("utf-8", errors="replace")
        sg_idx = sig.SubgraphIndex()
        sg = model.Subgraphs(sg_idx)
        ins = []
        for i in range(sig.InputsLength()):
            tm = sig.Inputs(i)
            t = sg.Tensors(tm.TensorIndex())
            shape = [t.Shape(k) for k in range(t.ShapeLength())]
            tname = TENSOR_TYPE_NAMES.get(t.Type(), str(t.Type()))
            ins.append(f"{tm.Name().decode()}:{tname}{shape}")
        outs = []
        for i in range(sig.OutputsLength()):
            tm = sig.Outputs(i)
            t = sg.Tensors(tm.TensorIndex())
            shape = [t.Shape(k) for k in range(t.ShapeLength())]
            tname = TENSOR_TYPE_NAMES.get(t.Type(), str(t.Type()))
            outs.append(f"{tm.Name().decode()}:{tname}{shape}")
        # Summarize KV caches concisely if there are many inputs
        non_kv_ins = [x for x in ins if "kv_cache" not in x]
        kv_ins = [x for x in ins if "kv_cache" in x]
        non_kv_outs = [x for x in outs if "kv_cache" not in x]
        kv_outs = [x for x in outs if "kv_cache" in x]
        print(f"    [{s_idx}] {key} (subgraph {sg_idx}):")
        print(f"        inputs ({len(ins)}): {non_kv_ins}")
        if kv_ins:
            print(f"        kv_inputs ({len(kv_ins)}): first={kv_ins[0]}, last={kv_ins[-1]}")
        print(f"        outputs ({len(outs)}): {non_kv_outs}")
        if kv_outs:
            print(f"        kv_outputs ({len(kv_outs)}): first={kv_outs[0]}, last={kv_outs[-1]}")

    # Aggregate operators across all subgraphs
    op_counts: collections.Counter[str] = collections.Counter()
    custom_ops_details: list[dict] = []
    for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        for o_idx in range(sg.OperatorsLength()):
            op = sg.Operators(o_idx)
            bname, cname = opcodes[op.OpcodeIndex()]
            full = f"{bname}({cname})" if cname else bname
            op_counts[full] += 1
            if cname in ("moe", "odml.moe_experts") or "moe" in cname.lower() or bname == "CUSTOM":
                in_info = []
                for k in range(op.InputsLength()):
                    ti = op.Inputs(k)
                    if ti < 0:
                        in_info.append("<optional>")
                        continue
                    t = sg.Tensors(ti)
                    shape = [t.Shape(d) for d in range(t.ShapeLength())]
                    tname = TENSOR_TYPE_NAMES.get(t.Type(), str(t.Type()))
                    b = model.Buffers(t.Buffer())
                    ext = b.Offset() > 0 or b.Size() > 0
                    in_len = b.DataLength()
                    q = t.Quantization()
                    qdesc = ""
                    if q is not None:
                        qdt = QUANT_DETAILS_NAMES.get(q.DetailsType(), str(q.DetailsType()))
                        n_sc = q.ScaleLength()
                        if qdt != "NONE" or n_sc > 0:
                            qdesc = f" quant(scales={n_sc},qdim={q.QuantizedDimension()},details={qdt})"
                    in_info.append(
                        f"{tname}{shape}[buf={'ext:'+str(b.Size()) if ext else 'in:'+str(in_len)}]{qdesc}"
                    )
                opts = None
                if op.CustomOptionsLength() > 0:
                    raw_opts = bytes(op.CustomOptionsAsNumpy().tobytes())
                    try:
                        opts = flexbuffers.Loads(raw_opts)
                    except Exception:
                        opts = f"<raw {len(raw_opts)}B>"
                custom_ops_details.append(
                    {"subgraph": sg_idx, "op": full, "inputs": in_info, "options": opts}
                )

    print("  Operator histogram (top 25):")
    for op_name, cnt in op_counts.most_common(25):
        print(f"    {op_name:42s}: {cnt}")

    if custom_ops_details:
        print(f"  CUSTOM ops found ({len(custom_ops_details)} total); showing first 3 unique patterns:")
        seen = set()
        shown = 0
        for d in custom_ops_details:
            sig_key = (d["op"], repr(d["options"]), len(d["inputs"]))
            if sig_key in seen:
                continue
            seen.add(sig_key)
            print(f"    op={d['op']} (subgraph={d['subgraph']}) options={d['options']}")
            for idx, inp in enumerate(d["inputs"]):
                print(f"      in[{idx}]: {inp}")
            shown += 1
            if shown >= 5:
                break

    # Buffer & quantization statistics
    inline_bytes = 0
    ext_bytes = 0
    ext_count = 0
    inline_nonempty = 0
    tensor_records: list[tuple[int, str, str, list[int], str]] = []
    dtype_counts: collections.Counter[str] = collections.Counter()
    quant_kind_counts: collections.Counter[str] = collections.Counter()

    seen_bufs: set[int] = set()
    for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        for t_idx in range(sg.TensorsLength()):
            t = sg.Tensors(t_idx)
            bi = t.Buffer()
            if bi in seen_bufs:
                continue
            b = model.Buffers(bi)
            b_inline = b.DataLength()
            b_ext = b.Size() if (b.Offset() > 0 or b.Size() > 0) else 0
            if b_inline == 0 and b_ext == 0:
                continue
            seen_bufs.add(bi)
            inline_bytes += b_inline
            ext_bytes += b_ext
            if b_ext > 0:
                ext_count += 1
            if b_inline > 0:
                inline_nonempty += 1
            tname = TENSOR_TYPE_NAMES.get(t.Type(), str(t.Type()))
            dtype_counts[tname] += 1
            q = t.Quantization()
            qtag = "unquantized"
            if q is not None:
                qdt = QUANT_DETAILS_NAMES.get(q.DetailsType(), str(q.DetailsType()))
                if qdt != "NONE":
                    qtag = qdt
                    if q.DetailsType() == tfl.QuantizationDetails.BlockwiseQuantization:
                        bq = tfl.BlockwiseQuantization()
                        bq.Init(q.Details().Bytes, q.Details().Pos)
                        qtag = f"Blockwise(bs={bq.BlockSize()})"
                elif q.ScaleLength() > 0:
                    qtag = f"Affine(n_scales={q.ScaleLength()},dim={q.QuantizedDimension()})"
            quant_kind_counts[f"{tname}:{qtag}"] += 1
            shape = [t.Shape(d) for d in range(t.ShapeLength())]
            name = t.Name().decode("utf-8", errors="replace") if t.Name() else f"t{t_idx}"
            tensor_records.append((max(b_inline, b_ext), "ext" if b_ext else "inline", tname, shape, f"{name} [{qtag}]"))

    print(
        f"  Weight Buffers: inline={inline_nonempty} ({inline_bytes / 1e6:.2f} MB), "
        f"external/appended={ext_count} ({ext_bytes / 1e6:.2f} MB)"
    )
    print("  Weight tensor dtype/quant breakdown (top 15):")
    for k, v in quant_kind_counts.most_common(15):
        print(f"    {k:55s}: {v}")

    tensor_records.sort(key=lambda r: r[0], reverse=True)
    print("  Top 10 largest weight tensors:")
    for sz, loc, tname, shape, desc in tensor_records[:10]:
        print(f"    {sz / 1e6:8.2f} MB ({loc:6s}) {tname:8s} {str(shape):24s} {desc[:90]}")


def inspect_litertlm(path: Path) -> None:
    size = path.stat().st_size
    print(f"=== Inspecting {path} ({size / 1e9:.3f} GB, {size:,} bytes) ===")
    with path.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            mv = memoryview(mm)
            magic = bytes(mv[:8])
            major, minor, patch = struct.unpack_from("<III", mv, 8)
            header_end = struct.unpack_from("<Q", mv, 24)[0]
            print(f"Magic={magic!r} version={major}.{minor}.{patch} header_end={header_end}")
            header_bytes = bytes(mv[32:header_end])
            meta = schema.LiteRTLMMetaData.GetRootAs(header_bytes, 0)
            sm = meta.SystemMetadata()
            if sm:
                print("SystemMetadata:")
                for i in range(sm.EntriesLength()):
                    kv = sm.Entries(i)
                    k = kv.Key().decode("utf-8", errors="replace")
                    if kv.ValueType() == schema.VData.StringValue:
                        sv = schema.StringValue()
                        sv.Init(kv.Value().Bytes, kv.Value().Pos)
                        v = sv.Value().decode("utf-8", errors="replace")
                    else:
                        v = f"<type={kv.ValueType()}>"
                    print(f"  {k} = {v}")

            sec_meta = meta.SectionMetadata()
            print(f"\nSections ({sec_meta.ObjectsLength()}):")
            tflite_sections: list[tuple[str, int, int]] = []
            for i in range(sec_meta.ObjectsLength()):
                obj = sec_meta.Objects(i)
                dt = SECTION_DTYPE_NAMES.get(obj.DataType(), str(obj.DataType()))
                b, e = obj.BeginOffset(), obj.EndOffset()
                items = _decode_str_kv(obj)
                print(f"  [{i}] {dt:22s} {b:>12d}..{e:<12d} ({(e - b) / 1e6:8.2f} MB) items={items}")
                if dt == "LlmMetadataProto":
                    msg = llm_metadata_pb2.LlmMetadata()
                    msg.ParseFromString(bytes(mv[b:e]))
                    print("    --- LlmMetadataProto ---")
                    for line in text_format.MessageToString(msg).splitlines():
                        print("    " + line)
                elif dt == "ExecutorMetadataProto":
                    msg = executor_metadata_pb2.ExecutorMetadata()
                    msg.ParseFromString(bytes(mv[b:e]))
                    print("    --- ExecutorMetadataProto ---")
                    for line in text_format.MessageToString(msg).splitlines():
                        print("    " + line)
                elif dt == "TFLiteModel":
                    tflite_sections.append((items.get("model_type", f"section_{i}"), b, e))

            for label, b, e in tflite_sections:
                sub = mv[b:e]
                try:
                    inspect_tflite_buffer(sub, label)
                finally:
                    sub.release()
            mv.release()
        finally:
            mm.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Path to .litertlm file")
    args = parser.parse_args()
    inspect_litertlm(args.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
