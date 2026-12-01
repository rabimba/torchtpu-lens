"""Dependency-free OpenXLA `.xplane.pb` / `.xplane.pb.gz` wire-format parser.

Decodes XSpace traces captured by `torch.tpu.profiler` directly in pure Python
without requiring TensorFlow or TensorBoard C++ extensions—ideal for lightweight
Google Colab TPU environments.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path
from typing import Any


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise ValueError("Malformed protobuf varint (>10 bytes)")
    raise ValueError("Truncated protobuf varint")


def _encode_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _encode_ld(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _encode_varint_field(field_num: int, value: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(value)


def _to_int64(u64: int) -> int:
    return u64 - (1 << 64) if (u64 & (1 << 63)) else u64


def _iter_proto_fields(buf: memoryview) -> list[tuple[int, int, Any]]:
    fields: list[tuple[int, int, Any]] = []
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 1:
            raw8 = bytes(buf[pos : pos + 8])
            pos += 8
            fields.append((field_num, wire_type, raw8))
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            sub = buf[pos : pos + length]
            pos += length
            fields.append((field_num, wire_type, sub))
        elif wire_type == 5:
            raw4 = bytes(buf[pos : pos + 4])
            pos += 4
            fields.append((field_num, wire_type, raw4))
        else:
            raise ValueError(f"Unsupported protobuf wire_type={wire_type} at field={field_num}")
    return fields


def _parse_map_id_to_name(entry_buf: memoryview) -> tuple[int, str]:
    key_id = 0
    meta_name = ""
    for fnum, wtype, val in _iter_proto_fields(entry_buf):
        if fnum == 1 and wtype == 0:
            key_id = _to_int64(val)
        elif fnum == 2 and wtype == 2:
            for mfnum, mwtype, mval in _iter_proto_fields(val):
                if mfnum == 2 and mwtype == 2:
                    meta_name = bytes(mval).decode("utf-8", errors="replace")
    return key_id, meta_name


def _parse_xstat(stat_buf: memoryview) -> tuple[int, float | str]:
    meta_id = 0
    value: float | str = 0.0
    for fnum, wtype, val in _iter_proto_fields(stat_buf):
        if fnum == 1 and wtype == 0:
            meta_id = _to_int64(val)
        elif fnum == 2 and wtype == 1:
            value = float(struct.unpack("<d", val)[0])
        elif fnum == 3 and wtype == 0:
            value = float(val)
        elif fnum == 4 and wtype == 0:
            value = float(_to_int64(val))
        elif fnum == 5 and wtype == 2:
            value = bytes(val).decode("utf-8", errors="replace")
        elif fnum == 7 and wtype == 0:
            value = float(val)
    return meta_id, value


def _classify_device_event(name: str) -> str:
    lowered = name.lower()
    if any(k in lowered for k in ("pallas", "custom-call", "jax_op", "pallas_fused")):
        return "pallas_jax_op"
    if any(k in lowered for k in ("attention", "sdpa", "flash", "kv_cache", "softmax")):
        return "attention"
    if any(k in lowered for k in ("dot", "fusion", "gemm", "matmul", "convolution")):
        return "matmul_mxu"
    if any(k in lowered for k in ("pad", "slice", "reshape", "transpose", "copy", "convert")):
        return "pad_or_layout"
    if any(k in lowered for k in ("all-reduce", "all-gather", "collective", "send", "recv")):
        return "collective_or_sync"
    return "other"


def parse_xspace_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Decode an OpenXLA XSpace protobuf payload into developer-friendly metrics."""
    if not raw_bytes:
        raise ValueError("Empty .xplane.pb payload")

    view = memoryview(raw_bytes)
    plane_count = 0
    device_planes: list[str] = []
    host_sync_count = 0
    xla_compile_events = 0

    category_ps = {
        "matmul_mxu": 0.0,
        "attention": 0.0,
        "pallas_jax_op": 0.0,
        "pad_or_layout": 0.0,
        "collective_or_sync": 0.0,
        "other": 0.0,
    }
    event_totals_ps: dict[str, float] = {}

    for fnum, wtype, val in _iter_proto_fields(view):
        if fnum != 1 or wtype != 2:
            continue
        plane_count += 1
        plane_name = ""
        event_meta: dict[int, str] = {}
        line_blobs: list[memoryview] = []

        for pfnum, pwtype, pval in _iter_proto_fields(val):
            if pfnum == 2 and pwtype == 2:
                plane_name = bytes(pval).decode("utf-8", errors="replace")
            elif pfnum == 3 and pwtype == 2:
                line_blobs.append(pval)
            elif pfnum == 4 and pwtype == 2:
                eid, ename = _parse_map_id_to_name(pval)
                event_meta[eid] = ename

        is_device_plane = any(
            tok in plane_name.lower() for tok in ("/device:tpu", "tpu:", "tensorcore", "custom:tpu")
        )
        if is_device_plane and plane_name:
            device_planes.append(plane_name)

        for lblob in line_blobs:
            for lfnum, lwtype, lval in _iter_proto_fields(lblob):
                if lfnum != 4 or lwtype != 2:
                    continue
                meta_id = 0
                duration_ps = 0.0
                for efnum, ewtype, eval_raw in _iter_proto_fields(lval):
                    if efnum == 1 and ewtype == 0:
                        meta_id = _to_int64(eval_raw)
                    elif efnum == 3 and ewtype == 0:
                        duration_ps = float(eval_raw)

                ev_name = event_meta.get(meta_id, f"event_{meta_id}")
                low = ev_name.lower()

                if is_device_plane:
                    cat = _classify_device_event(ev_name)
                    category_ps[cat] += duration_ps
                    event_totals_ps[ev_name] = event_totals_ps.get(ev_name, 0.0) + duration_ps
                else:
                    if any(tok in low for tok in ("synchronize", "waitfordevice", "transferfromdevice")):
                        host_sync_count += 1
                    if any(tok in low for tok in ("xlacompile", "compilecomputation", "jitcompile")):
                        xla_compile_events += 1

    category_ms = {k: round(v / 1e9, 4) for k, v in category_ps.items()}
    total_device_ms = round(sum(category_ms.values()), 4)
    top_events = sorted(
        (
            {"name": name, "duration_ms": round(ps / 1e9, 4), "category": _classify_device_event(name)}
            for name, ps in event_totals_ps.items()
        ),
        key=lambda item: item["duration_ms"],
        reverse=True,
    )[:10]

    return {
        "plane_count": plane_count,
        "device_planes": device_planes,
        "total_device_ms": total_device_ms,
        "device_op_breakdown_ms": category_ms,
        "top_events": top_events,
        "host_sync_count": host_sync_count,
        "xla_compile_events": xla_compile_events,
    }


def parse_xplane_file(path: str | Path) -> dict[str, Any]:
    """Read and decode a `.xplane.pb` or `.xplane.pb.gz` trace file."""
    p = Path(path)
    raw = p.read_bytes()
    if p.suffix == ".gz" or raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    summary = parse_xspace_bytes(raw)
    summary["source_file"] = str(p)
    return summary


def build_synthetic_xplane_bytes(events: list[tuple[str, float]] | None = None) -> bytes:
    """Build a valid OpenXLA XSpace binary payload (for tests & offline UI preview)."""
    if events is None:
        events = [
            ("fusion.dot.bf16_matmul", 4_200_000_000),
            ("sdpa_flash_attention", 2_600_000_000),
            ("custom-call.pallas_fused_sample", 420_000_000),
            ("pad_transpose_layout", 550_000_000),
        ]

    # Encode XPlane(name="/device:TPU:0", event_metadata={...}, lines=[XLine(events=[...])])
    meta_blobs = bytearray()
    event_blobs = bytearray()
    offset_ps = 0
    for idx, (name, dur_ps) in enumerate(events, start=1):
        meta_msg = _encode_ld(2, name.encode("utf-8"))
        map_entry = _encode_varint_field(1, idx) + _encode_ld(2, meta_msg)
        meta_blobs.extend(_encode_ld(4, map_entry))

        ev_msg = (
            _encode_varint_field(1, idx)
            + _encode_varint_field(2, offset_ps)
            + _encode_varint_field(3, int(dur_ps))
        )
        event_blobs.extend(_encode_ld(4, ev_msg))
        offset_ps += int(dur_ps)

    line_msg = _encode_varint_field(1, 1) + _encode_ld(2, b"TPU Steps") + bytes(event_blobs)
    tpu_plane = (
        _encode_varint_field(1, 0)
        + _encode_ld(2, b"/device:TPU:0")
        + _encode_ld(3, line_msg)
        + bytes(meta_blobs)
    )

    host_meta = _encode_varint_field(1, 1) + _encode_ld(2, _encode_ld(2, b"WaitForDeviceSync"))
    host_ev = _encode_varint_field(1, 1) + _encode_varint_field(2, 0) + _encode_varint_field(3, 150_000_000)
    host_line = _encode_varint_field(1, 1) + _encode_ld(2, b"Host") + _encode_ld(4, host_ev)
    host_plane = (
        _encode_varint_field(1, 1)
        + _encode_ld(2, b"/host:CPU")
        + _encode_ld(3, host_line)
        + _encode_ld(4, host_meta)
    )

    return _encode_ld(1, tpu_plane) + _encode_ld(1, host_plane)
