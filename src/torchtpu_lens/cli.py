"""Command-line entrypoint for TorchTPU-Lens."""

from __future__ import annotations

import argparse
import json
import sys

from torchtpu_lens.env_hygiene import ensure_persistent_cache_env, probe_tpu_topology
from torchtpu_lens.model_registry import PRIMARY_GEMMA4_MODEL, resolve_model_choice
from torchtpu_lens.xprof_lite import parse_xplane_file


def _cmd_doctor(args: argparse.Namespace) -> int:
    cache_env = ensure_persistent_cache_env()
    topo = probe_tpu_topology(strict=False)
    resolved = resolve_model_choice(args.model, check_hub=False)
    report = {
        "tpu_detected": topo is not None,
        "topology": topo.to_dict() if topo is not None else None,
        "cache_dir": cache_env["TORCHTPU_LENS_CACHE_DIR"],
        "model_resolution": {
            "requested": resolved.requested_model,
            "active": resolved.active_model,
            "used_fallback": resolved.used_fallback,
            "reason": resolved.reason,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    from torchtpu_lens.app import build_gradio_app

    demo = build_gradio_app(requested_model=args.model, demo_offline=args.demo_offline)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, inline=False)
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    summary = parse_xplane_file(args.file)
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="torchtpu-lens", description="TorchTPU Developer Playground")
    sub = parser.add_subparsers(dest="command", required=True)

    doc_p = sub.add_parser("doctor", help="Inspect TPU topology, caches, and model availability")
    doc_p.add_argument("--model", default=PRIMARY_GEMMA4_MODEL)
    doc_p.set_defaults(func=_cmd_doctor)

    ui_p = sub.add_parser("ui", help="Launch the 4-tab Gradio visual playground")
    ui_p.add_argument("--model", default=PRIMARY_GEMMA4_MODEL)
    ui_p.add_argument("--host", default="0.0.0.0")
    ui_p.add_argument("--port", type=int, default=7860)
    ui_p.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    ui_p.add_argument("--demo-offline", action="store_true", help="Run UI preview without TPU hardware")
    ui_p.set_defaults(func=_cmd_ui)

    prof_p = sub.add_parser("profile", help="Decode an .xplane.pb or .xplane.pb.gz trace in pure Python")
    prof_p.add_argument("--file", required=True, help="Path to .xplane.pb or .xplane.pb.gz")
    prof_p.set_defaults(func=_cmd_profile)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
