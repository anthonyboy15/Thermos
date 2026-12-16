#!/usr/bin/env python3
"""CLI resiliente para controlar Google Colab MCP y transferir artefactos sin perder sesiones."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

BRIDGE_DIR = Path("/home/inventariosn/.gemini/config")
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from colab_mcp_bridge import _forward_mcp  # type: ignore[import-not-found]


def _mcp_init() -> str | None:
    init_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "thermos-colab-ctl", "version": "1.0"},
            },
        }
    )
    _, sid = _forward_mcp(init_req, None)
    notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
    _, sid = _forward_mcp(notif, sid)
    return sid


def _call_tool(tool_name: str, arguments: dict) -> dict:
    sid = _mcp_init()
    req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
    )
    msgs, _ = _forward_mcp(req, sid)
    if not msgs:
        return {}
    resp = json.loads(msgs[-1])
    if "error" in resp:
        raise RuntimeError(f"MCP error ({tool_name}): {resp['error']}")
    content = resp.get("result", {}).get("content", [])
    if content and "text" in content[0]:
        text = content[0]["text"]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}
    return resp.get("result", {})


def cmd_list() -> None:
    print(json.dumps(_call_tool("list_runtimes", {}), indent=2))


def cmd_get(runtime: str) -> None:
    print(json.dumps(_call_tool("get_runtime", {"name": runtime}), indent=2))


def cmd_exec(runtime: str, code: str) -> None:
    res = _call_tool("execute_code", {"runtime": runtime, "code": code})
    if res.get("stdout"):
        print(res["stdout"], end="" if res["stdout"].endswith("\n") else "\n")
    if res.get("stderr"):
        print("STDERR:", res["stderr"], file=sys.stderr)
    if res.get("executionError"):
        print("ERROR:", json.dumps(res["executionError"], indent=2), file=sys.stderr)
        sys.exit(1)
    if res.get("result") is not None:
        print(res["result"])


def cmd_delete(runtime: str) -> None:
    res = _call_tool("delete_runtime", {"name": runtime, "allowMissing": True})
    print(json.dumps(res, indent=2))


def cmd_create(accelerator: str = "L4", shape: str = "SHAPE_STANDARD", variant: str = "VARIANT_GPU") -> None:
    import uuid
    res = _call_tool(
        "create_runtime",
        {
            "requestId": str(uuid.uuid4()),
            "runtime": {"runtimeSpec": {"variant": variant, "accelerator": accelerator, "shape": shape}},
        },
    )
    print(json.dumps(res, indent=2))


def cmd_upload(runtime: str, local_path: str, remote_path: str) -> None:
    import base64
    info = _call_tool("get_runtime", {"name": runtime})
    conn = info["connectionInfo"]
    rel = remote_path.lstrip("/")
    url = f"{conn['url'].rstrip('/')}/api/contents/{rel}"
    raw = Path(local_path).read_bytes()
    payload = json.dumps({"type": "file", "format": "base64", "content": base64.b64encode(raw).decode("ascii")}).encode(
        "utf-8"
    )
    req = urllib.request.Request(
        url,
        data=payload,
        method="PUT",
        headers={"X-Colab-Runtime-Proxy-Token": conn["token"], "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        print(f"Uploaded {len(raw):,} bytes -> {rel} (HTTP {resp.status})")


def cmd_download(runtime: str, remote_path: str, local_path: str) -> None:
    info = _call_tool("get_runtime", {"name": runtime})
    conn = info["connectionInfo"]
    rel = remote_path.lstrip("/")
    url = f"{conn['url'].rstrip('/')}/files/{rel}"
    req = urllib.request.Request(url, headers={"X-Colab-Runtime-Proxy-Token": conn["token"]})
    out = Path(local_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    out.write_bytes(data)
    print(f"Downloaded {len(data):,} bytes -> {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Control CLI para Google Colab MCP")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list")

    pc = sub.add_parser("create")
    pc.add_argument("--accelerator", default="L4")
    pc.add_argument("--shape", default="SHAPE_STANDARD")
    pc.add_argument("--variant", default="VARIANT_GPU")

    pg = sub.add_parser("get")
    pg.add_argument("runtime")

    pe = sub.add_parser("exec")
    pe.add_argument("runtime")
    pe.add_argument("code")

    pd = sub.add_parser("delete")
    pd.add_argument("runtime")

    pu = sub.add_parser("upload")
    pu.add_argument("runtime")
    pu.add_argument("local_path")
    pu.add_argument("remote_path")

    pdl = sub.add_parser("download")
    pdl.add_argument("runtime")
    pdl.add_argument("remote_path")
    pdl.add_argument("local_path")

    args = p.parse_args()
    if args.cmd == "list":
        cmd_list()
    elif args.cmd == "create":
        cmd_create(args.accelerator, args.shape, args.variant)
    elif args.cmd == "get":
        cmd_get(args.runtime)
    elif args.cmd == "exec":
        cmd_exec(args.runtime, args.code)
    elif args.cmd == "delete":
        cmd_delete(args.runtime)
    elif args.cmd == "upload":
        cmd_upload(args.runtime, args.local_path, args.remote_path)
    elif args.cmd == "download":
        cmd_download(args.runtime, args.remote_path, args.local_path)


if __name__ == "__main__":
    main()
