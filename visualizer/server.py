#!/usr/bin/env python3
"""
Cook-Mertz IR Visualizer — HTTP server.

Serves the SPA and exposes a /api/compile endpoint.
Binds to 0.0.0.0 so the whole LAN can reach it.

Usage:
    cd into the repo root
    uv run python visualizer/server.py [--port 8765]
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cmtz import compile_program
from cmtz.field import IRField, primitive_roots_Fp
from cmtz.ir_nodes import (
    IREmbed, IRComplexEmbed, IRRotate, IRAdd, IRCompose, IRMeasure,
    IRPrimitiveRoots, IRConjugate, IRMagnitudeSq, IRMatPow,
    IRRegion, IRCatalyticRegion, IRCycloPhiPoly, IRPoly,
)
from cmtz.backends.python_ref import PythonBackend
from cmtz.hwview import HardwareView
from cmtz.backends.isa_backend import emit_isa
from cmtz.isa import CoreConfig
from cmtz.isa.disasm import disassemble
from cmtz.isa.hostsim import SimCore

HERE = Path(__file__).parent

STATIC_TYPES = {".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8"}

# source text -> HardwareView (or the error string), so /api/hw/eval does not
# recompile on every request from the board panel
_HW_CACHE: "OrderedDict[str, HardwareView | str]" = OrderedDict()


def hardware_for(source: str) -> "HardwareView | str":
    """HardwareView for `source`, or a message saying why there is none."""
    if source in _HW_CACHE:
        _HW_CACHE.move_to_end(source)
        return _HW_CACHE[source]
    result = compile_program(source, backend="python", optimize=True)
    if not result.ok:
        view: "HardwareView | str" = "; ".join(result.errors)
    else:
        try:
            view = HardwareView(result.ir_program)
        except ValueError as e:
            view = str(e)
    _HW_CACHE[source] = view
    while len(_HW_CACHE) > 8:
        _HW_CACHE.popitem(last=False)
    return view


# ── cmtz-core: program image and a simulated core ────────────────────────────

CORE = CoreConfig(17, 19)               # the field cmtz-core is built for

# session id -> SimCore, so a browser tab keeps one simulated core between requests
_CORE_SIMS: "OrderedDict[str, SimCore]" = OrderedDict()


def core_image(source: str, matrix_dims: dict | None = None) -> dict:
    """The program as a cmtz-core image: words, entry and handler, where the
    inputs, outputs and matrices live, and a per-instruction disassembly."""
    result = compile_program(source, backend="python", optimize=True)
    if not result.ok:
        return {"ok": False, "error": "; ".join(result.errors)}
    try:
        bundle = emit_isa(result.ir_program, CORE, matrix_dims=matrix_dims or None)
    except Exception as e:                  # a program for another field, or an unsupported node
        return {"ok": False, "error": f"no cmtz-core lowering: {e}"}
    img = bundle.image
    slot = lambda s: {"addr": s.addr, "n": s.n}
    return {
        "ok": True,
        "core": {"p": CORE.p, "q": CORE.q, "pmem": CORE.pmem_size,
                 "dmem": CORE.dmem_size, "hash": CORE.core_hash},
        "image": {
            "words": img.words, "entry": img.entry, "handler": img.handler,
            "crc": img.crc,
            "inputs": img.inputs, "outputs": img.outputs,
            "matrices_in": {k: slot(v) for k, v in img.matrices_in.items()},
            "matrices_out": {k: slot(v) for k, v in img.matrices_out.items()},
        },
        "disasm": disassemble(img),
        "asm": bundle.asm,
    }


def core_sim(session: str, data: bytes, plain: bool = False, reset: bool = False) -> bytes:
    """Feed protocol bytes to the session's simulated core; return its reply."""
    if reset or session not in _CORE_SIMS:
        _CORE_SIMS[session] = SimCore(CORE, step=not plain)
    _CORE_SIMS.move_to_end(session)
    while len(_CORE_SIMS) > 8:
        _CORE_SIMS.popitem(last=False)
    return _CORE_SIMS[session].feed(data)


# ── Phase-shifted backend ─────────────────────────────────────────────────────

class PhasedBackend(PythonBackend):
    """Re-evaluates a compiled IR program with all embed phases shifted by k."""

    def __init__(self, ir_field: IRField, offset: int):
        super().__init__(ir_field)
        self.offset = offset
        self._m = len(self.roots)

    def eval_embed(self, node: IREmbed) -> int:
        return self.roots[(node.psi + self.offset) % self._m]

    def eval_complex_embed(self, node: IRComplexEmbed) -> tuple[int, int]:
        m = self._m
        return (
            self.roots[(node.re_psi + self.offset) % m],
            self.roots[(node.im_psi + self.offset) % m],
        )


def compute_frames(ir_prog, ir_field: IRField | None) -> tuple[list[dict], int]:
    """Return (frames, m) where frames[k] maps name→{num, str} for phase k."""
    if ir_field is None:
        return [], 0

    m = ir_field.p - 1  # order of F_p^*

    frames = []
    for k in range(m):
        be = PhasedBackend(ir_field, k)
        vals = be.eval_program(ir_prog)
        frame: dict[str, dict] = {}
        for name, val in vals.items():
            if isinstance(val, tuple):
                frame[name] = {"str": f"({val[0]},{val[1]})", "num": list(val)}
            else:
                frame[name] = {"str": str(val), "num": val}
        frames.append(frame)

    return frames, m


# ── Compiler → JSON serialisation ────────────────────────────────────────────

def field_to_dict(f) -> dict | None:
    if f is None:
        return None
    return {"p": f.p, "q": f.q, "c": f.c, "is_complex": f.is_complex}


def node_details(node) -> dict:
    d = {}
    if isinstance(node, IREmbed):
        d["psi"] = node.psi
        d["index"] = node.index
    elif isinstance(node, IRComplexEmbed):
        d["re_psi"] = node.re_psi
        d["im_psi"] = node.im_psi
    elif isinstance(node, IRRotate):
        d["j"] = node.j
    elif isinstance(node, IRMatPow):
        d["d"] = node.d
        d["epsilon"] = node.epsilon
        d["delta"] = int(node.delta)
        cb = node.cost_bound()
        d["budget_recursive"] = round(cb["recursive_calls"], 2)
        d["budget_instrs"] = round(cb["basic_instructions"], 2)
    elif isinstance(node, IRMeasure):
        d["mode"] = node.mode
    elif isinstance(node, (IRRegion, IRCatalyticRegion)):
        d["inner"] = [n.name for n in node.inner_nodes]
        d["catalytic_regs"] = node.catalytic_regs
        d["strict"] = isinstance(node, IRCatalyticRegion)
    return d


def assign_layers(nodes_list: list) -> dict[str, int]:
    name_to_node = {name: node for name, node in nodes_list}
    layer: dict[str, int] = {}

    def depth(name: str) -> int:
        if name in layer:
            return layer[name]
        node = name_to_node[name]
        if not node.parents:
            layer[name] = 0
        else:
            layer[name] = 1 + max(depth(p.name) for p in node.parents)
        return layer[name]

    for name, _ in nodes_list:
        depth(name)
    return layer


def compile_to_graph(source: str) -> dict:
    result = compile_program(source, backend="python", optimize=True)

    if not result.ok:
        return {"ok": False, "errors": result.errors, "nodes": [],
                "analysis": {}, "optimization": {}, "frames": [], "m": 0}

    prog = result.ir_program
    nodes_list = list(prog.nodes())
    layers = assign_layers(nodes_list)
    backend_out = result.backend_output or {}

    nodes_json = []
    for name, node in nodes_list:
        val = backend_out.get(name)
        if isinstance(val, tuple):
            val_str = f"({val[0]},{val[1]})"
            val_num  = list(val)
        elif val is not None:
            val_str = str(val)
            val_num  = val
        else:
            val_str = None
            val_num  = None

        nodes_json.append({
            "name":        name,
            "type":        type(node).__name__,
            "parents":     [p.name for p in node.parents],
            "field":       field_to_dict(node.ir_field),
            "value":       val_str,
            "value_num":   val_num,
            "details":     node_details(node),
            "cost":        {
                "t": node.recursive_calls,
                "s": node.basic_instructions,
                "r": node.num_registers,
            },
            "layer":       layers.get(name, 0),
            "is_catalytic": getattr(node, "is_catalytic", False),
        })

    frames, m = compute_frames(prog, prog.ir_field)

    view = hardware_for(source)
    hw = view.manifest() if isinstance(view, HardwareView) \
        else {"ok": False, "error": view}

    return {
        "ok":           True,
        "errors":       [],
        "nodes":        nodes_json,
        "analysis":     result.analysis_report,
        "optimization": result.optimization_stats,
        "frames":       frames,
        "m":            m,
        "hw":           hw,
    }


# ── HTTP handler ──────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"  {self.address_string()} {fmt % args}")

    def send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, content_type: str):
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", len(data))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_file(HERE / "index.html", "text/html; charset=utf-8")
        elif self.path == "/api/examples":
            examples_dir = HERE.parent / "examples"
            files = sorted(f.name for f in examples_dir.glob("*.cmtz"))
            self.send_json({"examples": files})
        elif Path(self.path).parent == Path("/") and \
                Path(self.path).suffix in STATIC_TYPES and \
                (HERE / Path(self.path).name).is_file():
            self.send_file(HERE / Path(self.path).name,
                           STATIC_TYPES[Path(self.path).suffix])
        elif self.path.startswith("/testdata/") and self.path.endswith("-floorplan.json") \
                and (HERE / "testdata" / Path(self.path).name).is_file():
            # floorplans of built designs (scripts/floorplan.py in the fpga repo), for the Chip dialog
            self.send_file(HERE / "testdata" / Path(self.path).name, "application/json")
        elif self.path.startswith("/api/example/"):
            fname = self.path[len("/api/example/"):]
            fpath = HERE.parent / "examples" / fname
            if fpath.exists() and fpath.suffix == ".cmtz":
                self.send_json({"source": fpath.read_text()})
            else:
                self.send_json({"error": "not found"}, 404)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/compile":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                payload = json.loads(body)
                source = payload.get("source", "")
                graph = compile_to_graph(source)
                self.send_json(graph)
            except Exception as e:
                self.send_json({"ok": False, "errors": [str(e)], "nodes": [],
                                "frames": [], "m": 0}, 500)
        elif self.path == "/api/core/image":
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length))
                out = core_image(payload.get("source", ""), payload.get("matrix_dims"))
                self.send_json(out, 200 if out["ok"] else 422)
            except Exception as e:
                self.send_json({"ok": False, "error": str(e)}, 500)
        elif self.path == "/api/core/sim":
            length = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(length)
            session = self.headers.get("X-Core-Session", "default")[:64]
            out = core_sim(session, data,
                           plain=self.headers.get("X-Core-Plain") == "1",
                           reset=self.headers.get("X-Core-Reset") == "1")
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", len(out))
            self.end_headers()
            self.wfile.write(out)
        elif self.path == "/api/hw/eval":
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length))
                view = hardware_for(payload.get("source", ""))
                if not isinstance(view, HardwareView):
                    self.send_json({"ok": False, "error": view}, 422)
                else:
                    out = view.evaluate(payload.get("lanes", []))
                    self.send_json({"ok": True, **out})
            except (ValueError, TypeError) as e:
                self.send_json({"ok": False, "error": str(e)}, 400)
            except Exception as e:
                self.send_json({"ok": False, "error": str(e)}, 500)
        else:
            self.send_response(404)
            self.end_headers()


# ── Entry point ───────────────────────────────────────────────────────────────

def local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    ip = local_ip()
    server = HTTPServer(("0.0.0.0", args.port), Handler)

    print(f"\nCook-Mertz IR Visualizer")
    print(f"  Local :  http://localhost:{args.port}")
    print(f"  LAN   :  http://{ip}:{args.port}")
    print(f"\nCtrl-C to stop.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
