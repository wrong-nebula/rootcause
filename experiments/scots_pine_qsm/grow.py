"""Grow Scots pines through `rootcause mcp` and read their skeletons with `inspect ... branches`.

`inspect(name, "branches")` already returns every segment with `r_base` / `r_tip`, so no new
export format is needed. The `.glb` does not carry radii: joint nodes hold only translations.
"""

from __future__ import annotations

import json
import os
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN = os.environ.get("ROOTCAUSE_BIN", os.path.join(ROOT, "target", "release", "rootcause"))


# `tx reset` keeps the old scene on the undo stack, so a long session grows ~7 MB per tree.
# Restart the engine process after this many trees to keep each one under ~250 MB.
RECYCLE_AFTER = 25


class Engine:
    def __init__(self):
        self._start()

    def _start(self):
        # Low CPU priority: this runs alongside the user's other work.
        self.p = subprocess.Popen([BIN, "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1, preexec_fn=lambda: os.nice(10))
        self.grown = 0
        self._id = 0
        self._call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                  "clientInfo": {"name": "scots-pine-qsm", "version": "0"}})

    def _call(self, method, params):
        self._id += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method,
                                       "params": params}) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("rootcause mcp exited")
            msg = json.loads(line)
            if msg.get("id") == self._id:
                break
        if "error" in msg:
            raise RuntimeError(msg["error"])
        return msg["result"]

    def tool(self, name, args):
        res = self._call("tools/call", {"name": name, "arguments": args})
        text = res["content"][0]["text"]
        if res.get("isError"):
            raise RuntimeError(text)
        return json.loads(text)

    def pine(self, seed: int, height: float, habit: dict | None = None) -> list[dict]:
        kw = "".join(f", {k}={float(v):.6g}" for k, v in (habit or {}).items())
        script = (f'units("m"); seed({seed}); '
                  f'p = tree("scots_pine", height={height:.4g}, age=0.85{kw}) | auto_rig(buckling_margin=4.0)')
        self.tool("eval", {"script": script})
        segs = self.tool("inspect", {"name": "p", "detail": "branches"})["segments"]
        self.grown += 1
        if self.grown >= RECYCLE_AFTER:
            self.close()
            self._start()
        else:
            self.tool("tx", {"op": "reset"})
        return segs

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=10)
