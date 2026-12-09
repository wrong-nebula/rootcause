// Dedicated Module WebWorker running `rootcause_wasm.wasm` off the main UI thread.
// Transfers exported binary buffers (`.glb`, `.png`, `.exr`, `_tangram_lut.bin`) zero-copy.

import { RootcauseWasm } from "./rootcause.mjs";

let instance = null;

self.onmessage = async (event) => {
  const { id, method, args = [] } = event.data || {};
  try {
    if (method === "init") {
      instance = await RootcauseWasm.init(args[0]);
      self.postMessage({ id, ok: true, result: true });
      return;
    }
    if (!instance) {
      instance = await RootcauseWasm.init();
    }

    switch (method) {
      case "reset":
        instance.reset();
        self.postMessage({ id, ok: true, result: true });
        break;
      case "eval": {
        const res = instance.eval(args[0]);
        self.postMessage({ id, ok: true, result: res });
        break;
      }
      case "inspect": {
        const res = instance.inspect(args[0] ?? null, args[1] ?? "summary");
        self.postMessage({ id, ok: true, result: res });
        break;
      }
      case "tx": {
        const res = instance.tx(args[0]);
        self.postMessage({ id, ok: true, result: res });
        break;
      }
      case "exportBytes": {
        const bytes = instance.exportBytes(args[0], args[1] ?? "glb", args[2] ?? "");
        self.postMessage({ id, ok: true, result: bytes }, [bytes.buffer]);
        break;
      }
      default:
        throw new Error(`unknown Rootcause worker method: ${method}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err?.message || err) });
  }
};
