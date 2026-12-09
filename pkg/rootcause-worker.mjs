// Non-blocking WebWorker client for `@wrong-nebula/rootcause` WASM.
// Automatically falls back to in-thread `RootcauseWasm` in Node.js / runtimes without Web Workers.

import { RootcauseWasm } from "./rootcause.mjs";

export class RootcauseWorkerClient {
  /**
   * @param {Worker | null} worker
   * @param {RootcauseWasm | null} direct
   */
  constructor(worker, direct = null) {
    this._worker = worker;
    this._direct = direct;
    this._nextId = 1;
    this._pending = new Map();

    if (this._worker) {
      this._worker.onmessage = (event) => {
        const { id, ok, result, error } = event.data || {};
        const entry = this._pending.get(id);
        if (!entry) return;
        this._pending.delete(id);
        if (ok) entry.resolve(result);
        else entry.reject(new Error(error || "Rootcause worker error"));
      };
      this._worker.onerror = (err) => {
        for (const { reject } of this._pending.values()) {
          reject(new Error(err.message || "Rootcause worker crashed"));
        }
        this._pending.clear();
      };
    }
  }

  /**
   * Spawn a dedicated WebWorker running `rootcause_wasm.wasm` (or fall back in-thread on Node.js).
   * @param {string | URL} [wasmUrl]
   * @returns {Promise<RootcauseWorkerClient>}
   */
  static async create(wasmUrl) {
    if (typeof Worker !== "undefined") {
      const worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
      const client = new RootcauseWorkerClient(worker, null);
      const resolved = wasmUrl ? new URL(wasmUrl, import.meta.url).href : undefined;
      await client._call("init", [resolved]);
      return client;
    }
    const direct = await RootcauseWasm.init(wasmUrl);
    return new RootcauseWorkerClient(null, direct);
  }

  _call(method, args = []) {
    if (!this._worker) {
      return Promise.reject(new Error("worker terminated"));
    }
    return new Promise((resolve, reject) => {
      const id = this._nextId++;
      this._pending.set(id, { resolve, reject });
      this._worker.postMessage({ id, method, args });
    });
  }

  async reset() {
    if (this._direct) return this._direct.reset();
    await this._call("reset");
  }

  /** @param {string} script */
  async eval(script) {
    if (this._direct) return this._direct.eval(script);
    return this._call("eval", [script]);
  }

  /**
   * @param {string | null} [name]
   * @param {string} [detail]
   */
  async inspect(name = null, detail = "summary") {
    if (this._direct) return this._direct.inspect(name, detail);
    return this._call("inspect", [name, detail]);
  }

  /** @param {"begin"|"commit"|"rollback"|"undo"|"redo"|"status"|"reset"} op */
  async tx(op) {
    if (this._direct) return this._direct.tx(op);
    return this._call("tx", [op]);
  }

  /**
   * Export an evaluated asset as a zero-copy transferred `Uint8Array`.
   * @param {string} name
   * @param {string} [format]
   * @param {string} [target]
   * @returns {Promise<Uint8Array>}
   */
  async exportBytes(name, format = "glb", target = "") {
    if (this._direct) return this._direct.exportBytes(name, format, target);
    return this._call("exportBytes", [name, format, target]);
  }

  terminate() {
    if (this._worker) {
      this._worker.terminate();
      this._worker = null;
    }
    this._direct = null;
    this._pending.clear();
  }
}

export default RootcauseWorkerClient;
