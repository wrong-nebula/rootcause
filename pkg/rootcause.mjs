// Zero-dependency ESM wrapper for `rootcause_wasm.wasm` (Node.js >= 18 & modern browsers).

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8");

export class RootcauseWasm {
  /** @param {WebAssembly.Instance} instance */
  constructor(instance) {
    this._exports = instance.exports;
  }

  /**
   * Load and instantiate `rootcause_wasm.wasm`.
   * @param {Uint8Array | ArrayBuffer | URL | string} [wasmSource]
   * @returns {Promise<RootcauseWasm>}
   */
  static async init(wasmSource) {
    let bytes;
    if (wasmSource instanceof Uint8Array) {
      bytes = wasmSource;
    } else if (wasmSource instanceof ArrayBuffer) {
      bytes = new Uint8Array(wasmSource);
    } else {
      const url = wasmSource
        ? new URL(wasmSource, import.meta.url)
        : new URL("./rootcause_wasm.wasm", import.meta.url);
      if (url.protocol === "file:") {
        const { readFile } = await import("node:fs/promises");
        bytes = await readFile(url);
      } else {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`Failed to fetch WASM (${resp.status}): ${url}`);
        bytes = new Uint8Array(await resp.arrayBuffer());
      }
    }
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new RootcauseWasm(instance);
  }

  /** @param {string} str */
  _allocStr(str) {
    const encoded = encoder.encode(str);
    if (encoded.length === 0) return { ptr: 0, len: 0 };
    const ptr = this._exports.rc_alloc(encoded.length);
    const mem = new Uint8Array(this._exports.memory.buffer);
    mem.set(encoded, ptr);
    return { ptr, len: encoded.length };
  }

  _freeStr({ ptr, len }) {
    if (len > 0) this._exports.rc_dealloc(ptr, len);
  }

  /** @returns {Uint8Array} */
  _readResultCopy() {
    const ptr = this._exports.rc_result_ptr();
    const len = this._exports.rc_result_len();
    return new Uint8Array(this._exports.memory.buffer, ptr, len).slice();
  }

  reset() {
    this._exports.rc_reset();
  }

  /** @param {string} script */
  eval(script) {
    const s = this._allocStr(script);
    try {
      const code = this._exports.rc_eval(s.ptr, s.len);
      const out = decoder.decode(this._readResultCopy());
      if (code !== 0) throw new Error(out);
      return JSON.parse(out);
    } finally {
      this._freeStr(s);
    }
  }

  /**
   * @param {string | null} [name]
   * @param {string} [detail]
   */
  inspect(name = null, detail = "summary") {
    const n = this._allocStr(name ?? "");
    const d = this._allocStr(detail);
    try {
      const code = this._exports.rc_inspect(n.ptr, n.len, d.ptr, d.len);
      const out = decoder.decode(this._readResultCopy());
      if (code !== 0) throw new Error(out);
      return JSON.parse(out);
    } finally {
      this._freeStr(n);
      this._freeStr(d);
    }
  }

  /** @param {"begin"|"commit"|"rollback"|"undo"|"redo"|"status"|"reset"} op */
  tx(op) {
    const o = this._allocStr(op);
    try {
      const code = this._exports.rc_tx(o.ptr, o.len);
      const out = decoder.decode(this._readResultCopy());
      if (code !== 0) throw new Error(out);
      return JSON.parse(out);
    } finally {
      this._freeStr(o);
    }
  }

  /**
   * Export an evaluated asset directly to raw bytes (`Uint8Array`).
   * @param {string} name
   * @param {string} format
   * @param {string} [target]
   * @returns {Uint8Array}
   */
  exportBytes(name, format = "glb", target = "") {
    const n = this._allocStr(name);
    const f = this._allocStr(format);
    const t = this._allocStr(target);
    try {
      const code = this._exports.rc_export(n.ptr, n.len, f.ptr, f.len, t.ptr, t.len);
      const out = this._readResultCopy();
      if (code !== 0) throw new Error(decoder.decode(out));
      return out;
    } finally {
      this._freeStr(n);
      this._freeStr(f);
      this._freeStr(t);
    }
  }
}

export default RootcauseWasm;
