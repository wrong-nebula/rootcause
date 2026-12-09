//! Zero-dependency WebAssembly linear-memory ABI for `RootcauseSession`.
//!
//! Compiles to `wasm32-unknown-unknown` with zero JS glue dependencies (`< 1 MB` `.wasm`),
//! executing the exact same deterministic Rust engine as the native CLI and stdio MCP server.

use rootcause_core::EngineTarget;
use rootcause_export::RootcauseSession;
use std::sync::{Mutex, OnceLock};

struct WasmState {
    session: RootcauseSession,
    last_out: Vec<u8>,
}

fn state() -> &'static Mutex<WasmState> {
    static STATE: OnceLock<Mutex<WasmState>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(WasmState {
            session: RootcauseSession::new(),
            last_out: Vec::new(),
        })
    })
}

/// Allocate `len` bytes inside linear memory for host writes.
#[no_mangle]
pub extern "C" fn rc_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    let boxed: Box<[u8]> = vec![0u8; len].into_boxed_slice();
    Box::into_raw(boxed) as *mut u8
}

/// Free a buffer previously allocated by `rc_alloc`.
///
/// # Safety
/// `ptr` must have been returned by `rc_alloc(len)` and not freed previously.
#[no_mangle]
pub unsafe extern "C" fn rc_dealloc(ptr: *mut u8, len: usize) {
    if len == 0 || ptr.is_null() {
        return;
    }
    let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
    drop(Box::from_raw(slice_ptr));
}

/// Pointer to the byte buffer produced by the most recent `rc_*` call.
#[no_mangle]
pub extern "C" fn rc_result_ptr() -> *const u8 {
    let guard = state().lock().unwrap();
    guard.last_out.as_ptr()
}

/// Byte length of the buffer produced by the most recent `rc_*` call.
#[no_mangle]
pub extern "C" fn rc_result_len() -> usize {
    let guard = state().lock().unwrap();
    guard.last_out.len()
}

/// Reset the WASM session to an empty default state.
#[no_mangle]
pub extern "C" fn rc_reset() {
    let mut guard = state().lock().unwrap();
    guard.session = RootcauseSession::new();
    guard.last_out.clear();
}

unsafe fn read_utf8(ptr: *const u8, len: usize) -> Result<String, String> {
    if len == 0 {
        return Ok(String::new());
    }
    if ptr.is_null() {
        return Err("null input pointer".to_string());
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    std::str::from_utf8(slice)
        .map(|s| s.to_string())
        .map_err(|e| format!("invalid UTF-8 input: {e}"))
}

fn store_json_result<T: serde::Serialize>(guard: &mut WasmState, res: Result<T, String>) -> i32 {
    match res {
        Ok(val) => {
            guard.last_out = serde_json::to_vec(&val).unwrap_or_default();
            0
        }
        Err(msg) => {
            guard.last_out = msg.into_bytes();
            1
        }
    }
}

/// Evaluate a `Rootcause-Pipe` script. Returns `0` (JSON `EvalReport`) or `1` (UTF-8 error).
///
/// # Safety
/// `ptr..ptr+len` must be valid readable memory.
#[no_mangle]
pub unsafe extern "C" fn rc_eval(ptr: *const u8, len: usize) -> i32 {
    let mut guard = state().lock().unwrap();
    let script = match read_utf8(ptr, len) {
        Ok(s) => s,
        Err(e) => {
            guard.last_out = e.into_bytes();
            return 1;
        }
    };
    let res = guard.session.eval_script(&script);
    store_json_result(&mut guard, res)
}

/// Inspect an asset, biomech rig, impostor audit, or DSL spec/GBNF.
/// Pass `name_len == 0` for the most recent asset (or global queries `list`, `spec`, `gbnf`).
///
/// # Safety
/// Input pointer ranges must be valid readable memory when their length is non-zero.
#[no_mangle]
pub unsafe extern "C" fn rc_inspect(
    name_ptr: *const u8,
    name_len: usize,
    detail_ptr: *const u8,
    detail_len: usize,
) -> i32 {
    let mut guard = state().lock().unwrap();
    let name = match read_utf8(name_ptr, name_len) {
        Ok(s) if !s.is_empty() => Some(s),
        Ok(_) => None,
        Err(e) => {
            guard.last_out = e.into_bytes();
            return 1;
        }
    };
    let detail = match read_utf8(detail_ptr, detail_len) {
        Ok(s) => s,
        Err(e) => {
            guard.last_out = e.into_bytes();
            return 1;
        }
    };
    let res = guard.session.inspect(name.as_deref(), &detail);
    store_json_result(&mut guard, res)
}

/// Run an O(1) CoW transaction op: `begin`, `commit`, `rollback`, `undo`, `redo`, `status`, `reset`.
///
/// # Safety
/// `op_ptr..op_ptr+op_len` must be valid readable memory.
#[no_mangle]
pub unsafe extern "C" fn rc_tx(op_ptr: *const u8, op_len: usize) -> i32 {
    let mut guard = state().lock().unwrap();
    let op = match read_utf8(op_ptr, op_len) {
        Ok(s) => s,
        Err(e) => {
            guard.last_out = e.into_bytes();
            return 1;
        }
    };
    let res = guard.session.tx(&op);
    store_json_result(&mut guard, res)
}

/// Export an evaluated asset directly to raw bytes (`glb`, `wind_glb`, `quad_png`,
/// `wind_sheet_png`, `pp2_pos_exr`, `pp2_dir_exr`, `impostor_albedo_png`,
/// `impostor_normal_png`, `impostor_depth_png`, `impostor_proxy_glb`, `impostor_json`).
///
/// # Safety
/// Input pointer ranges must be valid readable memory when their length is non-zero.
#[no_mangle]
pub unsafe extern "C" fn rc_export(
    name_ptr: *const u8,
    name_len: usize,
    fmt_ptr: *const u8,
    fmt_len: usize,
    target_ptr: *const u8,
    target_len: usize,
) -> i32 {
    let mut guard = state().lock().unwrap();
    let name = match read_utf8(name_ptr, name_len) {
        Ok(s) => s,
        Err(e) => {
            guard.last_out = e.into_bytes();
            return 1;
        }
    };
    let fmt = match read_utf8(fmt_ptr, fmt_len) {
        Ok(s) => s,
        Err(e) => {
            guard.last_out = e.into_bytes();
            return 1;
        }
    };
    let target_str = match read_utf8(target_ptr, target_len) {
        Ok(s) => s,
        Err(e) => {
            guard.last_out = e.into_bytes();
            return 1;
        }
    };
    let target = if target_str.is_empty() {
        None
    } else {
        match EngineTarget::parse(&target_str) {
            Some(t) => Some(t),
            None => {
                guard.last_out = format!("unknown target `{target_str}`").into_bytes();
                return 1;
            }
        }
    };
    match guard.session.export_asset_bytes(&name, &fmt, target) {
        Ok(bytes) => {
            guard.last_out = bytes;
            0
        }
        Err(e) => {
            guard.last_out = e.into_bytes();
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_ffi_eval_tx_and_export_roundtrip() {
        rc_reset();
        let script = r#"
units("m"); seed(42); target("threejs");
pine = tree("scots_pine", height=12.0) | auto_rig(buckling_margin=2.0)
"#;
        unsafe {
            let rc = rc_eval(script.as_ptr(), script.len());
            assert_eq!(rc, 0);
            let out = std::slice::from_raw_parts(rc_result_ptr(), rc_result_len());
            let val: serde_json::Value = serde_json::from_slice(out).unwrap();
            assert_eq!(val["changed"][0]["name"], "pine");
            assert_eq!(val["changed"][0]["wood_nm"], 0);
            assert!(val["changed"][0].get("lint").is_none());

            let name = "pine";
            let fmt = "glb";
            let rc_glb = rc_export(
                name.as_ptr(),
                name.len(),
                fmt.as_ptr(),
                fmt.len(),
                std::ptr::null(),
                0,
            );
            assert_eq!(rc_glb, 0);
            let glb = std::slice::from_raw_parts(rc_result_ptr(), rc_result_len());
            assert_eq!(&glb[0..4], b"glTF");
        }
    }
}
