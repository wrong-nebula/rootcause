//! Forma-style 4-tool stdio MCP server (`eval`, `inspect`, `tx`, `export`) with <1,000 token schema.
//! Supports both newline-delimited JSON-RPC 2.0 (MCP stdio spec) and `Content-Length` framing.

use rootcause_core::EngineTarget;
use rootcause_export::RootcauseSession;
use serde_json::{json, Value};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;

/// Compact 4-tool MCP schema (<500 tokens total, well under the <1,000 token M1.5 gate).
pub fn mcp_tools_schema() -> Value {
    json!([
        {
            "name": "eval",
            "description": "Evaluate a Rootcause-Pipe script in the CoW scene. Optional `out` + `out_dir` fuses export in 1 turn. Omits `lint` when clean.",
            "inputSchema": {
                "type": "object",
                "required": ["script"],
                "properties": {
                    "script": { "type": "string", "description": "Rootcause-Pipe DSL code" },
                    "out": { "type": "array", "items": { "type": "string" }, "description": "Optional fused export formats: glb, quad_png, wind_sheet, pp2, impostor, manifest" },
                    "out_dir": { "type": "string", "description": "Directory for fused export (default ./out)" }
                }
            }
        },
        {
            "name": "inspect",
            "description": "Inspect an asset (`summary|biomech|impostor|skeleton|growth[/year]`), `list` scene, or read `spec`/`gbnf`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "detail": { "type": "string", "description": "Use species for the global research catalog, branches for the current skeleton, or growth/0 through growth/60 for recorded years" }
                }
            }
        },
        {
            "name": "tx",
            "description": "O(1) CoW transaction & undo/redo control.",
            "inputSchema": {
                "type": "object",
                "required": ["op"],
                "properties": {
                    "op": { "type": "string", "enum": ["begin", "commit", "rollback", "undo", "redo", "status", "reset"] }
                }
            }
        },
        {
            "name": "export",
            "description": "Export a scene asset to disk for Three.js, Godot 4, Unity, or UE5.",
            "inputSchema": {
                "type": "object",
                "required": ["name", "out_dir"],
                "properties": {
                    "name": { "type": "string" },
                    "out_dir": { "type": "string" },
                    "target": { "type": "string", "enum": ["three_js", "godot4", "unity", "unreal5"] },
                    "formats": { "type": "array", "items": { "type": "string" } }
                }
            }
        }
    ])
}

/// Handle one decoded JSON-RPC 2.0 MCP message and return an optional response payload.
pub fn handle_mcp_request(session: &mut RootcauseSession, req: &Value) -> Option<Value> {
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let id = req.get("id").cloned();

    // JSON-RPC notifications (no `id`) receive no response.
    if id.is_none() && method.starts_with("notifications/") {
        return None;
    }
    let id = id.unwrap_or(Value::Null);

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "rootcause", "version": "0.1.0" }
            }
        })),
        "ping" => Some(json!({ "jsonrpc": "2.0", "id": id, "result": {} })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": mcp_tools_schema() }
        })),
        "tools/call" => {
            let params = req.get("params").cloned().unwrap_or(Value::Null);
            let name = params.get("name").and_then(|s| s.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

            let call_res: Result<Value, String> = match name {
                "eval" => {
                    let script = args
                        .get("script")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| "missing `script`".to_string());
                    script.and_then(|s| {
                        let mut report = session.eval_script(s)?;
                        if let Some(out_arr) = args.get("out").and_then(|v| v.as_array()) {
                            let formats: Vec<String> = out_arr
                                .iter()
                                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                                .collect();
                            if !formats.is_empty() {
                                let out_dir = args
                                    .get("out_dir")
                                    .and_then(|s| s.as_str())
                                    .unwrap_or("out");
                                let mut files = Vec::new();
                                for item in &report.changed {
                                    let exported = session.export_asset_to_dir(
                                        &item.name,
                                        Path::new(out_dir),
                                        None,
                                        &formats,
                                    )?;
                                    files.extend(exported);
                                }
                                report.exported_files = files;
                            }
                        }
                        Ok(serde_json::to_value(report).unwrap())
                    })
                }
                "inspect" => {
                    let asset = args.get("name").and_then(|s| s.as_str());
                    let detail = args
                        .get("detail")
                        .and_then(|s| s.as_str())
                        .unwrap_or("summary");
                    session.inspect(asset, detail)
                }
                "tx" => {
                    let op = args
                        .get("op")
                        .and_then(|s| s.as_str())
                        .unwrap_or("status");
                    session.tx(op)
                }
                "export" => {
                    let asset = args
                        .get("name")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| "missing `name`".to_string());
                    let out_dir = args
                        .get("out_dir")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| "missing `out_dir`".to_string());
                    let target = args
                        .get("target")
                        .and_then(|s| s.as_str())
                        .and_then(EngineTarget::parse);
                    let formats: Vec<String> = args
                        .get("formats")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                                .collect()
                        })
                        .unwrap_or_default();
                    asset.and_then(|a| {
                        out_dir.and_then(|d| {
                            let files = session.export_asset_to_dir(a, Path::new(d), target, &formats)?;
                            Ok(json!({ "ok": true, "asset": a, "files": files }))
                        })
                    })
                }
                other => Err(format!("unknown MCP tool `{other}`")),
            };

            match call_res {
                Ok(val) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": serde_json::to_string(&val).unwrap() }],
                        "isError": false
                    }
                })),
                Err(msg) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": msg }],
                        "isError": true
                    }
                })),
            }
        }
        other => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("method not found: `{other}`") }
        })),
    }
}

/// Run the 4-tool stdio MCP server loop until EOF.
pub fn run_stdio_mcp_server() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut out = stdout.lock();
    let mut session = RootcauseSession::new();
    let mut line = String::new();

    loop {
        line.clear();
        let n = match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        let _ = n;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Auto-detect Content-Length framing vs newline-delimited JSON-RPC
        let (payload, use_content_length) = if trimmed.to_ascii_lowercase().starts_with("content-length:") {
            let len: usize = trimmed["content-length:".len()..]
                .trim()
                .parse()
                .unwrap_or(0);
            // Consume remaining headers until empty line
            loop {
                line.clear();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                    break;
                }
            }
            let mut buf = vec![0u8; len];
            if reader.read_exact(&mut buf).is_err() {
                break;
            }
            (String::from_utf8_lossy(&buf).into_owned(), true)
        } else {
            (trimmed.to_string(), false)
        };

        let req: Value = match serde_json::from_str(&payload) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                let _ = write_mcp_msg(&mut out, &err, use_content_length);
                continue;
            }
        };

        if let Some(resp) = handle_mcp_request(&mut session, &req) {
            if write_mcp_msg(&mut out, &resp, use_content_length).is_err() {
                break;
            }
        }
    }
}

fn write_mcp_msg<W: Write>(out: &mut W, msg: &Value, use_content_length: bool) -> io::Result<()> {
    let body = serde_json::to_string(msg).unwrap();
    if use_content_length {
        write!(out, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
    } else {
        writeln!(out, "{body}")?;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_schema_is_compact_under_1000_tokens() {
        let schema_str = serde_json::to_string(&mcp_tools_schema()).unwrap();
        // Conservative token estimate (~3.5 chars/token); 1000 tokens ~= 3500 chars.
        let est_tokens = (schema_str.len() as f32 / 3.5).ceil() as usize;
        assert!(
            est_tokens < 1000,
            "MCP schema exceeded 1000-token budget: ~{est_tokens} tokens ({} chars)",
            schema_str.len()
        );
    }

    #[test]
    fn mcp_4_tool_transaction_and_eval_roundtrip() {
        let mut session = RootcauseSession::new();
        let init = handle_mcp_request(
            &mut session,
            &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
        )
        .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "rootcause");

        let list = handle_mcp_request(
            &mut session,
            &json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        )
        .unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 4);

        // Begin CoW tx -> eval banana -> inspect -> rollback -> verify empty!
        let _ = handle_mcp_request(
            &mut session,
            &json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"tx","arguments":{"op":"begin"}}}),
        );
        let ev = handle_mcp_request(
            &mut session,
            &json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"eval","arguments":{"script":"seed(42); b = tree(\"banana\", age=0.6)"}}}),
        )
        .unwrap();
        assert_eq!(ev["result"]["isError"], false);
        let body: Value = serde_json::from_str(ev["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(body["changed"][0]["name"], "b");
        assert!(body["changed"][0].get("lint").is_none(), "clean lint must emit 0 tokens!");

        let _ = handle_mcp_request(
            &mut session,
            &json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"tx","arguments":{"op":"rollback"}}}),
        );
        assert!(session.asset_names().is_empty());
    }
}
