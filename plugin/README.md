# Rootcause Antigravity Plugin

Packages Rootcause's 4-tool stdio MCP server (`eval`, `inspect`, `tx`, `export`; `~354` tokens) and `rootcause` authoring skill as a single installable Antigravity plugin bundle.

## Local Installation (Antigravity)

1. Build and install the `rootcause` binary onto your `PATH`:
   ```bash
   cargo build --release -p rootcause-cli
   cp target/release/rootcause /usr/local/bin/rootcause   # or ~/.cargo/bin/rootcause
   ```
2. Symlink (or copy) this `plugin/` directory into `~/.gemini/config/plugins/rootcause`:
   ```bash
   ln -s "$(pwd)/plugin" ~/.gemini/config/plugins/rootcause
   ```
3. Enable **Rootcause Nature & World Engine** in Antigravity Customizations.
