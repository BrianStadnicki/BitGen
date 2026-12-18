 - ensure there aren't any python type errors where possible
 - monitor for correctness regressions with scripts/check_counts.py
 - When debugging match count issues and you narrow it down to a small sample run, add that case to the test cases
 - comment for describing how/why, not what

# Serena Python Workflow

When reading, exploring, or editing Python code in this repository:

1. Initialize Serena once per session via `call_mcp_tool`:
   - Call `serena:initial_instructions` to get a `session` id.
   - Call `serena:activate_project` with `project="/workspaces/BitGen"` and that `session`.
   - Read `mem:core` (via `s.mem.read_memory("core")`) when starting unfamiliar work.
2. Prefer `serena:serena_repl` over `read_file` / `grep` / `edit_file` for Python:
   - Overview & search: `s.lsp.get_symbols_overview(...)`, `s.lsp.find_symbol(...)`, `s.lsp.find_referencing_symbols(...)`
   - Refactoring & edits: `s.lsp.rename_symbol(...)`, `s.lsp.safe_delete_symbol(...)`, `s.edit.replace_symbol_body(...)`, `s.edit.replace_content(...)`
   - Diagnostics: `s.lsp.get_diagnostics_for_file(...)`
   - Batch independent `s.*` calls in one `serena_repl` tuple expression to minimize round-trips.
