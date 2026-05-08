# AGENTS.md

## Purpose
This project is educational. Optimize for code that is easy to read, reason about, and modify. Prefer clarity and maintainability over production-level complexity.

## Core Principles
- Keep concerns separated by module responsibility.
- Keep modules small and focused.
- Keep behavior explicit rather than clever.
- Keep data flow obvious across layers.
- Prefer simple, testable functions.

## Segregation of Concerns
- `agent/cli.py`: command parsing, user I/O, command dispatch only.
- `agent/main.py`: interactive chat loop orchestration only.
- `agent/chat_bootstrap.py`: chat runtime setup and config validation.
- `agent/app_context.py`: env parsing and shared client/tool factory functions.
- `agent/agents.py`: load/validate agent configs and build agent prompt sections.
- `agent/memory_config.py`: load/validate memory strategy config.
- `agent/memory_store.py`: in-memory memory structures and selection logic.
- `agent/memory_files.py`: filesystem persistence for memory entries.
- `agent/memory_runtime.py`: memory derivation + injection orchestration.
- `agent/qdrant_ops.py`: vector/embedding + Qdrant-specific operations.
- `agent/paths.py`: project path helpers.

Rule: do not mix infrastructure code (Qdrant/OpenAI clients), config parsing, and presentation logic in the same function unless the code is trivial.

## Modularization Guidelines
- Prefer composition over large classes.
- Keep public interfaces narrow and explicit.
- Introduce data classes for structured values passed between modules.
- Keep side effects near boundaries (CLI, filesystem, network).
- Keep business logic pure where possible.

## Readability Standards
- Use descriptive names (`memory_type`, `agent_id`, `score_threshold`) over abbreviations.
- Keep functions short; split when a function does multiple conceptual steps.
- Use guard clauses for validation and early exits.
- Add brief comments only for non-obvious logic.
- Avoid hidden mutation and implicit shared state.

## Config and Schema Evolution
- Treat YAML config parsing as a strict contract.
- Validate all required fields with clear error messages.
- Add new fields in a backward-conscious way when possible.
- Keep example config files up to date with schema changes.

## Error Handling (Educational Style)
- Fail fast on invalid config.
- Fail gracefully on optional external dependencies (e.g., missing vector collection).
- Return clear, actionable error messages to CLI users.
- Avoid broad silent failures unless they are intentionally non-critical.

## Prompt and Memory Design
- Keep prompt construction isolated from transport code.
- Make memory injection strategy explicit per memory type.
- Keep derivation rules transparent and easy to inspect.
- When adding heuristics, document intent in code comments.

## CLI Design
- Each command should have one obvious responsibility.
- No command should require reading unrelated modules to understand behavior.
- If no command is provided, show help.
- Keep command output concise and structured.

## Refactoring Guidance
When changing behavior:
1. Identify the owning module first.
2. Make the smallest coherent change in that module.
3. Only then update orchestrators/callers.
4. Update docs/config examples in the same change.

## What to Avoid
- Large "god" modules.
- Cross-module circular imports.
- Embedding business rules directly in CLI parsing.
- Repeating schema validation logic in multiple places.
- Premature production concerns that obscure learning goals.

## Documentation Expectations
- Keep README aligned with actual commands and config fields.
- Prefer concrete examples over abstract explanations.
- Document new config keys and defaults immediately.

## Decision Rule
If two approaches both work, choose the one that a new learner can understand in one reading.
