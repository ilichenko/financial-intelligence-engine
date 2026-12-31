---
name: python-engineering-quality
description: Review and refactor Python code in this project for maintainable design, typed contracts, PEP 8 and PEP 257, error handling and pytest coverage. Use for Python implementation and code quality work.
---

# Python quality

Follow pyproject.toml for Python compatibility, strict typing and formatting. Trace callers before changing a contract. Check public API docstrings, return types, imports, naming, meaningful constants and exception chains. Use typed models at input boundaries and Literal or enums for finite states. Preserve exact Decimal arithmetic, physical PDF pages, evidence scope and raw reported units.

Review functions over 50 lines, many parameters, deep nesting or high branch counts for mixed responsibilities. Prefer simple functions, early exits and composition. Extract a helper around a real decision or repeated operation. Keep adapters out of domain logic. Avoid new dependencies, broad suppressions and speculative abstractions. Check timeouts, resource cleanup and credential handling.

For verification run these from the project root using the project environment.

    .venv/bin/ruff format --check app scripts database tests .agents/skills
    .venv/bin/ruff check app scripts database tests .agents/skills
    .venv/bin/ruff check --select D100,D101,D102,D103 app
    .venv/bin/mypy
    .venv/bin/python -m pytest --cov=app --cov-branch --cov-report=term-missing:skip-covered

Review public docstrings and PEP conventions manually beyond the enabled Ruff rules. Keep the 85% overall coverage gate and aim for 95–100% on critical logic. Read uncovered branches and distinguish missed risks from incidental lines. Use parametrized pytest cases for success, failure, boundaries and regressions. Mock external providers where necessary. Run [the integration workflow](../fie-integration/SKILL.md) for storage, API, retrieval or end-to-end changes. Report checks actually run and any gaps.
