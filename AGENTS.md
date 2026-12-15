# AGENTS.md

Instructions for AI coding agents and AI code-review agents working in this repository.

## Code style

- Wrap lines at 120 columns. Do not wrap lines in `.md` files.
- Add a blank line after a `return` statement or a statement that raises an exception.
- Add parameter and return type annotations to all function and method declarations.
- Do not use double backticks. Single backticks are allowed.
- Use only ASCII characters.

## Follow the pull request template

Before creating or updating a pull request, read `.github/pull_request_template.md` and follow its instructions for the title and description. Before submitting, compare the final title and body against the template. Apply this even when using CLI commands or APIs.

## Minimize contact area between new and existing code

In order to reduce the risk of changes, changes should minimize the "contact area" between new code and existing code where possible. This applies especially to new and experimental features.

- Ideally, a new feature should be added in new files as much as possible, and modifications to existing code kept to a minimum.
- When there is a choice of two ways to implement a new feature, and one is more integrated and one is more partitioned, choose the more partitioned one - the one with the minimum contact area with existing code.
- When existing code must be touched, keep the diff small and localized.

Code-review agents: flag PRs that unnecessarily expand the contact area with existing code when a more partitioned alternative is feasible.

## Reject combinatorial edge cases by default

When a request combines several overlapping concepts whose interactions create a combinatorial number of edge cases and corner cases, reject those cases by default rather than adding special handling for every combination. Keep the supported behavior focused on the cases the request requires.

Reject unsupported combinations explicitly with clear errors, and describe the limitations. Add support for an edge case or corner case when the request explicitly requires it; do not expand support merely because the combination is possible.

Code-review agents: flag unnecessary handling of combinatorial edge cases and corner cases beyond the requested scope.

## Keep user-facing docs in sync with public API changes

Any change that modifies the public API in any way, or changes its usage, should have associated changes or additions to the docs in the `docs/` folder.

- Very low-level things (e.g. tightening up of exception messages and similar) do not need to be documented.
- Documentation should be targeted at end-users of Quadrants, not at Quadrants developers.

Code-review agents: flag PRs that change the public API or its usage without corresponding `docs/` updates.

## Prefer the highest-level language that gives similar performance

Code should be written in the highest-level language possible that will give similar performance to a lower-level alternative.

- Prefer Python to C++.
- Prefer `.cu` to `.ptx`.
- Prefer C/C++ over LLVM IR.
- Prefer C/C++ to LLVM Builder.
- Prefer Python over Bash.

Only drop down to a lower-level language when there is a concrete performance (or other technical) reason that the higher-level option cannot meet.

Code-review agents: flag PRs that use a lower-level language than necessary when a higher-level option would give similar performance.

## Use explicit, imperative method names

Method names must start with a verb in the imperative, such as `get`, `create`, `validate`, or `update`. Name the action the method performs, including validation when that is part of its purpose.

Event callbacks may start with `on_` (including private names such as `_on_reset`). Names required by a base class, protocol, framework, or Python special method are also exempt from the imperative-verb requirement.

Prefer explicit names over short names or abbreviations. For example, use `validate_and_get_final_field_names` rather than `final_field_names` when the method both validates fields and returns their names.

## Describe what each test checks

Give each test a concise docstring stating the concrete behavior it checks. Write it like the opening sentence of an answer to "What does this test check?", usually starting with "Check that..." or "Check...".

- Describe the relevant input or situation and the expected result.
- Match the actual assertions. A test that builds a disk signature does not necessarily test saving or loading a disk cache.
- Prefer observable behavior over implementation details, unless the test specifically checks an internal mechanism.
- Avoid historical explanations, vague terms, and simply restating the function name.
- Add further sentences only when needed to explain distinct cases or an important limitation.

Example:

```python
"""Check that an unused unsupported dataclass member does not prevent disk-cache reuse."""
```
