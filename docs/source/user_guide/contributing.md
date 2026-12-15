# Advanced: Contributing to quadrants

The requirements in "Reporting a bug", "Requesting a feature", and "Contributing code" below apply to external contributors, including agents acting on their behalf. Maintainers and agents acting at their direction are exempt from these contribution eligibility requirements, including the requirements for a self-reported issue and a personal use case, and the restriction on standalone typo, formatting, and documentation PRs. The development guidance in the rest of this document applies to everyone.

## Reporting a bug

**A good bug report is the most useful contribution you can make.** The limiting factor of progress is understanding what needs to change, then reviewing, validating, and maintaining it.

A bug is incorrect behavior that a script using the public Quadrants API can trigger. An internal implementation limitation that no such script reaches is not a bug; internal functions only need to handle the inputs Quadrants passes them.

- Search existing issues and discussions before opening an issue.
- Describe how the bug blocks your own practical application of Quadrants: what you are building and what fails. A synthetic reproducer alone does not demonstrate a real use case.
- Provide a standalone minimal reproduction script using the public Quadrants API. If that is not possible, share the relevant application code rather than only describing it in prose.
- Follow the bug report template, including the expected behavior and environment details.

## Requesting a feature

Describe the problem you want to solve and your real use case: what you are building with Quadrants and what is blocking you. Feature requests are prioritized against the project roadmap, with no commitment on whether or when they will be implemented.

## Contributing code

A pull request must address an issue that you opened, by fixing a bug as defined above or implementing a feature request. A partial fix is acceptable when it stands on its own merits, such as unblocking some use cases or fixing some failure cases.

If someone else already reported the issue, do not open a duplicate. Instead, post a comment on the existing issue that meets every requirement of a new bug report or feature request, starting with how it blocks your own practical application of Quadrants. Link that comment in your pull request. Simply implementing someone else's issue, including by passing it to an AI agent, does not meet these requirements.

Other changes, including standalone typo, formatting, and documentation fixes, must be reported through an issue instead of a pull request.

## Good practice reminder

* *testing*: Any new features or modified code should be tested. see [unit_testing.md](unit_testing.md)
* *format/linter*: Before pushing any commits, ensure you set up `pre-commit` and run it using `pre-commit run -a`
* No need to force push to keep a clean history as the merging is eventually done by squashing commits.

## Running tests

Run the test suite with `python tests/run_tests.py`. CLI arguments are forwarded to pytest. For example, to run only Metal tests matching a keyword:

```
python tests/run_tests.py --arch metal -k "test_cholesky"
```

The target architecture can also be set via the `QD_WANTED_ARCHS` environment variable (comma-separated, e.g. `QD_WANTED_ARCHS=metal,vulkan`).

### Kernel compilation cache

During test runs, compiled kernels are cached to disk so that the same kernel is not recompiled after each `qd.reset()`/`qd.init()` cycle.

A fresh, empty cache directory is created for each test session by pytest's [`tmp_path_factory`](https://docs.pytest.org/en/stable/how-to/tmp_path.html) (typically under `/tmp/pytest-of-<user>/pytest-<N>/qdcache0/`). Old session directories are cleaned up automatically by pytest's retention policy. This cache is separate from the user-facing `~/.cache/quadrants/` cache.

## Creating your build/dev environment

It is recommended to use a virtual env. Quadrants supports Python 3.12-3.14 for building and testing. However, `pre-commit` is configured with a pinned Python `3.12` to ensure consistent formatting, so you will need Python 3.12 available for running pre-commit hooks.

After cloning, make sure to initialize submodules:

```
git submodule update --init --recursive
```

`uv` could be handy when initializing such an environment:

```
# create the venv for development
uv venv --python 3.12

# activate it
source .venv/bin/activate

# install deps groups from pyproject.toml
uv pip install --group dev --group test
```

## `build.py`

`build.py` is a python script to automatically set up the build environment for you before invoking the build commands:

* `LLVM libraries`: downloads an archive for [LLVM](https://llvm.org/) libraries (a library for building compilers), decompresses it and sets `LLVM_DIR`.
* `clang`: depending on the platform, download `clang` or just check if available with the right version.

`build.py` can be used at least two ways:

* `build.py wheel` to build the wheel (via [scikit-build-core](https://scikit-build-core.readthedocs.io/en/latest/), i.e. `pip wheel`)
* `build.py --shell` to enter a shell with environment variables set up as with `build.py wheel` in order to let you invoke yourself the commands.

For incremental development, do an editable install ([scikit-build-core](https://scikit-build-core.readthedocs.io/en/latest/) "redirect" mode: the compiled core is installed and rebuilt on demand, Python edits are live):

```
./build.py --shell # run a new shell with environment variables
pip install --no-build-isolation -e . -Ceditable.rebuild=true
```

To write the environment variables to a file, use `./build.py -w [filename]`. For example:

```
./build.py -w env.sh
source env.sh
pip install --no-build-isolation -e . -Ceditable.rebuild=true
```

`build.py` reads and exports `CMAKE_ARGS` (scikit-build-core's CMake-args passthrough), so sourcing `env.sh` (or using `--shell`) is enough to make the configured options available to the build.

## Building the package for release purposes

To build the release package:

```
./build.py wheel
```

We use `cmake` to build the C++ core. scikit-build-core puts the CMake build tree under `build/{wheel_tag}`, where the wheel tag encodes the Python version and host platform. For example: `build/cp312-cp312-linux_x86_64`.

You can modify the cmake options to your liking in order to enable or disable some features you need or don't need. To discover them, you can use [ccmake](https://cmake.org/cmake/help/latest/manual/ccmake.1.html):

```
ccmake build/cp312-cp312-linux_x86_64
```

You could then set the environment variable `CMAKE_ARGS` (scikit-build-core's CMake-args passthrough) to configure the build. `build.py` reads it, layers on the toolchain options it manages, and exports it back. For instance, to disable the CUDA and AMDGPU backends:

```
export CMAKE_ARGS="-DQD_WITH_CUDA=OFF -DQD_WITH_AMDGPU=OFF"
```

To direct `cmake` where to look at for some dependencies, for example `LLVM`, you could either use an environment variable `LLVM_DIR` or specify the cmake option `LLVM_ROOT`:

```
# using an env var
export LLVM_DIR="/path/to/llvm/"
# or with a cmake option
export CMAKE_ARGS="$CMAKE_ARGS -DLLVM_ROOT=/path/to/llvm"
```

### Building with the AMD GPU backend (Linux)

The AMD GPU backend is Linux-only (it is force-disabled on macOS and Windows) and is off by default, so enable it explicitly through `CMAKE_ARGS`:

```
./build.py --shell
CMAKE_ARGS="-DQD_WITH_AMDGPU=ON -DQD_WITH_CUDA=OFF" pip install --no-build-isolation -e . -v
```

## CI checks

Pull requests are validated by several CI jobs. Most run automatically; a failing check blocks merge.

### Pre-commit / linters (`linters.yml`)

Runs `pre-commit run -a` which enforces:

- **black** — Python formatting with a 120-character line limit
- **clang-format** — C/C++ formatting
- **trailing-whitespace** and **end-of-file-fixer** — whitespace hygiene
- **ruff** — Python linting
- **pylint** — additional Python linting (scoped to `python/quadrants/`)

You can run these locally with `pre-commit run -a` after `pip install pre-commit`.

### Other CI jobs

- **pyright** (`pyright_linter.yml`) — Python type checking
- **clang-tidy** (`clang_tidy.yml`) — C++ static analysis
- **check-markup-links** (`check_markup_links.yml`) — validates links in documentation
- **linux / macosx / win** — build and test on each platform
- **test-gpu** — GPU-specific tests
- **coverage report** — a one-line diff coverage summary is posted as a PR comment on each push, linking to the full annotated report. This includes kernel-level branch coverage. See [Kernel code coverage](kernel_coverage.md) for details.

### Line wrapping check (`check_wrapping.yml`)

Uses an AI agent to check that lines in changed files follow wrapping conventions:

- **Markdown files (`.md`)**: lines should not be hard-wrapped. Each paragraph should be a single long line.
- **Code comments and docstrings**: lines should be wrapped at 120 characters, not at 80.

The check runs only on lines changed in the PR and reports up to 3 violations. This check is delayed by 30 minutes, to avoid running repeatedly if multiple commits pushed with a short delay between each.

### Non-ASCII character check (`check_non_ascii.yml`)

Fails the PR if any newly added line in a changed code or documentation file contains a non-ASCII character (any character with a code point above U+007F). Only added lines are inspected, so pre-existing non-ASCII content does not block unrelated PRs. The check covers common source and doc file types (`.md`, `.rst`, `.txt`, `.py`, `.pyi`, `.c`, `.cc`, `.cpp`, `.cxx`, `.h`, `.hpp`, `.hxx`, `.cu`, `.cuh`).

The log prints a summary of every violation as `<file>:<line>:<column>:` followed by the offending character's code point, `repr`, and Unicode name. Replace flagged characters with their ASCII equivalents (e.g. straight quotes instead of curly quotes, `-` instead of an em dash, a normal space instead of a non-breaking space). You can run it locally with `git diff origin/main...HEAD | python python/tools/check_non_ascii.py`.

### Deleted comments check (`check_deleted_comments.yml`)

Uses an AI agent to check that comments and docstrings have not been unnecessarily deleted. Reports up to 10 violations. This check is delayed by 30 minutes, to avoid running repeatedly if multiple commits pushed with a short delay between each.

### Test coverage check (`check_test_coverage.yml`)

Uses an AI agent to verify that new or modified source code in a PR has corresponding test coverage. The agent examines the diff of non-test source files and cross-references them against test files in the repo (existing or added in the PR). It flags up to 5 violations. This check is delayed by 30 minutes, to avoid running repeatedly if multiple commits pushed with a short delay between each.

### Feature factorization check (`check_feature_factorization.yml`)

Uses an AI agent to flag feature-specific code being piled into heavily-tracked core files when it could live in its own feature-specific file instead. The concern is not that the new code is in the "wrong" place semantically — it is usually topically related to the host file — but that the host file is already a hot, central, frequently-edited file, and adding more self-contained feature code to it makes review, merge conflicts, and future churn worse. The fix is almost always to extract the feature-specific block (top-level function, class, large block, or even a cluster of new methods on an existing class) into its own module, with the host file delegating to it via a narrow interface.

The agent reports up to 5 violations, each annotated with the host file's hotness numbers (commits / authors / size). This check is delayed by 30 minutes, to avoid running repeatedly if multiple commits pushed with a short delay between each.

### Doc quality check (`check_doc_quality.yml`)

Uses an AI agent to review documentation changes for an end-user audience (someone writing Quadrants kernels in Python, not a compiler engineer).


Let's first define an *advanced / internal section* as a clearly-marked section whose heading contains "Advanced", "Under the hood", "Internals", or "Implementation"; it targets a more advanced reader rather than the typical end user.


For each `docs/**/*.md` file added or modified in the PR, the CI agent reads the entire current file (not just the diff) and checks three things:
- (1) **undefined terms** — a term a typical user is unlikely to know (specialized or internal jargon, project-specific abbreviations) must be defined at its first use in that file, either inline or via a link to a doc that defines it, unless that first use is inside an advanced / internal section;
- (2) **end-user relevance** — internal / implementation / contributor-only material must be confined to an advanced / internal section;
- (3) **reading order** — information must be ordered so a first-time reader can follow the file top-to-bottom in one pass, without forward references (a passage that can only be understood by reading something introduced later in the same file).

The following do not count as violations: references to public APIs that the author links to their docs and/or labels as public; brief reader-directed pointers suggesting the reader could contribute upstream or file an issue; the core public API vocabulary a user already knows (e.g. `@qd.kernel`, `@qd.func`, `qd.Template`, fields, ndarrays); and, for the reading-order check, an overview/roadmap near the top, optional "see below" pointers (where the current passage still reads fine on its own), and backward references.

The agent reports up to 10 violations. This check is delayed by 30 minutes, to avoid running repeatedly if multiple commits pushed with a short delay between each.

### PR change report (`pr_change_report.yml`)

Posts a fresh PR comment on every push. The comment is a single line: the totals (file count, code lines added, code lines removed) formatted as a markdown link to the workflow run summary page, which contains the full per-file / per-function breakdown. "Code lines" exclude blank lines, comment-only lines, and (in Python) lines whose only token content is a string literal (i.e. docstrings and continuation lines of multi-line strings). C/C++ `/* ... */` block comments are stripped before counting.

The number columns in the report (without a `+` or `-` sign) are code-line counts in the BASE (pre-PR) version: file size before this PR (0 for newly-added files), function body size before this PR (0 for new functions; original body size for deleted functions). `+<n>` / `-<n>` are code lines added / removed by this PR.

Files are sorted by added lines descending. Within each file, functions are split into a `New:` group (added by this PR), an `Existing:` group (modified by this PR), and a `Deleted:` group (removed by this PR), and within each group sorted by added lines descending, then removed lines descending. Files that are deleted in their entirety appear as a single per-file row (so the totals stay accurate) but skip the per-function breakdown. Sample shape:

```
quadrants/program/program_stream.cpp 0 +151
    New:
      StreamManager::create_event()             0     +18
      StreamManager::create_stream()            0     +18
      StreamManager::record_event()             0     +15
      StreamManager::destroy_event()            0     +13
      StreamManager::destroy_stream()           0     +13

python/quadrants/lang/stream.py 0 +111
    New:
      Event.destroy()             0      +9
      Stream.destroy()            0      +9
      Event._destroy_prog()       0      +8
      Stream._destroy_prog()      0      +8
      Event.__del__()             0      +7

quadrants/program/legacy_stream.cpp 42 -42
    # entire file deleted (per-function breakdown skipped)
```

The `0` in the LoC column for the two new files reflects that both files did not exist before this PR (their pre-PR code-line count is 0). The `42 -42` row for `legacy_stream.cpp` is a fully-deleted file: 42 code lines existed before this PR and all 42 were removed.

This check is delayed by 30 minutes, to avoid running repeatedly if multiple commits pushed with a short delay between each.

## Advanced

### CI Convention about compilers/LLVM

Quadrants comprises at least three important parts:

1. `quadrants` host runtime: Made with a mix of Python and C++. The C++ core is compiled using the OS default C/C++ compiler.
2. `quadrants` device runtime (bitcode): C++ code compiled using `clang++` from the distribution/OS. Using `clang++` is required as it has to support the same targets as `LLVM`.
3. `LLVM` libraries used by host runtime: statically or dynamically linked, used to lower the kernel's final IR to machine code on the host. The CI uses an LLVM version compiled from source.

### Running hand-edited IR or PTX

A dump written by `QD_DUMP_IR` (see [Dumping compiled IR](./debug.md#dumping-compiled-ir)) can be edited and fed back in, which is a quick way to try an instruction sequence by hand before changing codegen. `QD_LOAD_IR=1` makes the LLVM backends reparse `<debug_dump_path>/<task>_llvm.ll` instead of using the module they just built, and `QUADRANTS_LOAD_PTX=1` makes the CUDA backend read `<debug_dump_path>/<name>.ptx` instead of the PTX it just compiled. Both are read as integers, so `0` leaves them off.

Both caches have to be off in the script under test, since the replacement files are only read while a kernel is being compiled and a cached kernel is handed back without compiling. `qd.init` raises a `ValueError` rather than let an already-cached kernel keep silently running its old code. Use `qd.init` options or the corresponding `QD_OFFLINE_CACHE=0` and `QD_SRC_KEYED_CACHE=0` environment variables:

```python
qd.init(arch=qd.cuda, offline_cache=False, src_keyed_cache=False)
```

```bash
QD_DUMP_IR=1 QD_DEBUG_DUMP_PATH=/tmp/ir python my_script.py  # dump, then edit the files under /tmp/ir
QD_LOAD_IR=1 QD_DEBUG_DUMP_PATH=/tmp/ir python my_script.py  # run what you edited
```

### Building LLVM for debugging it

Sometimes, it could be useful to have a `LLVM` version that allows to print intermediate passes or with debug symbols to find out where and why LLVM fails (for example, when Instruction Selection fails). To do so you would have to build LLVM by yourself. If so, you should take some inspiration from our [CI pipeline to build LLVM](https://github.com/Genesis-Embodied-AI/quadrants-sdk-builds/blob/main/.github/workflows/llvm-ci.yml) to tweak a little bit to your liking (and not enable/disable options that would create discrepancies).

You can then use `LLVM_DIR` to point to the `LLVM` build directory.
