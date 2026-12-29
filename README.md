# velari-suite
[![License](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-orange)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![X](https://img.shields.io/badge/X-@akamlani-blue?logo=x&logoColor=white)](https://x.com/akamlani)
[![Build Status](https://github.com/akamlani/velari-suite/actions/workflows/python-workflow.yml/badge.svg)](https://github.com/akamlani/velari-suite/actions/workflows/python-workflow.yml)


Monorepo for Core Operations, Data, and AI native Development and Workflow Orchestration.

## Quick Links

- [Workflows](#workflows)
- [Directory Structure](#directory-structure)
- [Setup](#setup)

## Workflows

| Workflow | Trigger | Description |
|---|---|---|
| [basic-workflow.yml](.github/workflows/basic-workflow.yml) | Manual | Multi-job workflow with JS action, env variable scoping |
| [python-workflow.yml](.github/workflows/python-workflow.yml) | Push/PR/Manual | Python CI with uv package manager and caching |
| [shell-workflow.yml](.github/workflows/shell-workflow.yml) | Manual | First workflow — self-hosted and Ubuntu runners |
| [claude.yml](.github/workflows/claude.yml) | Issue/PR comments, Issues | Claude AI agent integration via `@claude` mentions |
| [claude-code-review.yml](.github/workflows/claude-code-review.yml) | Pull Request | Optional automated code review on PRs using Claude (enable after installing the Claude Code GitHub App and setting `CLAUDE_CODE_REVIEW_ENABLED` to the exact lowercase string `true`) |
| [daily-repo-status.lock.yml](.github/workflows/daily-repo-status.lock.yml) | Schedule (daily) | Daily repo status report generated as a GitHub issue |

## Directory Structure

```
project-template-velari/
├── apps/                             # Placeholder for application prototypes (e.g. Streamlit apps)
├── config/
│   ├── database/                     # postgres.yaml, sqlite.yaml
│   ├── experimentation/              # experiment.yaml
│   ├── ml/                           # clustering.yaml, projection.yaml
│   ├── prompts/                      # agents/, skills/, usecases/, evals.yaml, tasks.yaml
│   ├── provider/                     # gemini.yaml, openai.yaml
│   ├── runtime/
│   │   ├── python.env                # Python version config
│   │   └── runtime.env               # Package and repo config
│   ├── services/                     # core_services.yaml, data_services.yaml, vector_services.yaml
│   ├── tracing/                      # phoenix.yaml
│   ├── config.yaml                   # Root application config
│   └── logging.yaml                  # Logging configuration
├── data/                             # Sample and reference data files for examples and experiments
├── docs/                             # Documentation assets and prompt references
├── examples/                         # Runnable example scripts and application prototypes
│   ├── ai/                           # agents/, data/, llm/, mcp/, ml/ — one subdir per topic
│   └── data/                         # Data-loading and dataset examples
├── experiments/                      # Experimental scripts and output snapshots
├── logs/                             # Runtime log output (not tracked by git)
├── outputs/                          # Generated output artifacts, organized by date (not tracked by git)
├── scripts/                          # Standalone operational scripts (e.g. ai/mcp_install.sh)
├── templates/                        # Reusable project templates including spec scaffolds
├── tests/                            # pytest test suite for the workspace (centralized across all packages)
│   ├── ai/                           # integrations/ (agno, jinja, langchain, tavily), mcp/, providers/
│   ├── core/                         # Mirrors velari-core
│   ├── data/                         # Mirrors velari-data
│   ├── evals/                        # Mirrors velari-ai-evals
│   └── harness/                      # Mirrors velari-harness
├── packages/                         # uv workspace member packages
│   ├── velari-core/                  # velari-core package
│   │   ├── pyproject.toml            # Package metadata and dependencies
│   │   └── velari_core/
│   │       ├── core/                 # experiment.py, types.py, I/O, perf (profile_system, profile_memory), services, transforms, utils
│   │       └── integrations/         # fastapi, pydantic
│   ├── velari-data/                  # velari-data package (depends on velari-core)
│   │   ├── pyproject.toml            # Package metadata and dependencies
│   │   └── velari_data/
│   │       └── integrations/         # mongo
│   ├── velari-ai/                    # velari-ai package (depends on velari-core, velari-ai-evals)
│   │   ├── Makefile                  # Package-local automation (info/help)
│   │   ├── pyproject.toml            # Package metadata and dependencies
│   │   └── velari_ai/
│   │       ├── ai/                   # features, retrieval, provider.py, response.py, types.py
│   │       ├── integrations/         # agno, fastmcp, huggingface, jinja, langchain, openai, tavily
│   │       └── services/             # svc_embed.py (sentence-transformers embedding service), client.py, schema/
│   ├── velari-ai-evals/              # velari-ai-evals package (depends on velari-core)
│   │   ├── pyproject.toml            # Package metadata and dependencies
│   │   └── velari_evals/             # metrics/ (statistics, scoring, distribution, heuristics, profiler, utils), schemas/ (score, grades, cluster, types), integrations/sklearn/metrics/; evaluators/graders/ planned
│   └── velari-harness/               # velari-harness package (depends on velari-core, velari-ai, velari-ai-evals)
│       ├── Makefile                  # Package-local automation (info/help)
│       ├── pyproject.toml            # Package metadata and dependencies
│       └── velari_harness/           # Scaffold only so far (__init__.py)
├── .env                              # Local environment variables and secrets; not tracked by git
├── AGENTS.md                         # AI agent context file
├── CLAUDE.md                         # Claude Code entry point
├── LICENSE                           # Apache-2.0
├── Makefile                          # Setup and automation targets
├── pyproject.toml                    # Workspace root config (uv workspace members, ruff/pytest)
└── uv.lock                           # Locked dependency versions, shared across the workspace
```

### Dotfiles & Agent Configuration

Configuration directories managed by `make install` and the dotfiles system. Some contents are symlinked from `_build/dotfiles/`; others are generated by Make targets.

| Directory | Description | Managed by |
|---|---|---|
| `.agents/` | Agent runtime directory | `make setup_agent` |
| `.claude/` | Claude Code configuration, plugin settings, and rules under `rules/guidelines/python/` (`dev_guides.md`, `import_guides.md`, `doc_guides.md`, `test_guides.md`, `agent_guides.md`, `refactor_guides.md`) and `rules/guidelines/js/styles/` (`style_frontend.md`) | `make setup_agent_claude` |
| `.github/` | GitHub Actions workflows (tracked source) and Copilot configuration (`copilot-instructions.md` symlinked from dotfiles) | Workflows tracked; config symlinked via `make link_dotfiles` |
| `.velari/` | Velari runtime configuration and cache directory | `make setup_agent` |
| `.vscode/` | VS Code editor and code-style configuration | Symlinked from `_build/dotfiles/` via `make link_dotfiles` |

### External Build Dependencies (`_build/`)

External repositories cloned into `_build/` by `make install`. Not tracked by git.

| Directory | Description |
|---|---|
| `_build/dotfiles/` | Shared dotfiles repo; provides `.vscode/` and `.github/copilot-instructions.md` as symlinks into the project root |
| `_build/agent-skills/` | AI agent skills and commands; skill toolkit lives at `_build/agent-skills/toolkit/` |

### External Stores (`stores/`)

Symlinked directories pointing to a shared external vault. Not tracked by git. Created by `make install` via `link_vaultspace`.

| Directory | Description |
|---|---|
| `stores/artifactlib/` | Artifact storage for equivalent projects and experiments |
| `stores/promptlib/` | Library of reusable prompts maintained outside this repository |
| `stores/contextlib/` | Common context library maintained outside this repository |

#### `stores/contextlib/`

| Directory | Description |
|---|---|
| `_personas/` | Persona definitions for AI roles and characters |
| `_rules/` | Rule sets governing analysis, guidelines, policies, styles, and tools |
| `_specs/` | Specification documents maintained outside the repository |
| `assets/` | Shared assets and media |
| `bio/` | Background and biographical context |
| `data/` | Data references and contextual data |
| `glossary/` | Terminology and concept definitions |
| `research/` | Research notes and references |
| `strategy/` | Strategic context and direction |
| `tech/` | Technology references and notes |
| `workspace/` | Workspace-level context and working notes |

#### `stores/contextlib/_rules/`

| Directory | Description |
|---|---|
| `datasets/` | Rules and guidelines for dataset handling |
| `policies/` | Operational and AI policy definitions |
| `styles/` | Style guide rules and conventions |

## Setup

```bash
# Install dependencies and setup environment
make install

# Install Python environment (uv)
make install_python

# Run tests / lint / typecheck / format
make test
make lint
make typecheck
make format
```

See `make help` for all available targets.
