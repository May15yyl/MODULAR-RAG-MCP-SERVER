# Architecture Simplification Implementation Plan

> Use executing-plans for integration; dispatch independent evaluation and ingestion tasks under dispatching-parallel-agents. Track progress here.

**Goal:** Implement the approved architecture without losing existing capabilities.
**Architecture:** Shared retrieval construction; explicit generation/evaluation ownership; one ingestion batch owner; migrate imports and documentation after behavior tests pass.
**Tech Stack:** Python, pytest, Chroma, MCP, Streamlit.
**Spec:** ../../architecture-simplification-design.md

## Constraints and rulings
- User authorized implementation on 2026-12-04; no repeated design/plan approval needed.
- Work on the current dirty workspace as requested. Snapshot preexisting source/docs in OS temp; no commits, resets, or data migration. A clean worktree would omit uncommitted user changes.
- Never read credentials, use paid model calls, or change live knowledge-base data for tests.
- Preserve input/output and rerank/fallback policies by entry point.
- Fail whole document on encoding/storage failure, no rollback. Same-document/config retries must be idempotent.

## Tasks
- [x] 1. Save architecture tree in docs/project-architecture.md; run baseline unit suite.
- [x] 2. Add tests for shared builder collection/path/dependency isolation. Implement src/bootstrap.py build_retrieval(settings, collection, *, embedding_client=None, reranker=None) returning a RetrievalComponents record. Replace four assemblies and scripts.evaluate import. Preserve MCP object reuse without a cross-collection mutable singleton.
- [x] 3. Expose EvalRunner.run_cases(cases, top_k=10, collection=None, *, test_set_path='', on_progress=None). Test progress, report parity and validation, then remove script use of private methods.
- [x] 4. Add failure/retry regressions; centralize business batching, keep provider request splitting, validate dense/sparse alignment, fail immediately, preserve original failure if history marking fails. Deduplicate BM25 by exact chunk identity during retry, retain unrelated documents.
- [x] 5. Move modules according to project-architecture.md and rewrite imports/test patches. Move learning materials into docs/learning with relative links updated. Move settings root resolution correctly. Replace main.py placeholder with MCP delegation.
- [x] 6. Verify unit/integration/E2E offline suites, CLI help, lazy optional imports, static links and stale import searches. Independent final review, fix material issues, record remaining limitations.

## Review focus
- Wrong cwd must not redirect BM25 paths.
- Collection switches and newly ingested documents must remain visible.
- Sparse failure after dense success must prevent all index writes.
- Retry after successful BM25 followed by image failure must not duplicate postings or harm another document.
- Directory migration must retain config root, prompt paths, subprocess entry points, JSON reports and MCP stdout purity.

## Progress
- Implementation authorized. Existing source/doc snapshot captured outside repo; baseline running.

- Complete: shared construction, evaluation loop, fail-fast/retry behavior, directory migration and docs. Final 1326 passed / 12 preexisting failures / 1 skipped. See docs/architecture-validation.md for test scope, accidental live-test side effects, and review.
- Ruling: no commit or branch integration; preserve dirty worktree. No live data rollback attempted.
