# 0003: Two-layer design: deterministic tool plus agent

- Status: Accepted
- Date: 2026-12-12

## Context

LLMs are good at understanding requests and explaining trade-offs, but unreliable with exact prices and API details. Users must be able to trust every number.

## Decision

A deterministic `search_all` tool does all data work: store lookup, searches, parsing, `Decimal` prices. The agent only plans the searches and explains the tool's results.

## Consequences

Prices are testable and repeatable, and the tool works without an LLM. The agent can be swapped or evaluated on its own. We maintain two interfaces, and the tool's output must carry everything the agent needs to explain.
