# 0002: Token caching with a capped safety margin and one 401 retry

- Status: Accepted
- Date: 2026-12-12

## Context

Fetching a token for every call is slow and wasteful. Reusing one right up to expiry risks a 401 mid-request, and Kroger can revoke a token early.

## Decision

Reuse the token until `expires_in - min(60, expires_in // 2)` seconds after it was requested, timed with a monotonic clock. On a 401, drop it, get a new one and retry once.

## Consequences

The cap at half keeps short-lived tokens from refreshing on every call. Expiry is relative to `expires_in`, so clock skew with Kroger doesn't matter. A second 401 raises instead of looping. An early revocation costs one extra request.
