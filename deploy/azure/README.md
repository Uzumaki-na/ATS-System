# Azure Container Apps v2.0.0 Release Tooling (Offline)

Offline renderer, validator, and dry-run command planner for promoting `triadrank-ats` in `rg-ats-system` from `v1.1.1` (`triadrank-ats--v111-12272341`, Single revision mode) to `v2.0.0` (Multiple revision mode, isolated staging, approval-gated canary/promote, and instant rollback).

Nothing in this directory runs Azure CLI, accesses secrets, or performs remote writes.

## Files

- [render_and_validate.py](render_and_validate.py) — offline CLI (`render`, `validate`, `plan`) enforcing digest-pinned private images, Key Vault secret references, read-only directory Azure Files mounts (avoiding `/app/data` shadowing), `ContainerAppProbe` schema bounds, explicit HTTPS CORS origins, and explicit protected human approvals before any traffic shift.
- [release_config.example.json](release_config.example.json) — placeholder-only template config (zero secrets; copy outside git or to a gitignored working copy before filling real identifiers).

See [docs/phase5/azure.md](../../docs/phase5/azure.md) for prerequisites, mount design rationale, concrete Azure CLI commands, approval record schema, rollback steps, and limitations.
