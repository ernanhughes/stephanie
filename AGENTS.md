# Engineering Instructions

## Database testing architecture law

Ordinary application tests must be deterministic, isolated and independent of
locally installed database services. Database backup, restoration, server
recovery and infrastructure administration are outside the scope of
application test suites. Live PostgreSQL integration tests must be explicitly
invoked against a disposable, isolated test environment using least-privilege
credentials. Production databases must never be used by automated tests.

- Ordinary tests use isolated SQLite fixtures and must not require PostgreSQL.
- Live PostgreSQL/pgvector tests carry the `postgres`/`pgvector` markers and are
  excluded by `pytest.ini` unless explicitly selected.
- Never hardcode credentials or add backup, restore, disaster-recovery or
  PostgreSQL-server-restart tests to the application suite.
- Application persistence, transaction, concurrency, deduplication, lifecycle
  and schema correctness remain covered.

See `docs/TESTING.md`.

## Central model execution (WORKER-ROUTING-02)

Application inference goes through the Worker service (`/v1/work`), which owns
provider selection, fallback and cost policy. Name the application identity,
objective, execution requirements and privacy constraints; do not name a
physical model for ordinary work. The preferred model and the default routing
policy live in ONE place, `C:\Projects\worker\worker.models.yaml`
(`preferred_model` and `policies.default`). Do not add new hardcoded model
defaults or unauthorised paid routes in this repository. Explicit model pinning
is reserved for controlled experiments and reproducibility, and subscription or
paid routes require a separately authorised Worker policy.