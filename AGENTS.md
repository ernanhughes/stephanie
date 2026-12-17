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
