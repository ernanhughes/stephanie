# Testing

## Ordinary suite

```powershell
venv\Scripts\python.exe -m pytest
```

Ordinary tests use isolated SQLite databases and temporary directories. No
PostgreSQL server or credentials are required. `pytest.ini` excludes tests
marked `postgres` or `pgvector` by default.

## Live PostgreSQL/pgvector integration (explicit opt-in)

Live database tests are not part of the ordinary suite. When one is added it
must carry the `postgres` and/or `pgvector` marker, read its DSN from an
explicit test-only environment variable, and validate the target once before
connecting. Never use the operational Stephanie database or its `DATABASE_URL`.

Do not add database backup, restore, disaster-recovery or PostgreSQL-server
restart tests to the application suite; keep those as operational procedures.
