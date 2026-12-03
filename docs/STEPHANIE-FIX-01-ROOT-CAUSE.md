# STEPHANIE-FIX-01 — Root cause

## Confirmed user-facing failure

Before the repair, `GET /` returned HTTP 500. The route in `sis/routes/pipelines.py` called `memory.pipeline_runs.list_runs_with_stages(limit=50)`, which queried the legacy `pipeline_runs` relation. That relation is absent from the isolated `stephanie_assistant_01` chat database, so PostgreSQL raised `UndefinedTable`.

The conversational UI at `/chats` was available. This was a home-route failure, not a Stephanie or Worker startup failure.

## Other observed state

- Mission Control owned the Stephanie process on loopback port 9000.
- `/healthz` reported chat enabled, database ready, authentication disabled, and private Worker route `default_luna_go` configured.
- Worker preflight permitted the route with quota state unknown. The route's last observed runtime state was available.
- Simple private Worker conversations succeeded. Each of the three live turns used one Worker request.
- The old UI showed an irrelevant external-sharing checkbox for the private Worker route and described a local fallback that this profile does not use.

No database migration or database credential change was needed.
