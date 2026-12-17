# Worker-backed model routing

Stephanie can submit model calls to the local **Worker**
(`C:\Projects\worker`, loopback `http://127.0.0.1:7317`) through Worker's stable
`/v1/work` contract. Implemented in `stephanie/services/worker_model_bridge.py`.

## Governed path (supported)

Worker owns provider selection, free-first routing, the single preferred model
and spending authority (`C:\Projects\worker\worker.models.yaml`). Stephanie
names only an application policy and a data policy:

```json
{
  "schema": "worker.work-request.v1",
  "app": "stephanie",
  "objective": "...",
  "execution": { "backend": "model", "policy": "default" },
  "parameters": { "data_policy": "private" }
}
```

- **No physical model id** is sent. Stephanie does no discovery, probing or
  price-based selection on this path.
- **`data_policy` defaults to `private`.** Private content is refused by
  training-enabled free routes; free routes are `training_allowed`. A caller
  may pass `context["worker_data_policy"]` (or `model_defaults.data_policy`) to
  declare a different Worker policy.
- Worker's result is parsed into `WorkerModelResult`: observed model identity
  (`observed_id`/`observed_model`/`observed_provider`), requested route and
  policy, cost record, usage, execution state and fallback path.
- A Worker **BLOCKED**/failure raises `WorkerModelBlocked` with Worker's
  failure code (`free_pool_insufficient`, `data_policy_violation`,
  `spending_not_authorized`, ...). HTTP/protocol errors raise
  `WorkerRequestRejected`; an unreachable Worker raises `WorkerUnavailable`.
  All are `ProviderInvocationError`s. `LLMService.complete()` does not swallow
  them when Worker routing is enabled, so one call never silently continues on
  a different model.

Configuration (`model_defaults`):

```yaml
model_defaults:
  enabled: false
  worker_base_url: "http://127.0.0.1:7317"
  policy: "default"        # named Worker policy
  data_policy: "private"   # private | local_only | training_allowed
```

It is disabled by default. Enabling it requires a Worker policy that can serve
the content's data policy: the bundled free-first policy resolves
training-enabled free routes, so private content blocks by design.
Subscription/paid policies additionally require deployment-level owner
authority (`WORKER_OWNER_AUTHORIZED_POLICIES`) in the Worker process; a
Stephanie config cannot grant it.

## Legacy local selection (deprecated)

`WorkerModelBridge.select_route()`, `select_free_models()`/`probe()` and
`submit_prompt()` keep the old behaviour for existing callers: discover free
OpenCode CLI models, probe them, then choose the cheapest capped
`opencode-go` paid route when `allow_paid` is set, optionally honouring a
`preferred_model` pin. This duplicates routing that Worker now owns; do not use
it for new call sites.

## Check it

```powershell
venv\Scripts\python.exe scripts\worker_free_model_check.py --probe 3
```

Prints Worker health, the advertised free routes, probe results and what the
legacy selector would choose. Safe to run as a preflight; it makes no paid call.

## Tests

```powershell
venv\Scripts\python.exe -m pytest tests\test_worker_model_bridge.py tests\test_llm_service_worker_governance.py -q
```

Covers the governed request shape (no model id, default policy, private data
policy), observed identity/cost/usage parsing, controlled BLOCKED/HTTP/transport
errors, the provider's governed path, and the legacy selection helpers.
