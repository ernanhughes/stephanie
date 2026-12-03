# STEPHANIE-FIX-01 — Implementation

- `/` now redirects to `/chats`, Stephanie's conversational entry point.
- The header brand and primary navigation lead to Chats.
- The external data-sharing checkbox is hidden for a private Worker route. It remains unchecked for external routes and still represents consent to external disclosure; it never disables ordinary private Worker sends.
- The conversation page identifies the private Worker route and no longer suggests an Ollama/local fallback for this profile.
- The password-free local profile no longer renders a synthetic `local` identity or Sign out control. Existing host and same-origin protections remain enabled.
- The Worker budget ledger is now dedicated to `STEPHANIE-FIX-01`; the earlier AR-06 ledger and its unknown reservations were left intact.
- Conversation detail shows Worker-reported estimate for that conversation and the total investigation reservation/usage against $5.

The conversation budget is currently an **investigation-wide** hard application-side reservation ceiling. There is not yet a separately configurable per-conversation ceiling. Worker estimates are not provider invoices and Worker quota/billing state is not visible to Stephanie.
