# STEPHANIE-FIX-01 — Live evidence

Date: 2026-12-03

- Before fix, root returned 500 with PostgreSQL `UndefinedTable` for `pipeline_runs`.
- After fix, `http://127.0.0.1:9000/` returns **303** to `/chats`; `/chats` and an existing conversation both return **200**.
- Mission Control managed restart completed and `mc status stephanie` reported the service healthy before and after deployment. The managed listener remained on `127.0.0.1:9000`.
- Browser UI sent `What is 3 + 4? Reply with the number only.` and rendered `7` from Worker `opencode-go/gpt-6-luna`.
- API client created conversation #25 and sent two turns. Stephanie acknowledged `Bluebird-27`, then returned `Bluebird-27` on the follow-up.
- Conversation #25 retained its messages after a managed Stephanie restart; the reloaded browser page displayed the transcript and its current cost summary.
- The UI showed no external-sharing checkbox for the Worker route and no sign-in/sign-out control in disabled-auth mode.
- Worker preflight decision was `PROCEED_WITH_UNKNOWN_STATE`; quota/billing remained unknown. Worker health was ready; route state was last observed available.
- The persistent `STEPHANIE-FIX-01` ledger recorded three reconciled calls, each with a $0.02 reservation. Worker-reported high usage totalled **$0.00106185**; remaining application-side investigation ceiling was **$4.99893815**. These are allowance-equivalent Worker estimates, not provider invoices.
- Programmatic POSTs included the same-origin `Origin: http://127.0.0.1:9000` header. No credentials were used.
