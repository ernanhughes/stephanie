# Stephanie local chat

1. Start or inspect Stephanie through Mission Control: `D:\tools\mc.bat start stephanie` or `D:\tools\mc.bat status stephanie`.
2. Open [http://127.0.0.1:9000](http://127.0.0.1:9000). The home page opens Chats.
3. Create a conversation, open it, and send a message. The configured private Worker route handles conversation inference.
4. Reload or reopen a conversation from the Chats list to continue; messages are stored in the configured Stephanie database.

No Stephanie login password is required for loopback use. The API is same-origin protected: a local script should send requests to `http://127.0.0.1:9000`, include `Origin: http://127.0.0.1:9000`, and use JSON. Create with `POST /chats` and `{"title":"My conversation"}`; then send with `POST /chats/{id}/messages` and `{"text":"Hello"}`. An `Idempotency-Key` header is recommended for retryable sends.

Worker cost estimates appear on the conversation page. Stephanie enforces a shared $5 investigation ceiling by reserving cost before each model call. There is no separate per-conversation cap yet. Worker estimates and reservations are not provider invoices or a provider-enforced billing limit.
