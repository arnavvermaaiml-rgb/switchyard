# ADR 0016: Streaming falls back only before the first chunk

Status: accepted (phase 3)

## Context

With `stream: true`, the answer is sent as server-sent events (SSE): lines of `data: {json}` as the text is produced, ending with `data: [DONE]`. Once some text has reached the client, the gateway cannot switch to another model without the client seeing two different answers glued together.

## Decision

**Fallback up to the first piece of text.** The streaming provider skips chunks with no text (the first chunk often only names the role). The gateway opens a stream and waits for the first chunk that does have text. Until then, a failure can be retried and can fall back to the next model, exactly like a normal request. The HTTP response, including its status code, is only started after that point. A request where every model fails therefore still gets a proper 503 JSON error, not a broken stream. The rate-limit slot is held until the stream ends.

**After the first chunk, no switching.** If the stream breaks part way (a dropped connection, a body that ends without a `finish_reason`, a bad chunk), the gateway:
- sends one OpenAI-style error event (`{"error": {...}}`)
- does not send `[DONE]`
- logs the request as `interrupted`

The OpenAI SDK turns that error event into an exception, so a client never mistakes half an answer for a whole one. The failure counts against the model in the circuit breaker. A client that hangs up does not, because that says nothing about the model's health.

**Unknown usage is charged at the worst case.** When a stream finishes, its token counts come from the provider. Groq sends them inside `x_groq`; others send a usage chunk; if none arrives, tokens are estimated and flagged. When a paid stream breaks or the client leaves part way, the real usage is unknown, so the spend guard keeps the full worst-case reservation as spent rather than guessing low. Cleanup is written so the money is settled before the first `await`, which means it still happens if the response task is cancelled.

**Usage for the client.** With `stream_options: {"include_usage": true}` the gateway sends OpenAI's usage-only last chunk (empty `choices`).

## Consequences

A model that often breaks mid-stream gives clients errors, not fallbacks. Streaming requests are the ones where the client already has part of the answer, so that seems the honest behaviour. Client hang-ups are tested by driving the stream generator directly and closing it early. I have not yet confirmed end to end over a real socket that uvicorn closes the generator at once on every kind of disconnect. The background task that runs after each streamed response is a second safety net.
