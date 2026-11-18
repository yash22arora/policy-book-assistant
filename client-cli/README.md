# policybook-chat

A small terminal chat for the policy book service: you type a question and get the answer, a status badge and
the cited passages. It's a demo on top of the real `POST /ask` endpoint. It isn't part of the evaluated
pipeline, and `./scripts/reproduce.sh setup` doesn't install it.

```bash
./scripts/reproduce.sh serve                 # repo root, terminal 1 (needs .env, like the evals)
cd client-cli && uv sync && uv run policybook-chat           # terminal 2
uv run policybook-chat --role legal --url http://localhost:8000
```

| Command | What it does |
| --- | --- |
| `/role public\|ops\|legal` | who is asking; the service decides what that role may see |
| `/date YYYY-MM-DD` / `/date off` | the question's as-of date |
| `/clear`, `/help`, `/quit` | clear the screen, show help, leave (`ctrl+c` works too) |

- **The answer isn't really streamed.** The service checks access, retrieves, calls the model and checks
  the citations before it sends anything back. The client prints the finished answer a few words at a time,
  and that's only for show. Streaming tokens straight from the model would mean showing text before the
  citation check had run.
- Citations show the document title from the corpus manifest (`CORPUS_DIR`, or the vendored corpus by
  default) along with the section and the quoted text.
- If the service is down or the model call fails (HTTP 502), the chat says so and doesn't make anything up.

Tests use a fake service, so they need no network and no model: `uv run pytest -q`.

Written by the coding agent (Claude) at my request. I reviewed and ran it.
