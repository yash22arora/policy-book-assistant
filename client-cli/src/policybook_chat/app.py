"""policybook-chat: a terminal chat client for the policybook `POST /ask` service.

It talks to the running service over HTTP, so what you see is exactly what the reviewer's harness gets:
the same retrieval, refusals and role checks. The word-by-word reveal is cosmetic: the service returns
one complete, already-checked answer, and the client only prints it progressively.

    ./scripts/reproduce.sh serve                     # in the repo root, terminal 1
    cd client-cli && uv run policybook-chat           # terminal 2
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
from datetime import date
from pathlib import Path

import httpx
from rich.markup import escape
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Input, Static

from policybook_chat.render import (HELP, ROLES, SPINNER, badge, banner_for, citations_markup, load_titles,
                                    reveal_steps)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = REPO_ROOT / "vendor" / "hiring-problems" / "references" / "OP-05" / "corpus" / "manifest.jsonl"


class PolicyBookChat(App):
    TITLE = "policy book"
    CSS = """
    Screen { background: #0f1115; layout: vertical; }
    #banner { height: auto; padding: 1 2 0 2; color: #d97757; text-style: bold; }
    #context { height: 1; padding: 0 2; margin-bottom: 1; color: #8b93a1; }
    #log { height: 1fr; padding: 0 2; scrollbar-size-vertical: 1; }
    .question { margin-top: 1; color: #c9d1d9; text-style: bold; }
    .thinking { color: #8b93a1; }
    .badge { margin-top: 1; height: 1; }
    .answer { margin-top: 1; color: #e6edf3; }
    .sources { margin-top: 1; color: #b8c0cc; }
    .note { margin-top: 1; color: #8b93a1; }
    .error { margin-top: 1; color: #ff7b72; }
    #prompt { margin: 1 1 0 1; border: round #3a3f4b; background: #0f1115; }
    #prompt:focus { border: round #d97757; }
    #status { height: 1; padding: 0 2; color: #6e7681; }
    """
    BINDINGS = [Binding("ctrl+c", "quit", "Quit", show=False), Binding("ctrl+l", "clear", "Clear", show=False)]

    def __init__(self, url: str, role: str = "public", manifest: Path | None = None,
                 transport: httpx.AsyncBaseTransport | None = None, reveal_interval: float = 0.025) -> None:
        super().__init__()
        self.url, self.role, self.as_of = url.rstrip("/"), role, None
        self.titles = load_titles(manifest)
        self.client = httpx.AsyncClient(base_url=self.url, timeout=120.0, transport=transport)
        self.reveal_interval = reveal_interval
        self.service_note = "checking service…"
        self.asked = itertools.count(1)
        self.busy = False

    # ---------- layout ----------

    def compose(self) -> ComposeResult:
        yield Static(id="banner")
        yield Static(id="context")
        yield VerticalScroll(id="log")
        yield Input(placeholder="Ask the policy book…   (/help for commands)", id="prompt")
        yield Static(id="status")

    async def on_mount(self) -> None:
        self._draw_banner()
        self._draw_context()
        self._status("enter to ask · /role · /date · /clear · /quit")
        self._log(Static(HELP, classes="note"))
        self.query_one("#prompt", Input).focus()
        await self._check_health()

    def on_resize(self) -> None:
        self._draw_banner()

    def _draw_banner(self) -> None:
        self.query_one("#banner", Static).update(banner_for(self.size.width))

    def _draw_context(self) -> None:
        as_of = self.as_of or "—"
        self.query_one("#context", Static).update(
            f"role [b]{self.role}[/b]   ·   as of [b]{as_of}[/b]   ·   {escape(self.url)}   ·   {self.service_note}")

    def _status(self, text: str) -> None:
        self.query_one("#status", Static).update(text)

    def _log(self, widget: Static) -> Static:
        log = self.query_one("#log", VerticalScroll)
        log.mount(widget)
        log.scroll_end(animate=False)
        return widget

    async def _check_health(self) -> None:
        try:
            r = await self.client.get("/healthz")
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            self.service_note = (f"[#7fd88f]●[/] ready · {body.get('passages', '?')} passages" if r.status_code == 200
                                 else "[#e5c07b]●[/] index not ready yet")
        except httpx.HTTPError:
            self.service_note = "[#ff7b72]●[/] service not reachable"
            self._log(Static(f"Can't reach the service at {escape(self.url)}. Start it from the repo root with "
                             "[b]./scripts/reproduce.sh serve[/b], then ask again.", classes="error"))
        self._draw_context()

    # ---------- input ----------

    @on(Input.Submitted, "#prompt")
    async def submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        if text.startswith("/"):
            await self._command(text)
        elif not self.busy:
            self.run_worker(self._ask(text), exclusive=True)

    async def _command(self, text: str) -> None:
        cmd, _, arg = text.partition(" ")
        arg = arg.strip()
        if cmd == "/role" and arg in ROLES:
            self.role = arg
            self._log(Static(f"Asking as [b]{arg}[/b] from now on.", classes="note"))
        elif cmd == "/date":
            if arg in ("off", "none", ""):
                self.as_of = None
            else:
                try:
                    self.as_of = date.fromisoformat(arg).isoformat()
                except ValueError:
                    self._log(Static("Use /date YYYY-MM-DD, or /date off.", classes="error"))
                    return
            self._log(Static(f"As-of date: [b]{self.as_of or 'none'}[/b].", classes="note"))
        elif cmd == "/clear":
            self.action_clear()
        elif cmd == "/help":
            self._log(Static(HELP, classes="note"))
        elif cmd in ("/quit", "/exit"):
            self.exit()
        else:
            self._log(Static(f"Unknown command [b]{escape(text)}[/b]. Try /help.", classes="error"))
        self._draw_context()

    def action_clear(self) -> None:
        self.query_one("#log", VerticalScroll).remove_children()

    # ---------- asking ----------

    async def _ask(self, question: str) -> None:
        self.busy = True
        prompt = self.query_one("#prompt", Input)
        prompt.disabled = True
        self._log(Static(f"› {escape(question)}  [dim]({self.role})[/dim]", classes="question"))
        thinking = self._log(Static("", classes="thinking"))
        frames, started = itertools.cycle(SPINNER), time.perf_counter()
        ticker = self.set_interval(0.08, lambda: thinking.update(
            f"{next(frames)} Reading the policy book…  {time.perf_counter() - started:.1f}s"))

        body = {"id": f"chat-{next(self.asked)}", "question": question, "role": self.role, "as_of": self.as_of}
        try:
            r = await self.client.post("/ask", json=body)
            reply, error = (r.json(), None) if r.status_code == 200 else (None, r)
        except httpx.HTTPError as e:
            reply, error = None, e
        elapsed = time.perf_counter() - started
        ticker.stop()
        await thinking.remove()

        if reply is None:
            self._show_error(error)
        else:
            await self._show_answer(reply)
        self._status(f"last answer {elapsed:.1f}s · enter to ask · /role · /date · /clear · /quit")
        prompt.disabled = False
        prompt.focus()
        self.busy = False

    def _show_error(self, error) -> None:
        if isinstance(error, httpx.Response) and error.status_code == 502:
            msg = ("The model call failed (HTTP 502). No answer rather than a guess: try again in a moment.")
        elif isinstance(error, httpx.Response):
            msg = f"The service returned HTTP {error.status_code}: {escape(error.text[:200])}"
        else:
            msg = (f"Can't reach the service at {escape(self.url)} ({type(error).__name__}). "
                   "Start it with [b]./scripts/reproduce.sh serve[/b].")
        self._log(Static(msg, classes="error"))

    async def _show_answer(self, reply: dict) -> None:
        self._log(Static(badge(reply["status"]), classes="badge"))
        answer = self._log(Static("", classes="answer"))
        for step in reveal_steps(reply.get("answer", "")):  # cosmetic: the full answer is already here
            answer.update(escape(step) + " ▍")
            self.query_one("#log", VerticalScroll).scroll_end(animate=False)
            await _sleep(self.reveal_interval)
        answer.update(escape(reply.get("answer", "")))
        sources = citations_markup(reply.get("citations", []), self.titles)
        if sources:
            self._log(Static(sources, classes="sources"))

    async def on_unmount(self) -> None:
        await self.client.aclose()


async def _sleep(seconds: float) -> None:
    import asyncio

    await asyncio.sleep(seconds)


def main() -> None:
    p = argparse.ArgumentParser(prog="policybook-chat", description="Chat with the policybook service.")
    p.add_argument("--url", default=os.environ.get("POLICYBOOK_URL", f"http://localhost:{os.environ.get('PORT', '8000')}"))
    p.add_argument("--role", choices=ROLES, default="public")
    p.add_argument("--manifest", default=os.environ.get("CORPUS_DIR") and str(Path(os.environ["CORPUS_DIR"]) / "manifest.jsonl"),
                   help="corpus manifest, for readable document titles in citations (default: the vendored corpus)")
    args = p.parse_args()
    manifest = Path(args.manifest) if args.manifest else DEFAULT_MANIFEST
    PolicyBookChat(args.url, role=args.role, manifest=manifest).run()


if __name__ == "__main__":
    main()
