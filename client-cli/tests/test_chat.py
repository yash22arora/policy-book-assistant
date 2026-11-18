"""The chat client against a fake service (no network, no model)."""

import json

import httpx
from textual.widgets import Static

from policybook_chat.app import PolicyBookChat
from policybook_chat.render import BANNER_WIDTH, badge, banner_for, citations_markup, reveal_steps


def test_banner_falls_back_on_narrow_terminals():
    assert "██" in banner_for(BANNER_WIDTH + 10)
    assert banner_for(60) == "▌ POLICY BOOK"


def test_reveal_ends_with_the_full_answer():
    steps = reveal_steps("Twenty five crore rupees, at all times.")
    assert steps[-1] == "Twenty five crore rupees, at all times." and len(steps) > 1


def test_citations_use_titles_and_escape_markup():
    out = citations_markup([{"doc_id": "D1", "section": "D1#s00002", "quote": "a [bold] rule"}], {"D1": "Doc One"})
    assert "Doc One" in out and "s00002" in out and "\\[bold]" in out


def test_badges():
    assert "NOT PERMITTED" in badge("not_permitted") and "ANSWERED" in badge("answered")


def _fake_service(seen):
    def handler(request: httpx.Request):
        if request.url.path == "/healthz":
            return httpx.Response(200, json={"status": "ok", "passages": 391})
        body = json.loads(request.content)
        seen.append(body)
        if body["role"] == "public" and "escrow" in body["question"]:
            return httpx.Response(200, json={"id": body["id"], "status": "not_permitted",
                                             "answer": "You are not permitted to view the documents that answer this question.",
                                             "citations": []})
        return httpx.Response(200, json={"id": body["id"], "status": "answered", "answer": "Twenty five crore rupees.",
                                         "citations": [{"doc_id": "D1", "section": "D1#s1", "quote": "net worth of twenty five crore"}]})
    return httpx.MockTransport(handler)


async def _texts(app):
    return [str(w.render()) for w in app.query("#log Static")]


async def test_ask_answer_and_citations_and_role_switch():
    seen = []
    app = PolicyBookChat("http://test", transport=_fake_service(seen), reveal_interval=0)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.click("#prompt")
        await pilot.press(*"minimum net worth?", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        texts = " ".join(await _texts(app))
        assert "ANSWERED" in texts and "Twenty five crore rupees." in texts and "net worth of twenty five crore" in texts

        for keys in ("/role legal", "/date 2026-03-01"):
            await pilot.press(*keys, "enter")
        await pilot.press(*"escrow amount?", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
    assert seen[0]["role"] == "public" and seen[0]["as_of"] is None
    assert seen[1]["role"] == "legal" and seen[1]["as_of"] == "2026-03-01"


async def test_not_permitted_is_shown_as_such():
    app = PolicyBookChat("http://test", transport=_fake_service([]), reveal_interval=0)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press(*"escrow amount?", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "NOT PERMITTED" in " ".join(await _texts(app))


async def test_unreachable_service_says_how_to_start_it():
    def down(request):
        raise httpx.ConnectError("refused")
    app = PolicyBookChat("http://test", transport=httpx.MockTransport(down), reveal_interval=0)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert "reproduce.sh serve" in " ".join(await _texts(app))
