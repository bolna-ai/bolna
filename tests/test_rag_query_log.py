"""The caller's query is logged on the one line that starts the RAG query, whatever it contains."""

import asyncio
import logging

from bolna.helpers.rag_service_client import RAGServiceClient


class _UnansweredSession:
    def post(self, *args, **kwargs):
        raise asyncio.TimeoutError()


async def _started_lines(caplog, query):
    client = RAGServiceClient("http://rag.invalid")
    client.session = _UnansweredSession()
    with caplog.at_level(logging.INFO, logger="bolna.helpers.rag_service_client"):
        await client.query_for_conversation(query, ["kb-1"])
    return [record.getMessage() for record in caplog.records if "RAG query started" in record.getMessage()]


async def test_line_breaks_in_the_query_are_escaped(caplog):
    [line] = await _started_lines(caplog, "first line\nsecond line\r\nthird")

    assert "| query: 'first line\\nsecond line\\r\\nthird' |" in line
    assert "\n" not in line and "\r" not in line


async def test_a_long_query_is_cut_to_the_same_preview(caplog):
    [line] = await _started_lines(caplog, "a" * 99 + "\n" + "b" * 50)

    assert f"| query: '{'a' * 99}\\n...' |" in line
