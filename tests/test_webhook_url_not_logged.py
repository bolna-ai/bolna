"""A webhook URL's path, query values and password stay out of the logs."""

import logging

from bolna.agent_types.webhook_agent import WebhookAgent

URL = "http://user:hunter2@127.0.0.1/hook-s3cret?token=s3cret"


async def test_a_failed_webhook_logs_a_redacted_url(caplog):
    with caplog.at_level(logging.INFO):
        assert await WebhookAgent(webhook_url=URL).execute({"a": 1}) is None
    assert "127.0.0.1/...?redacted=token" in caplog.text
    assert "s3cret" not in caplog.text and "hunter2" not in caplog.text
