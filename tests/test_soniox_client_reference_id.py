import asyncio

from bolna.transcriber.soniox_transcriber import SonioxTranscriber

RUN_ID = "test-run"


def test_the_call_run_id_is_sent_as_the_soniox_reference_id():
    config = SonioxTranscriber("plivo", output_queue=asyncio.Queue(), language="en", run_id=RUN_ID)._build_config()
    assert config["client_reference_id"] == RUN_ID


def test_without_a_run_id_no_reference_id_is_sent():
    config = SonioxTranscriber("plivo", output_queue=asyncio.Queue(), language="en")._build_config()
    assert "client_reference_id" not in config
