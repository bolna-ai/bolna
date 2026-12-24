import aiohttp
from .base_agent import BaseAgent
from bolna.helpers.function_calling_helpers import (
    field_names,
    outbound_connector,
    read_response_text,
    redact_urls,
    redacted_url,
    validate_outbound_url,
)
from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)


class WebhookAgent(BaseAgent):
    def __init__(self, webhook_url, payload=None):
        super().__init__()
        self.webhook_url = webhook_url
        self.payload = payload or {}

    async def __send_payload(self, payload):
        try:
            logger.info(f"Sending a webhook post request with fields {field_names(payload)}")
            await validate_outbound_url(self.webhook_url)
            async with aiohttp.ClientSession(connector=outbound_connector(self.webhook_url)) as session:
                if payload is not None:
                    async with session.post(self.webhook_url, json=payload, allow_redirects=False) as response:
                        if response.status == 200:
                            # need to check if the returned response is json or not
                            # data = await response.json()
                            return True
                        else:
                            body = await read_response_text(response)
                            logger.error(f"Error: {response.status} with a body of {len(body)} characters")
                            return None
                else:
                    logger.info("Payload was null")
            return None
        except Exception as e:
            logger.error(
                f"Something went wrong with webhook {redacted_url(self.webhook_url)}, "
                f"fields {field_names(payload)}, {redact_urls(e)}"
            )

    async def execute(self, payload):
        if not self.webhook_url:
            return None
        response = await self.__send_payload(payload)
        logger.info(f"Response {response}")
        return response
