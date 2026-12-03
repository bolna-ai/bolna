import os

import aiohttp

from .base_agent import BaseAgent
from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

GRAPH_API_BASE = "https://graph.facebook.com"


def mask_phone_number(number):
    """Keep only the last four digits of a phone number for logs."""
    if not number:
        return number
    digits = "".join(ch for ch in str(number) if ch.isdigit())
    if len(digits) <= 4:
        return "****"
    return f"{'*' * (len(digits) - 4)}{digits[-4:]}"


class WhatsAppAgent(BaseAgent):
    """Post-call WhatsApp follow-up through Meta's WhatsApp Cloud API.

    Works like the webhook follow-up task: after a call ends it sends the call
    summary and extracted data to the caller on WhatsApp. Credentials come from
    the environment, never the agent config:
      WHATSAPP_ACCESS_TOKEN           (required)
      WHATSAPP_PHONE_NUMBER_ID        (required)
      WHATSAPP_API_VERSION            (optional, default v23.0)
      WHATSAPP_RECIPIENT_PHONE_NUMBER (optional fallback recipient)

    Recipient order: task config recipient_phone_number, then the dialled
    number (context_data.recipient_data.to_number), then the env fallback.

    Sending is fire-and-forget: API and network errors are logged and returned
    as the task status, never raised into the call.
    """

    def __init__(
        self,
        message_type="text",
        message=None,
        template_name=None,
        language_code="en_US",
        template_parameters=None,
        recipient_phone_number=None,
    ):
        super().__init__()
        self.message_type = message_type
        self.message = message
        self.template_name = template_name
        self.language_code = language_code
        self.template_parameters = template_parameters or []
        self.config_recipient = recipient_phone_number

        self.access_token = os.getenv("WHATSAPP_ACCESS_TOKEN")
        self.phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
        self.api_version = os.getenv("WHATSAPP_API_VERSION", "v23.0")
        self.fallback_recipient = os.getenv("WHATSAPP_RECIPIENT_PHONE_NUMBER")

    def _resolve_recipient(self, payload):
        context_data = payload.get("context_data") or {}
        recipient_data = context_data.get("recipient_data") or {}
        return self.config_recipient or recipient_data.get("to_number") or self.fallback_recipient

    @staticmethod
    def _interpolation_context(payload):
        context = {}
        extraction_details = payload.get("extraction_details") or {}
        if isinstance(extraction_details, dict):
            context.update(extraction_details)
        if payload.get("summary") is not None:
            context["summary"] = payload["summary"]
        return context

    def _interpolate(self, template, context):
        if not template:
            return template
        rendered = str(template)
        for key, value in context.items():
            rendered = rendered.replace("{" + str(key) + "}", str(value))
        return rendered

    def _build_message_content(self, payload):
        context = self._interpolation_context(payload)
        if self.message_type == "template":
            template = {"name": self.template_name, "language": {"code": self.language_code}}
            if self.template_parameters:
                template["components"] = [
                    {
                        "type": "body",
                        "parameters": [
                            {"type": "text", "text": self._interpolate(parameter, context)}
                            for parameter in self.template_parameters
                        ],
                    }
                ]
            return {"type": "template", "template": template}
        return {"type": "text", "text": {"body": self._interpolate(self.message, context) or ""}}

    async def execute(self, payload):
        payload = payload or {}
        recipient = self._resolve_recipient(payload)
        masked_recipient = mask_phone_number(recipient)

        if not self.access_token or not self.phone_number_id:
            logger.error("WhatsApp follow-up skipped: WHATSAPP_ACCESS_TOKEN and WHATSAPP_PHONE_NUMBER_ID must be set")
            return {"status": "failed", "error": "missing_credentials"}
        if not recipient:
            logger.error("WhatsApp follow-up skipped: no recipient from task config, dialled number or env fallback")
            return {"status": "failed", "error": "missing_recipient"}

        url = f"{GRAPH_API_BASE}/{self.api_version}/{self.phone_number_id}/messages"
        body = {"messaging_product": "whatsapp", "to": recipient, **self._build_message_content(payload)}
        headers = {"Authorization": f"Bearer {self.access_token}", "Content-Type": "application/json"}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=body, headers=headers) as response:
                    response_body = await response.json(content_type=None)
                    if response.status == 200:
                        messages = response_body.get("messages") or [{}]
                        message_id = messages[0].get("id")
                        logger.info(f"WhatsApp follow-up sent to {masked_recipient}, message id {message_id}")
                        return {"status": "success", "message_id": message_id, "recipient": masked_recipient}
                    logger.error(f"WhatsApp Cloud API error {response.status} for {masked_recipient}: {response_body}")
                    return {
                        "status": "failed",
                        "error": f"api_error_{response.status}",
                        "detail": response_body,
                        "recipient": masked_recipient,
                    }
        except Exception as e:
            logger.error(f"WhatsApp follow-up to {masked_recipient} failed: {str(e)}")
            return {"status": "failed", "error": str(e), "recipient": masked_recipient}
