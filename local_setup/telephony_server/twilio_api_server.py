import os
from urllib.parse import parse_qsl, urlencode

import requests
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from twilio.request_validator import RequestValidator
from twilio.rest import Client
from twilio.twiml.voice_response import Connect, VoiceResponse

from local_auth import public_base_url, require_api_key, stream_token

app = FastAPI()
load_dotenv()
port = 8001

twilio_account_sid = os.getenv("TWILIO_ACCOUNT_SID")
twilio_auth_token = os.getenv("TWILIO_AUTH_TOKEN")
twilio_phone_number = os.getenv("TWILIO_PHONE_NUMBER")

# Initialize Twilio client
twilio_client = Client(twilio_account_sid, twilio_auth_token)
twilio_request_validator = RequestValidator(twilio_auth_token)


def populate_ngrok_tunnels():
    response = requests.get("http://ngrok:4040/api/tunnels")  # ngrok interface
    telephony_url, bolna_url = None, None

    if response.status_code == 200:
        data = response.json()

        for tunnel in data["tunnels"]:
            if tunnel["name"] == "twilio-app":
                telephony_url = tunnel["public_url"]
            elif tunnel["name"] == "bolna-app":
                bolna_url = tunnel["public_url"].replace("https:", "wss:")

        return telephony_url, bolna_url
    else:
        print(f"Error: Unable to fetch data. Status code: {response.status_code}")


def connect_url(telephony_host, bolna_host, agent_id):
    """The URL Twilio requests when the call is answered, and signs."""
    return f"{telephony_host}/twilio_connect?{urlencode({'bolna_host': bolna_host, 'agent_id': agent_id})}"


@app.post("/call", dependencies=[Depends(require_api_key)])
async def make_call(request: Request):
    try:
        call_details = await request.json()
        agent_id = call_details.get("agent_id", None)

        if not agent_id:
            raise HTTPException(status_code=404, detail="Agent not provided")

        if not call_details or "recipient_phone_number" not in call_details:
            raise HTTPException(status_code=404, detail="Recipient phone number not provided")

        telephony_host, bolna_host = populate_ngrok_tunnels()

        print(f"telephony_host: {telephony_host}")
        print(f"bolna_host: {bolna_host}")

        try:
            call = twilio_client.calls.create(
                to=call_details.get("recipient_phone_number"),
                from_=twilio_phone_number,
                url=connect_url(telephony_host, bolna_host, agent_id),
                method="POST",
                record=True,
            )
        except Exception as e:
            print(f"make_call exception: {str(e)}")

        return PlainTextResponse("done", status_code=200)

    except Exception as e:
        print(f"Exception occurred in make_call: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


@app.post("/twilio_connect")
async def twilio_connect(request: Request, bolna_host: str = Query(...), agent_id: str = Query(...)):
    params = dict(parse_qsl((await request.body()).decode(), keep_blank_values=True))
    signed_url = connect_url(public_base_url(request), bolna_host, agent_id)
    if not twilio_request_validator.validate(signed_url, params, request.headers.get("X-Twilio-Signature", "")):
        raise HTTPException(status_code=403, detail="Request is not signed by Twilio")

    try:
        response = VoiceResponse()

        connect = Connect()
        bolna_websocket_url = f"{bolna_host}/chat/v1/{agent_id}/{stream_token(agent_id)}"
        connect.stream(url=bolna_websocket_url)
        print(f"websocket connection done to {bolna_host}/chat/v1/{agent_id}")
        response.append(connect)

        return PlainTextResponse(str(response), status_code=200, media_type="text/xml")

    except Exception as e:
        print(f"Exception occurred in twilio_callback: {e}")
