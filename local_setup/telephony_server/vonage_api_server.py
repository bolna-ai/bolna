import asyncio
import os
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from vonage import Auth, Vonage
from vonage_voice import CreateCallRequest

app = FastAPI()
load_dotenv()
port = 8003

vonage_application_id = os.getenv("VONAGE_APPLICATION_ID")
# An .env value is a single line, so the key's line breaks are written as \n.
vonage_private_key = os.getenv("VONAGE_PRIVATE_KEY", "").replace("\\n", "\n")
vonage_phone_number = os.getenv("VONAGE_PHONE_NUMBER", "")


def populate_ngrok_tunnels():
    response = requests.get("http://ngrok:4040/api/tunnels")  # ngrok interface
    response.raise_for_status()
    tunnels = {tunnel["name"]: tunnel["public_url"] for tunnel in response.json()["tunnels"]}
    return tunnels["vonage-app"], tunnels["bolna-app"].replace("https:", "wss:")


def create_call(agent_id, recipient_phone_number):
    telephony_host, bolna_host = populate_ngrok_tunnels()
    print(f"telephony_host: {telephony_host}")
    print(f"bolna_host: {bolna_host}")

    client = Vonage(Auth(application_id=vonage_application_id, private_key=vonage_private_key))
    return client.voice.create_call(
        CreateCallRequest(
            # Vonage takes E.164 numbers without the leading +.
            to=[{"type": "phone", "number": recipient_phone_number.lstrip("+")}],
            from_={"type": "phone", "number": vonage_phone_number.lstrip("+")},
            answer_url=[f"{telephony_host}/vonage_connect?bolna_host={bolna_host}&agent_id={agent_id}"],
            answer_method="POST",
            event_url=[f"{telephony_host}/vonage_events"],
            event_method="POST",
        )
    )


@app.post("/call")
async def make_call(request: Request):
    call_details = await request.json()
    agent_id = call_details.get("agent_id")
    recipient_phone_number = call_details.get("recipient_phone_number")

    if not agent_id:
        raise HTTPException(status_code=404, detail="Agent not provided")

    if not recipient_phone_number:
        raise HTTPException(status_code=404, detail="Recipient phone number not provided")

    try:
        await asyncio.to_thread(create_call, agent_id, recipient_phone_number)
    except Exception as e:
        print(f"Exception occurred in make_call: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")

    return PlainTextResponse("done", status_code=200)


@app.post("/vonage_connect")
async def vonage_connect(request: Request, bolna_host: str = Query(...), agent_id: str = Query(...)):
    call = await request.json()
    ncco = [
        {
            "action": "connect",
            "endpoint": [
                {
                    "type": "websocket",
                    "uri": f"{bolna_host}/chat/v1/{agent_id}",
                    # The rate bolna runs telephony calls at.
                    "content-type": "audio/l16;rate=8000",
                    # Vonage hands these to bolna when the socket connects; the call's id isn't sent otherwise.
                    "headers": {"uuid": call["uuid"]},
                }
            ],
        }
    ]
    return JSONResponse(ncco)


@app.post("/vonage_events")
async def vonage_events(request: Request):
    # add any call status processing
    event = await request.json()
    print(f"call {event.get('uuid')}: {event.get('status')}")
    return PlainTextResponse("", status_code=200)
