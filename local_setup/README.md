## Local docker setup

A basic local setup includes usage of [Twilio](telephony_server/twilio_api_server.py), [Plivo](telephony_server/plivo_api_server.py) or [Vonage](telephony_server/vonage_api_server.py) for telephony. We have dockerized the setup in `local_setup/`. One will need to populate an environment `.env` file from `.env.sample`.

The setup consists of four containers:

1. Telephony web server:
   * Choosing Twilio: for initiating the calls one will need to set up a [Twilio account](https://www.twilio.com/docs/usage/tutorials/how-to-use-your-free-trial-account)
   * Choosing Plivo: for initiating the calls one will need to set up a [Plivo account](https://www.plivo.com/)
   * Choosing Vonage: for initiating the calls one will need to create a [Vonage application](https://dashboard.vonage.com/applications) with Voice enabled, link a number to it, and enable the `vonage-app` tunnel in `ngrok-config.yml`
2. Bolna server: for creating and handling agents 
3. `ngrok`: for tunneling. One will need to add the `authtoken` to `ngrok-config.yml`
4. `redis`: for persisting agents & prompt data

### For local use only

This example is meant for trying Bolna on your own machine. Before starting it:

* Set `LOCAL_SETUP_API_KEY` in `.env` to a long random value, for example the output of `openssl rand -hex 32`. The servers refuse to start without it.
* Send the key with every request as `Authorization: Bearer <key>`. `quickstart_client.py` reads it from the environment and passes it as the `api_key` query parameter of the chat websocket.

What is reachable, and from where:

* The ngrok tunnel gives the Bolna server and both telephony servers public URLs. Anyone who finds those URLs can reach them, which is why the agent routes, the chat websocket and `/call` need the key.
* The provider callbacks take no key. The connect routes (`/twilio_connect`, `/plivo_connect`) answer only requests signed with your Twilio or Plivo auth token, and hand the provider a token for the call's audio stream that expires after a minute. `/plivo_hangup_callback` does nothing.
* On your machine, the servers and the ngrok inspector listen on `127.0.0.1` only. Redis is reachable only from the other containers; use `docker compose exec redis redis-cli` to inspect it.

For example, to place a call through Twilio:

```bash
curl -X POST http://localhost:8001/call \
  -H "Authorization: Bearer $LOCAL_SETUP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"agent_id": "<agent id>", "recipient_phone_number": "<number>"}'
```

### Quick Start

The easiest way to get started is to use the provided script:

```bash
chmod +x start.sh
./start.sh
```

This script will check for Docker dependencies, build all services with BuildKit enabled, and start them in detached mode.

### Manual Setup

Alternatively, you can manually build and run the services:

1. Make sure you have Docker with Docker Compose V2 installed
2. Enable BuildKit for faster builds:
   ```bash
   export DOCKER_BUILDKIT=1
   export COMPOSE_DOCKER_CLI_BUILD=1
   ```
3. Build the images:
   ```bash
   docker compose build
   ```
4. Run the services:
   ```bash
   docker compose up -d
   ```

To run specific services only:

```bash
docker compose up -d bolna-app twilio-app
# or
docker compose up -d bolna-app plivo-app
# or
docker compose up -d bolna-app vonage-app
```

Once the docker containers are up, you can now start to create your agents and instruct them to initiate calls.



## Example agents to create, use and start making calls
Go to the [Bolna examples](https://examples.bolna.dev/) to try out sample agents.
