# Bolna API Documentation

## Endpoints

### Get Agent
Retrieves an agent's information by agent id.

**Endpoint:** `GET /agent/{agent_id}`

**Parameters:**
- `agent_id` (path) - string, required: Unique identifier of the agent

### Create Agent
Creates a new agent with specified configuration.

**Endpoint:** `POST /agent`

**Request Body:**
```json
{
  "agent_config": {
    "agent_name": "Alfred",
    "agent_type": "other",
    "tasks": [
      {
        "task_type": "conversation",
        "toolchain": {
          "execution": "parallel",
          "pipelines": [["transcriber", "llm", "synthesizer"]]
        },
        "tools_config": {
          "input": { "format": "wav", "provider": "twilio" },
          "output": { "format": "wav", "provider": "twilio" },
          "transcriber": {
            "encoding": "linear16",
            "language": "en",
            "provider": "deepgram",
            "stream": true
          },
          "llm_agent": {
            "agent_type": "simple_llm_agent",
            "agent_flow_type": "streaming",
            "llm_config": {
              "provider": "openai",
              "model": "gpt-4o-mini",
              "request_json": true
            }
          },
          "synthesizer": {
            "audio_format": "wav",
            "provider": "elevenlabs",
            "stream": true,
            "provider_config": {
              "voice": "George",
              "model": "eleven_turbo_v2_5",
              "voice_id": "JBFqnCBsd6RMkjVDRZzb"
            },
            "buffer_size": 100.0
          }
        },
        "task_config": {
          "hangup_after_silence": 30.0
        }
      }
    ],
    "agent_welcome_message": "How are you doing Bruce?"
  },
  "agent_prompts": {
    "task_1": {
      "system_prompt": "Why Do We Fall, Sir? So That We Can Learn To Pick Ourselves Up."
    }
  }
}
```

**Response:**
200 OK
```json
{
  "agent_id": "uuid-string",
  "state": "created"
}
```

### Edit Agent
Updates an existing agent's configuration.

**Endpoint:** `PUT /agent/{agent_id}`

**Parameters:**
- `agent_id` (path) - string, required: Unique identifier of the agent

**Request Body:**
Same as Create Agent endpoint


### Delete Agent
Deletes an agent from the system.

**Endpoint:** `DELETE /agent/{agent_id}`

**Parameters:**
- `agent_id` (path) - string, required: Unique identifier of the agent

**Response:**
200 OK
```json
{
  "agent_id": "string",
  "state": "deleted"
}
```


Retrieves all agents from the system.

**Endpoint:** `GET /all`

**Response:**
200 OK
```json
{
  "agents": [
    {
      "agent_id": "string",
      "data": {
        "agent_config": {
          "agent_name": "Alfred",
          "agent_type": "other",
          "tasks": []
        },
        "agent_prompts": {}
      }
    }
  ]
}
## Follow-up tasks

### WhatsApp follow-up
Sends a WhatsApp message through the Meta WhatsApp Cloud API after a call ends. Add a task with `task_type` `"whatsapp"` after a `conversation` task; it also picks up the `summary` and `extraction_details` produced by `summarization` and `extraction` tasks in the chain.

**Task configuration:**
```json
{
  "task_type": "whatsapp",
  "tools_config": {
    "whatsapp": {
      "message_type": "text",
      "message": "Hi {name}, thanks for your time today. {summary}"
    }
  }
}
```

Use `"message_type": "template"` with `template_name`, `language_code` and `template_parameters` for pre-approved templates. `{placeholders}` interpolate from the call summary and extracted data. The recipient is taken from `recipient_phone_number` in this config, then the number that was dialled, then the `WHATSAPP_RECIPIENT_PHONE_NUMBER` env var. Set `WHATSAPP_ACCESS_TOKEN` and `WHATSAPP_PHONE_NUMBER_ID` for your Meta app; `WHATSAPP_API_VERSION` and `WHATSAPP_DEFAULT_COUNTRY_CODE` are optional.
