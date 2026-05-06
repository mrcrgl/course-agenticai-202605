# OpenAI Chat CLI (Python)

A basic command-line chat app using the OpenAI Responses API with streamed output.

## Features

- Streaming assistant responses in real time
- Multi-turn chat via `previous_response_id`
- YAML-defined agent profiles under `configs/agents/*.yaml`
- Agent-aware system prompt enforcement (role, behavior, capabilities)
- Slash commands to control chat flow and active agent
- Secrets loaded from `.env`

## Agent Configuration

Each agent is a YAML file at:

`configs/agents/{agent}.yaml`

Required fields:

- `identifier` (string)
- `role` (string)
- `behavior` (string)
- `capabilities` (list of strings)

Included examples:

- `configs/agents/personal_assistant.yaml`
- `configs/agents/loyalty_program_manager.yaml`

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

3. Create `.env` from the template:

```bash
cp .env.example .env
```

4. Configure `.env`:

```dotenv
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-5
OPENAI_AGENT=personal_assistant
```

## Run

```bash
PYTHONPATH=src python3 -m agent.main
```

Or install as a script and run:

```bash
python3 -m pip install -e .
openai-chat
```

## Slash Commands

- `/help` show commands
- `/exit`, `/quit`, or `/interrupt` exit app
- `/new` reset conversation thread
- `/agents` list available agents
- `/agent` show current agent
- `/agent <identifier>` select active agent and reset thread
- `/model` show current model
- `/model <name>` set model
- `/system` show extra system instructions
- `/system clear` clear extra system instructions
- `/system <text>` set extra system instructions

## Notes

- Press `Ctrl+C` while streaming to stop the current response.
- Agent role/behavior/capabilities are injected into every request's system instructions.
- Out-of-scope requests are expected to be declined according to the active agent profile.
