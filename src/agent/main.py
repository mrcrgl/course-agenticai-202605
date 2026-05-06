"""Simple streamed CLI chat for OpenAI Responses API."""

from __future__ import annotations

import os
import shlex
import sys
from typing import Optional, cast

from dotenv import load_dotenv
from openai import OpenAI

from .agents import (
    AgentConfigError,
    AgentDefinition,
    agents_config_dir,
    build_agent_system_prompt,
    default_agent_identifier,
    load_agents,
)

DEFAULT_MODEL = "gpt-5"


HELP_TEXT = """Commands:
  /help                 Show this help
  /exit /quit /interrupt Exit the program
  /new                  Start a new chat thread
  /agents               List available agents
  /agent                Show current agent
  /agent <identifier>   Select agent
  /model                Show current model
  /model <name>         Set model
  /system               Show extra system instructions
  /system clear         Clear extra system instructions
  /system <text>        Set extra system instructions
"""


def stream_response(
    client: OpenAI,
    model: str,
    user_text: str,
    previous_response_id: Optional[str],
    system_prompt: str,
) -> Optional[str]:
    """Stream one response and return the response ID if completed."""
    request = {
        "model": model,
        "input": user_text,
    }
    if previous_response_id:
        request["previous_response_id"] = previous_response_id
    if system_prompt:
        request["instructions"] = system_prompt

    with client.responses.stream(**request) as stream:
        try:
            for event in stream:
                if getattr(event, "type", "") == "response.output_text.delta":
                    delta = getattr(event, "delta", "")
                    if delta:
                        print(delta, end="", flush=True)
                elif getattr(event, "type", "") == "error":
                    raise RuntimeError(str(getattr(event, "error", "Unknown streaming error")))
        except KeyboardInterrupt:
            stream.close()
            print("\n[response interrupted]")
            return None

        final_response = stream.get_final_response()

    print()
    return getattr(final_response, "id", None)


def _current_agent_definition(state: dict[str, object]) -> AgentDefinition:
    agents = cast(dict[str, AgentDefinition], state["agents"])
    current_id = cast(str, state["current_agent_id"])
    return agents[current_id]


def _render_system_prompt(state: dict[str, object]) -> str:
    agent_prompt = build_agent_system_prompt(_current_agent_definition(state))
    extra = cast(str, state["extra_system_prompt"]).strip()
    if not extra:
        return agent_prompt
    return f"{agent_prompt}\n\nAdditional instructions:\n{extra}"


def _print_agent(agent: AgentDefinition, is_current: bool = False) -> None:
    marker = "*" if is_current else " "
    print(f"{marker} {agent.identifier}")
    print(f"  role: {agent.role}")
    print(f"  behavior: {agent.behavior}")
    print("  capabilities:")
    for capability in agent.capabilities:
        print(f"    - {capability}")


def _list_agents(state: dict[str, object]) -> None:
    agents = cast(dict[str, AgentDefinition], state["agents"])
    current_id = cast(str, state["current_agent_id"])
    print("Available agents:")
    for identifier in sorted(agents):
        _print_agent(agents[identifier], is_current=(identifier == current_id))


def handle_command(command_line: str, state: dict[str, object]) -> bool:
    """Handle a slash command.

    Returns False when the app should exit.
    """
    try:
        parts = shlex.split(command_line)
    except ValueError as exc:
        print(f"Invalid command syntax: {exc}")
        return True

    if not parts:
        return True

    command = parts[0].lower()
    args = parts[1:]

    if command in {"/exit", "/quit", "/interrupt"}:
        return False

    if command == "/help":
        print(HELP_TEXT)
        return True

    if command == "/new":
        state["previous_response_id"] = None
        print("Started a new chat thread.")
        return True

    if command == "/agents":
        _list_agents(state)
        return True

    if command == "/agent":
        agents = cast(dict[str, AgentDefinition], state["agents"])
        current_id = cast(str, state["current_agent_id"])
        if not args:
            print("Current agent:")
            _print_agent(agents[current_id], is_current=True)
            return True

        selected = args[0]
        if selected not in agents:
            print(f"Unknown agent '{selected}'. Use /agents.")
            return True

        if selected == current_id:
            print(f"Agent already selected: {selected}")
            return True

        state["current_agent_id"] = selected
        state["previous_response_id"] = None
        print(f"Switched to agent: {selected}")
        print("Conversation thread reset for the new agent context.")
        return True

    if command == "/model":
        if args:
            state["model"] = args[0]
            print(f"Model set to: {state['model']}")
        else:
            print(f"Current model: {state['model']}")
        return True

    if command == "/system":
        if not args:
            current = cast(str, state["extra_system_prompt"]) or "(empty)"
            print(f"Current extra system instructions: {current}")
            return True

        if len(args) == 1 and args[0].lower() == "clear":
            state["extra_system_prompt"] = ""
            print("Extra system instructions cleared.")
            return True

        state["extra_system_prompt"] = " ".join(args)
        print("Extra system instructions updated.")
        return True

    print("Unknown command. Use /help.")
    return True


def main() -> int:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Missing OPENAI_API_KEY. Add it to your .env file.", file=sys.stderr)
        return 1

    try:
        agents = load_agents(agents_config_dir())
    except AgentConfigError as exc:
        print(f"Agent configuration error: {exc}", file=sys.stderr)
        return 1

    requested_agent = os.getenv("OPENAI_AGENT", "").strip()
    if requested_agent and requested_agent in agents:
        current_agent_id = requested_agent
    elif requested_agent and requested_agent not in agents:
        print(
            f"OPENAI_AGENT '{requested_agent}' not found, falling back to default.",
            file=sys.stderr,
        )
        current_agent_id = default_agent_identifier(agents)
    else:
        current_agent_id = default_agent_identifier(agents)

    client = OpenAI(api_key=api_key)

    state: dict[str, object] = {
        "model": os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
        "extra_system_prompt": os.getenv("OPENAI_SYSTEM_PROMPT", ""),
        "previous_response_id": None,
        "agents": agents,
        "current_agent_id": current_agent_id,
    }

    print("OpenAI Chat CLI")
    print(f"Current agent: {current_agent_id}")
    print("Type /help for commands. Press Ctrl+C during generation to stop a response.")

    while True:
        try:
            user_text = input("\nYou> ").strip()
        except EOFError:
            print("\nBye.")
            break
        except KeyboardInterrupt:
            print("\nBye.")
            break

        if not user_text:
            continue

        if user_text.startswith("/"):
            should_continue = handle_command(user_text, state)
            if not should_continue:
                print("Bye.")
                break
            continue

        print("Assistant> ", end="", flush=True)
        try:
            response_id = stream_response(
                client=client,
                model=str(state["model"]),
                user_text=user_text,
                previous_response_id=cast(Optional[str], state["previous_response_id"]),
                system_prompt=_render_system_prompt(state),
            )
            if response_id:
                state["previous_response_id"] = response_id
        except Exception as exc:  # noqa: BLE001
            print(f"\nRequest failed: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
