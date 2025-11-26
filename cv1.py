

"""Example: show Ollama tooling flow for a simple add_numbers tool.

This script demonstrates the pattern:
1. Tell the model about an available function (tool) via a descriptor.
2. The model may return a tool call with arguments.
3. The script executes the requested function locally.
4. The script returns the function result to the model and requests a final reply.

Set `OLLAMA_HOST` if your Ollama daemon is running in Docker (e.g. http://localhost:11434).
Set `OLLAMA_MODEL` to the model name the daemon has (default: 'llama3.2').
"""

import os
import json
from pprint import pprint
from typing import Any, Dict

from ollama import ChatResponse, Client

# Configure client and model
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

client = Client(host=OLLAMA_HOST)


def add_numbers(a: int, b: int) -> Dict[str, Any]:
    """Simple tool: add two integers and return structured result."""
    try:
        a_i = int(a)
        b_i = int(b)
    except Exception:
        raise ValueError("Both 'a' and 'b' must be integers or strings convertible to int")
    return {"a": a_i, "b": b_i, "sum": a_i + b_i}


# Tool descriptor the model can see. The model will use this schema to construct arguments.
add_numbers_tool = {
    "type": "function",
    "function": {
        "name": "add_numbers",
        "description": "Add two integers and return the result as JSON {a, b, sum}",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "integer", "description": "First integer"},
                "b": {"type": "integer", "description": "Second integer"},
            },
            "required": ["a", "b"],
        },
    },
}

# Map function name to local callable for execution
available_functions = {"add_numbers": add_numbers}


def main():
    # Example user message: ask the model to add two numbers
    messages = [
        {"role": "user", "content": "Please add 12 and 30 using the add_numbers tool and return the result."}
    ]

    # Tell the model about the add_numbers tool
    response: ChatResponse = client.chat(MODEL, messages=messages, tools=[add_numbers_tool])

    print("--- Full response object ---")
    pprint(response)

    # Check if model requested a tool call
    tool_calls = getattr(response.message, "tool_calls", None)
    if not tool_calls:
        print("Model did not call any tool. Model reply:\n", response.message.content)
        return

    # Take the first tool call (could loop if multiple)
    tool_call = tool_calls[0]
    func_name = tool_call.function.name
    func_args = tool_call.function.arguments or {}

    print(f"Model requested tool: {func_name} with args: {func_args}")

    if func_name not in available_functions:
        print(f"No local implementation for function '{func_name}'")
        return

    # Validate and execute safely
    try:
        # Basic validation: ensure required keys present
        if "a" not in func_args or "b" not in func_args:
            raise ValueError("Missing required arguments 'a' and/or 'b'")

        result = available_functions[func_name](**func_args)
    except Exception as e:
        # Return failure info to the model
        error_msg = {"error": str(e)}
        messages.append(response.message)
        messages.append({"role": "tool", "name": func_name, "content": json.dumps(error_msg)})
        final = client.chat(MODEL, messages=messages)
        print("Final model reply after tool error:\n", final.message.content)
        return

    print("Local function result:", result)

    # Feed the tool result back to the model and ask for final answer
    messages.append(response.message)
    messages.append({"role": "tool", "name": func_name, "content": json.dumps(result)})

    final: ChatResponse = client.chat(MODEL, messages=messages)
    print("--- Final model reply: ---")
    print(final.message.content)


if __name__ == "__main__":
    main()
