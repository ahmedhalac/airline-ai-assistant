import json
from openai import OpenAI
from config import OPENAI_API_KEY, OPENAI_MODEL_NAME
from prompts import BASE_SYSTEM_MESSAGE
from constants import TICKET_PRICES, PRICE_FUNCTION
import gradio as gr

openai = OpenAI(api_key=OPENAI_API_KEY)


def get_ticket_price(destination_city: str) -> str:
    print(f"Tool get_ticket_price called for {destination_city}")
    city = destination_city.lower()
    return TICKET_PRICES.get(city, "Unknown")


tools = [{"type": "function", "function": PRICE_FUNCTION},]

def handle_tool_call(message):
    tool_call = message.tool_calls[0]
    arguments = json.loads(tool_call.function.arguments)
    city = arguments.get('destination_city')
    price = get_ticket_price(city)
    response = {
        "role": "tool",
        "content": json.dumps({"destination_city": city,"price": price}),
        "tool_call_id": tool_call.id
    }
    return response

def chat(message, history):
    messages = (
        [{"role": "system", "content": BASE_SYSTEM_MESSAGE}]
        + history
        + [{"role": "user", "content": message}]
    )
    response = openai.chat.completions.create(
        model=OPENAI_MODEL_NAME, messages=messages, tools=tools
    )

    if response.choices[0].finish_reason == "tool_calls":
        message = response.choices[0].message
        response = handle_tool_call(message)
        messages.append(message)
        messages.append(response)
        response = openai.chat.completions.create(model=OPENAI_MODEL_NAME, messages=messages)

    return response.choices[0].message.content

gr.ChatInterface(fn=chat, type="messages").launch()