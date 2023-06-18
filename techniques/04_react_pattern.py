"""
04 - ReAct Pattern (Reasoning + Acting)
Model berpikir (Thought) -> bertindak (Action) -> mengamati (Observation) -> loop.
Pattern ini memungkinkan model menggunakan tools secara terstruktur.
"""

import os
import json
import math
import re
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")

# --- Tool definitions ---
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Hitung ekspresi matematika",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_info",
            "description": "Cari informasi faktual (simulasi)",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unit_converter",
            "description": "Konversi satuan (km ke mil, kg ke lbs, celsius ke fahrenheit)",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
]


def run_tool(name: str, args: dict) -> str:
    if name == "calculator":
        expr = args["expression"]
        allowed = set("0123456789+-*/()%. ")
        if all(c in allowed for c in expr):
            try:
                return str(eval(expr))  # noqa: S307
            except Exception as e:
                return f"Error: {e}"
        return "Error: ekspresi tidak valid"

    elif name == "search_info":
        knowledge = {
            "populasi jakarta": "Jakarta memiliki populasi sekitar 10,6 juta jiwa (2023)",
            "ibukota indonesia": "Ibukota Indonesia adalah Jakarta, namun sedang dipindahkan ke Nusantara di Kalimantan Timur",
            "python": "Python adalah bahasa pemrograman tingkat tinggi yang dirilis tahun 1991 oleh Guido van Rossum",
        }
        q = args["query"].lower()
        for key, val in knowledge.items():
            if any(word in q for word in key.split()):
                return val
        return f"Informasi tentang '{args['query']}' tidak ditemukan dalam database."

    elif name == "unit_converter":
        v = args["value"]
        f = args["from_unit"].lower()
        t = args["to_unit"].lower()
        conversions = {
            ("km", "mil"): v * 0.621371,
            ("mil", "km"): v * 1.60934,
            ("kg", "lbs"): v * 2.20462,
            ("lbs", "kg"): v / 2.20462,
            ("celsius", "fahrenheit"): v * 9/5 + 32,
            ("fahrenheit", "celsius"): (v - 32) * 5/9,
        }
        result = conversions.get((f, t))
        if result is not None:
            return f"{v} {f} = {result:.4f} {t}"
        return f"Konversi {f} ke {t} tidak didukung"

    return f"Tool '{name}' tidak dikenal"


def react_agent(pertanyaan: str, max_steps: int = 8) -> str:
    system = """Kamu adalah agent yang menggunakan pola ReAct (Reason + Act).
Untuk setiap langkah, kamu HARUS:
1. Berpikir (Thought): apa yang perlu dilakukan?
2. Bertindak (Action): panggil tool yang tepat
3. Mengamati (Observation): lihat hasil tool
4. Ulangi sampai bisa menjawab dengan Final Answer."""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": pertanyaan},
    ]

    print(f"\nPertanyaan: {pertanyaan}")
    print("-" * 50)

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        if response.choices[0].finish_reason == "stop":
            print(f"Final Answer: {msg.content}")
            return msg.content

        if response.choices[0].finish_reason == "tool_calls":
            messages.append(msg)
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                print(f"  [Step {step+1}] Thought: Perlu memanggil {tc.function.name}")
                print(f"  [Step {step+1}] Action: {tc.function.name}({args})")
                result = run_tool(tc.function.name, args)
                print(f"  [Step {step+1}] Observation: {result}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

    return "Batas langkah maksimum tercapai."


if __name__ == "__main__":
    questions = [
        "Berapa hasil 125 * 48, lalu konversi hasilnya dari km ke mil?",
        "Cari informasi tentang Python, lalu hitung berapa tahun sejak Python dirilis hingga 2024.",
    ]
    for q in questions:
        react_agent(q)
        print()
