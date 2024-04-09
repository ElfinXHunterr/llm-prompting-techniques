"""
05 - Tree of Thought (ToT) Prompting
Eksplorasi beberapa jalur berpikir secara paralel, lalu pilih yang terbaik.
Efektif untuk masalah kreatif, strategis, atau yang punya banyak solusi.
"""

import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


def generate_thoughts(masalah: str, n_thoughts: int = 3) -> list[str]:
    """Generate beberapa pemikiran/pendekatan berbeda untuk satu masalah."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": f"Generate tepat {n_thoughts} pendekatan berbeda untuk menyelesaikan masalah berikut. Format: nomor. [pendekatan]",
            },
            {"role": "user", "content": masalah},
        ],
        temperature=0.8,
    )
    raw = response.choices[0].message.content
    thoughts = [line.strip() for line in raw.split("\n") if line.strip() and line[0].isdigit()]
    return thoughts[:n_thoughts]


def evaluate_thought(masalah: str, thought: str) -> dict:
    """Evaluasi kualitas sebuah pendekatan."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": """Evaluasi pendekatan berikut untuk masalah yang diberikan.
Kembalikan JSON: {"skor": 1-10, "kelebihan": "...", "kekurangan": "...", "layak": true/false}""",
            },
            {
                "role": "user",
                "content": f"Masalah: {masalah}\nPendekatan: {thought}",
            },
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def expand_thought(masalah: str, thought: str) -> str:
    """Kembangkan pendekatan yang dipilih menjadi solusi lengkap."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Kembangkan pendekatan ini menjadi solusi yang detail dan actionable.",
            },
            {
                "role": "user",
                "content": f"Masalah: {masalah}\nPendekatan terpilih: {thought}\n\nBuat solusi lengkap:",
            },
        ],
    )
    return response.choices[0].message.content


def tree_of_thought(masalah: str, n_branches: int = 3) -> dict:
    """Jalankan Tree of Thought untuk sebuah masalah."""
    print(f"Masalah: {masalah}")
    print(f"\n[1] Generating {n_branches} branches...")
    thoughts = generate_thoughts(masalah, n_branches)

    evaluations = []
    print("\n[2] Evaluating each branch...")
    for i, thought in enumerate(thoughts):
        print(f"  Branch {i+1}: {thought[:60]}...")
        eval_result = evaluate_thought(masalah, thought)
        evaluations.append({"thought": thought, "eval": eval_result})
        print(f"    Skor: {eval_result.get('skor', 'N/A')}/10")

    # Pilih branch terbaik
    best = max(evaluations, key=lambda x: x["eval"].get("skor", 0))
    print(f"\n[3] Best branch (skor {best['eval'].get('skor')}): {best['thought'][:80]}...")

    print("\n[4] Expanding best solution...")
    final_solution = expand_thought(masalah, best["thought"])

    return {
        "masalah": masalah,
        "semua_pendekatan": evaluations,
        "pendekatan_terbaik": best["thought"],
        "solusi_final": final_solution,
    }


if __name__ == "__main__":
    masalah = "Bagaimana cara meningkatkan produktivitas tim developer yang bekerja remote?"
    result = tree_of_thought(masalah, n_branches=3)

    print("\n" + "="*60)
    print("SOLUSI FINAL:")
    print("="*60)
    print(result["solusi_final"])
