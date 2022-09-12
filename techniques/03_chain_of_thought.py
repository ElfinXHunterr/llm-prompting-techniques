"""
03 - Chain-of-Thought (CoT) Prompting
Paksa model berpikir step-by-step sebelum menjawab.
Sangat efektif untuk matematika, logika, dan multi-step reasoning.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


def cot_simple(pertanyaan: str) -> str:
    """Zero-shot CoT: tambahkan 'Mari kita pikirkan langkah demi langkah'"""
    prompt = f"{pertanyaan}\n\nMari kita pikirkan langkah demi langkah:"
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content


def cot_few_shot(pertanyaan: str) -> str:
    """Few-shot CoT: berikan contoh proses berpikir"""
    system = "Kamu adalah asisten matematika yang selalu menjelaskan langkah-langkah solusi."
    examples = [
        {
            "role": "user",
            "content": "Jika sebuah toko menjual 150 apel per hari dan buka 6 hari seminggu, berapa apel terjual dalam 4 minggu?"
        },
        {
            "role": "assistant",
            "content": """Langkah 1: Hitung apel per minggu
150 apel/hari × 6 hari/minggu = 900 apel/minggu

Langkah 2: Hitung apel dalam 4 minggu
900 apel/minggu × 4 minggu = 3.600 apel

Jawaban: 3.600 apel terjual dalam 4 minggu."""
        },
    ]
    messages = [{"role": "system", "content": system}] + examples + [{"role": "user", "content": pertanyaan}]
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0,
    )
    return response.choices[0].message.content


def cot_structured(masalah: str) -> dict:
    """Structured CoT: minta output terstruktur dengan langkah-langkah"""
    import json
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": """Selesaikan masalah dengan format JSON:
{
  "pemahaman_masalah": "apa yang diminta",
  "langkah_langkah": ["langkah 1", "langkah 2", ...],
  "kalkulasi": "perhitungan detail",
  "jawaban_akhir": "jawaban final",
  "verifikasi": "cara cek kebenaran jawaban"
}"""
            },
            {"role": "user", "content": masalah},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


if __name__ == "__main__":
    print("=== Zero-Shot CoT ===")
    soal1 = "Sebuah kereta berangkat jam 08:30 dan tiba jam 14:15. Jika berhenti 45 menit di stasiun transit, berapa lama perjalanan murninya?"
    print(f"Soal: {soal1}")
    print(f"Jawaban:\n{cot_simple(soal1)}\n")

    print("=== Few-Shot CoT ===")
    soal2 = "Ani memiliki Rp 500.000. Dia belanja baju Rp 175.000 dan sepatu Rp 220.000, lalu mendapat kembalian diskon 10% dari total belanja. Berapa sisa uang Ani?"
    print(f"Soal: {soal2}")
    print(f"Jawaban:\n{cot_few_shot(soal2)}\n")

    print("=== Structured CoT ===")
    import json
    soal3 = "Sebuah perusahaan punya 240 karyawan. 30% bekerja di IT, 25% di Marketing, sisanya di Operations. Berapa karyawan di setiap divisi?"
    print(f"Soal: {soal3}")
    result = cot_structured(soal3)
    print(json.dumps(result, indent=2, ensure_ascii=False))
