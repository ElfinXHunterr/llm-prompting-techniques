"""
01 - Zero-Shot Prompting
Model langsung menjawab tanpa diberikan contoh terlebih dahulu.
Cocok untuk tugas umum yang sudah dipahami model.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


def zero_shot(prompt: str, system: str = "You are a helpful assistant.") -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    # Contoh 1: Klasifikasi sentimen tanpa contoh
    print("=== Zero-Shot: Klasifikasi Sentimen ===")
    teks_list = [
        "Produk ini sangat bagus, aku sangat puas!",
        "Kecewa banget, barangnya rusak waktu sampai.",
        "Lumayan lah, sesuai harga.",
    ]
    for teks in teks_list:
        result = zero_shot(
            f"Klasifikasikan sentimen kalimat berikut sebagai POSITIF, NEGATIF, atau NETRAL.\nKalimat: {teks}\nJawab hanya dengan satu kata."
        )
        print(f"  '{teks}' -> {result}")

    # Contoh 2: Terjemahan tanpa contoh
    print("\n=== Zero-Shot: Terjemahan ===")
    kalimat = "Kecerdasan buatan sedang mengubah dunia dengan cepat."
    result = zero_shot(f"Terjemahkan ke bahasa Inggris:\n{kalimat}")
    print(f"  ID: {kalimat}")
    print(f"  EN: {result}")

    # Contoh 3: Ekstraksi informasi
    print("\n=== Zero-Shot: Ekstraksi Info ===")
    teks = "Budi Santoso lahir di Surabaya pada 15 Maret 1990, bekerja sebagai software engineer di Jakarta."
    result = zero_shot(
        f"Ekstrak: nama, kota lahir, tanggal lahir, pekerjaan, kota tinggal dari teks berikut dalam format JSON.\nTeks: {teks}"
    )
    print(f"  {result}")
