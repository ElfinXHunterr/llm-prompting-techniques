"""
02 - Few-Shot Prompting
Berikan beberapa contoh (shots) sebelum tanya ke model.
Sangat efektif untuk mengontrol format output dan tugas spesifik.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


def few_shot(system: str, examples: list[dict], query: str) -> str:
    """
    examples: list of {"input": str, "output": str}
    """
    messages = [{"role": "system", "content": system}]
    for ex in examples:
        messages.append({"role": "user", "content": ex["input"]})
        messages.append({"role": "assistant", "content": ex["output"]})
    messages.append({"role": "user", "content": query})

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    # Contoh 1: Ekstraksi entitas dengan format konsisten
    print("=== Few-Shot: Ekstraksi Produk ===")
    examples_produk = [
        {
            "input": "Laptop ASUS VivoBook 14 seharga Rp 8.500.000 tersedia warna abu-abu.",
            "output": "Produk: Laptop ASUS VivoBook 14 | Harga: Rp 8.500.000 | Warna: Abu-abu",
        },
        {
            "input": "Sepatu Nike Air Max ukuran 42, harganya Rp 1.200.000, warna putih.",
            "output": "Produk: Sepatu Nike Air Max | Harga: Rp 1.200.000 | Warna: Putih",
        },
    ]
    query = "HP Samsung Galaxy A54 dijual Rp 4.200.000 tersedia warna hitam dan ungu."
    result = few_shot("Ekstrak informasi produk dari teks.", examples_produk, query)
    print(f"  Input : {query}")
    print(f"  Output: {result}")

    # Contoh 2: Gaya bahasa konsisten
    print("\n=== Few-Shot: Ubah Formal ke Santai ===")
    examples_gaya = [
        {
            "input": "Dengan hormat, kami mengucapkan terima kasih atas perhatian Anda.",
            "output": "Makasih banget ya udah mau perhatiin!",
        },
        {
            "input": "Diharapkan Bapak/Ibu dapat hadir tepat waktu pada acara tersebut.",
            "output": "Kuy dateng on time ya, jangan telat!",
        },
    ]
    formal = "Perkenalkan, saya adalah asisten yang siap membantu kebutuhan Anda sehari-hari."
    result = few_shot("Ubah kalimat formal ke gaya bahasa santai/gaul Indonesia.", examples_gaya, formal)
    print(f"  Formal : {formal}")
    print(f"  Santai : {result}")

    # Contoh 3: Klasifikasi intent chatbot
    print("\n=== Few-Shot: Intent Classification ===")
    examples_intent = [
        {"input": "Berapa harga produk ini?", "output": "TANYA_HARGA"},
        {"input": "Mau pesan 2 buah dong", "output": "PESAN_PRODUK"},
        {"input": "Kapan pesanan saya sampai?", "output": "CEK_PENGIRIMAN"},
        {"input": "Saya mau complaint nih", "output": "KOMPLAIN"},
    ]
    queries = [
        "Bisa kasih diskon gak?",
        "Orderan saya nomor 12345 mana ya?",
        "Produknya ada warna biru tidak?",
    ]
    for q in queries:
        result = few_shot("Klasifikasikan intent dari pesan customer.", examples_intent, q)
        print(f"  '{q}' -> {result}")
