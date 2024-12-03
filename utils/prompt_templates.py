"""
Reusable Prompt Templates
Kumpulan template prompt yang bisa dipakai ulang untuk berbagai tugas.
"""

import os
from string import Template
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


class PromptTemplate:
    """Template prompt dengan variable substitution."""

    def __init__(self, template: str, system: str = "You are a helpful assistant."):
        self.template = Template(template)
        self.system = system

    def format(self, **kwargs) -> str:
        return self.template.substitute(**kwargs)

    def run(self, **kwargs) -> str:
        prompt = self.format(**kwargs)
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": self.system},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content


# --- Template Koleksi ---

SENTIMENT_TEMPLATE = PromptTemplate(
    template="Analisis sentimen dari teks berikut dan berikan label (POSITIF/NEGATIF/NETRAL) beserta alasannya.\n\nTeks: $text",
    system="Kamu adalah analis sentimen yang akurat.",
)

SUMMARIZE_TEMPLATE = PromptTemplate(
    template="Rangkum teks berikut dalam maksimal $max_sentences kalimat. Fokus pada poin-poin utama.\n\nTeks:\n$text",
    system="Kamu adalah ahli merangkum teks.",
)

TRANSLATE_TEMPLATE = PromptTemplate(
    template="Terjemahkan teks berikut dari $from_lang ke $to_lang. Pertahankan tone dan gaya aslinya.\n\nTeks: $text",
    system="Kamu adalah penerjemah profesional.",
)

CODE_REVIEW_TEMPLATE = PromptTemplate(
    template="""Review kode $language berikut. Berikan feedback tentang:
1. Bug potensial
2. Performa
3. Best practices
4. Saran perbaikan

Kode:
```$language
$code
```""",
    system="Kamu adalah senior software engineer yang melakukan code review.",
)

EMAIL_TEMPLATE = PromptTemplate(
    template="""Tulis email profesional dalam bahasa $bahasa dengan:
- Tujuan: $tujuan
- Penerima: $penerima
- Poin utama: $poin_utama
- Tone: $tone""",
    system="Kamu adalah professional writer yang mahir menulis email bisnis.",
)

EXPLAIN_TEMPLATE = PromptTemplate(
    template="Jelaskan konsep '$konsep' kepada $audiens. Gunakan analogi dan contoh yang mudah dipahami.",
    system="Kamu adalah guru yang pandai menjelaskan konsep kompleks dengan sederhana.",
)


if __name__ == "__main__":
    print("=== Sentiment Analysis ===")
    result = SENTIMENT_TEMPLATE.run(text="Aplikasi ini loading-nya lambat banget, tapi fiturnya lengkap sih.")
    print(result)

    print("\n=== Summarize ===")
    long_text = """
    Kecerdasan buatan (AI) telah berkembang pesat dalam beberapa tahun terakhir.
    Dari asisten virtual hingga kendaraan otonom, AI kini hadir di berbagai aspek kehidupan.
    Model bahasa besar seperti GPT-4 mampu menulis, menerjemahkan, dan menjawab pertanyaan kompleks.
    Namun, perkembangan ini juga memunculkan kekhawatiran tentang etika, privasi, dan dampak terhadap lapangan pekerjaan.
    Para ahli menekankan pentingnya regulasi yang bijak untuk memastikan AI berkembang secara bertanggung jawab.
    """
    result = SUMMARIZE_TEMPLATE.run(text=long_text.strip(), max_sentences="2")
    print(result)

    print("\n=== Explain to Beginner ===")
    result = EXPLAIN_TEMPLATE.run(konsep="Machine Learning", audiens="siswa SMA yang baru belajar programming")
    print(result)
