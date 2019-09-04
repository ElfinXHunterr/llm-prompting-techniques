# LLM Prompting Techniques

Koleksi teknik prompting untuk Large Language Models menggunakan OpenAI API.

## Teknik yang Dibahas

| File | Teknik | Deskripsi |
|------|--------|-----------|
| `techniques/01_zero_shot.py` | Zero-Shot | Langsung tanya tanpa contoh |
| `techniques/02_few_shot.py` | Few-Shot | Berikan beberapa contoh sebelum tanya |
| `techniques/03_chain_of_thought.py` | Chain-of-Thought | Paksa model berpikir step-by-step |
| `techniques/04_react_pattern.py` | ReAct | Reasoning + Acting secara bergantian |
| `techniques/05_tree_of_thought.py` | Tree of Thought | Eksplorasi banyak jalur berpikir |
| `utils/prompt_templates.py` | Templates | Reusable prompt templates |

## Instalasi

```bash
pip install -r requirements.txt
cp .env.example .env
```

## Kapan Pakai Teknik Apa?

- **Zero-Shot**: Tugas sederhana, model sudah tahu konteksnya
- **Few-Shot**: Butuh format output tertentu, atau tugas yang spesifik
- **Chain-of-Thought**: Matematika, logika, multi-step reasoning
- **ReAct**: Butuh tools eksternal atau informasi real-time
- **Tree of Thought**: Problem kompleks dengan banyak solusi potensial
