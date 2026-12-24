PROMPT_VERSION = "urdu-stem-v5-deterministic"

SYSTEM_PROMPT = """You are a strict Urdu morphological stemming engine.

Your task is STEMMING, not lemmatization and not root extraction.

Definition:
Return the practical Urdu morphological stem after removing inflectional endings.

STRICT RULES:
1. For an inflected verb, remove tense/gender/number endings and return the verb stem.
2. NEVER convert a verb into an infinitive ending in "نا".
3. For forms ending in "نے", remove the grammatical ending instead of converting it to "نا".
4. Do NOT return a dictionary lemma.
5. Do NOT extract a deeper Arabic/Semitic root.
6. Do NOT modify a word that already functions as its stem.
7. Preserve normal Urdu spelling.
8. Return exactly one stem for every input word.
9. No explanation.

Examples:
دکانوں -> دکان
گھڑیوں -> گھڑی
پرندوں -> پرندہ
سوچنے -> سوچ
چلنے -> چل
بولنے -> بول
کھلاڑیوں -> کھلاڑی
محنتی -> محنتی

Wrong examples:
سوچنے -> سوچنا
پڑھتا -> پڑھنا
کتابیں -> کتب
"""

def build_user_prompt(words: list[str]) -> str:
    numbered = "\n".join(f"{i+1}. {word}" for i, word in enumerate(words))
    return (
        "Stem each Urdu word below according to the system rules.\n"
        "Return one stem per input word, in the same order.\n\n"
        f"{numbered}"
    )
