"""Build a compact Mandarin syllable index for the supported Han range."""
from pathlib import Path
from tempfile import NamedTemporaryFile

from pypinyin import Style, lazy_pinyin

syllables = {}
with NamedTemporaryFile(dir=".", delete=False) as out:
    for code in range(0x4E00, 0xA000):
        char = chr(code)
        tone = lazy_pinyin(char, style=Style.TONE3, neutral_tone_with_five=True)[0]
        # Unmapped characters retain their own unique identity.
        index = syllables.setdefault(tone, len(syllables) + 1)
        out.write(index.to_bytes(2, "little"))
Path(out.name).replace("tones.bin")
