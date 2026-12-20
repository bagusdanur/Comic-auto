"""Indonesian editorial policy and conservative terminology validation."""
import re
POLICY_VERSION='natural-id-v2'
LANGUAGE_POLICY='''Use ultra-natural spoken Indonesian comic dialogue (ala top Indonesian scanlation), NEVER stiff/textbook Indonesian or word-for-word English syntax.
Match the genre and scene register cleanly:
- Modern slice-of-life / romcom / school / everyday scenes: use lively, relaxed spoken Indonesian (aku/kamu, nggak, udah, kayaknya, aja, sih, kok, nih, dong, bikin, cepetan, beliin, maksain). NEVER use stiff textbook words like "apakah", "bukankah", "tampaknya", "karenanya", "merupakan", "untukmu", "membuat pengumuman", "mengapa", "dipahami" in casual scenes!
  - Bad (stiff): "SECARA TEKNIS, BUKANKAH SEHARUSNYA AKU..." -> Good: "SEBENARNYA, BUKANNYA HARUSNYA AKU..."
  - Bad (stiff): "AKU BELIKAN BAJU UNTUKMU." -> Good: "SINI AKU BELIIN BAJU."
  - Bad (stiff): "KALAU SAJA MEREKA CEPATAN MEMBUAT PENGUMUMAN" -> Good: "COBA AJA MEREKA CEPETAN BIKIN PENGUMUMAN"
- Action / murim / fantasy / historical scenes: keep punchy, natural spoken Indonesian with dramatic weight (aku/kau, tak/nggak, sialan, bajingan, siap/mengerti), NEVER awkward literal translations:
  - Bad: "YA, DIPAHAMI." -> Good: "SIAP, MENGERTI." or "BAIK, PAHAM."
  - Bad: "TAMPAKNYA OBATNYA AKHIRNYA MULAI BEKERJA." -> Good: "KAYAKNYA OBATNYA UDAH MULAI BEREAKSI."
  - Bad: "APAKAH DANTIAN KU SUDAH HANCUR TOTAL?" -> Good: "APA DANTIANKU UDAH HANCUR TOTAL?!"
  - Bad: "Mengkhianat? Apa maksudmu?" -> Good: "Khianat? Apa maksudmu?"
Preserve actor, target, negation, comparison direction, cause and consequence.
NEVER leave ordinary English words untranslated inside Indonesian sentences (NEVER write "seems nya", "well", "actually", "literally").
NEVER split Indonesian clitics from their stem: write "kukumpulkan" (not "ku kumpulkan"), "dantianku" (not "dantian ku"), "kupakai" (not "ku pakai"), "berani-beraninya" (not "berani-nyanya"), "nganggep" (not "ngangge").
Keep ONE consistent register inside a single sentence and across a character's monologue.
Names, places and named skills follow canonical terminology. Approved terminology wins over style.
Read interrupted bubbles as a sequence; preserve unfinished speech, emotion, jokes and plot facts.
WAJIB pakai kata Bahasa Indonesia yang nyata dan lazim di KBBI atau percakapan sehari-hari Indonesia.
DILARANG mengarang kata/imbuhan aneh atau tidak ada dalam Bahasa Indonesia (contoh salah: "kekejauhan", "seberdekat", "nungkep", "kegedean" untuk "too close" — untuk "too close" pakai "terlalu dekat" atau "kedekatan"; untuk "bowing my head" pakai "menundukkan kepala" atau "nunduk").
DILARANG membalik makna kalimat sumber (misal "a little red, doesn't hurt" HARUS tetap "agak merah, nggak sakit", BUKAN "nggak merah").
Abaikan sampah OCR acak di ujung kalimat (seperti "iCHNH", "iON") — jangan ikut dimasukkan ke terjemahan.
Silently proofread every single line for invented/unnatural Indonesian words, typos, leftover English words, stiff wording, and natural spoken rhythm before returning JSON. Output no editorial notes.'''

def restore_aliases(text, aliases):
    """Kembalikan varian istilah/nama ke bentuk kanonik dari memori.

    `aliases` memetakan bentuk yang salah (biasanya hasil terjemahan model)
    ke bentuk kanonik, mis. {"Penyihir Es": "Ice Witch", "Tori": "TOURI"}.
    Hanya token utuh yang diganti supaya kata lain tidak ikut berubah.
    """
    if not aliases or not text:
        return text
    for variant, canonical in sorted(aliases.items(), key=lambda pair: len(pair[0]), reverse=True):
        if not variant or not canonical:
            continue
        if str(variant).casefold() == str(canonical).casefold():
            continue
        text = term_pattern(str(variant)).sub(str(canonical), text)
    return text


def term_pattern(term,plural=False):
    return re.compile(r'(?<!\w)'+re.escape(term)+(r'(?:s)?' if plural and term[-1:].isalpha() else '')+r'(?!\w)',re.I)

# Ordinary English function words that are never a character name. An entry
# like "An" -> "An" (seen when a memory run mistook the article for a name)
# makes terminology_errors demand the literal token in every translation
# starting with "An ...", which no correct Indonesian sentence can satisfy;
# the job then fails after its retries. These are skipped on both the read
# and the write side so a bad memory entry can neither block a chapter nor be
# created by a later one.
STOPWORD_TERMS = {
    'a', 'an', 'the', 'and', 'but', 'or', 'if', 'in', 'on', 'at', 'to', 'of',
    'is', 'are', 'was', 'were', 'be', 'do', 'does', 'did', 'not', 'no', 'yes',
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us',
    'them', 'my', 'your', 'his', 'its', 'our', 'their', 'this', 'that',
    'these', 'those', 'as', 'by', 'for', 'with', 'so', 'than', 'then', 'there',
}


def enforce_term(term, target):
    """True when a glossary pair is safe to require at validation time."""
    key = str(term or '').strip()
    value = str(target or '').strip()
    if not key or not value:
        return False
    # A stopword can never be a required proper noun.
    if key.casefold() in STOPWORD_TERMS:
        return False
    # Case-insensitive identity of a single short word ("An" -> "An", "EL" ->
    # "EL") carries no translation instruction, so requiring it only risks
    # false failures: the Indonesian line may legitimately drop the token.
    if key.casefold() == value.casefold() and len(key) <= 3 and key.isalpha():
        return False
    return True


def terminology_errors(items,rows,glossary):
    errors=[]
    for source,row in zip(items,rows):
        occupied=[]
        for term,target in sorted(glossary.items(),key=lambda pair:len(pair[0]),reverse=True):
            if not enforce_term(term,target):continue
            matches=[m for m in term_pattern(term,True).finditer(source['text']) if not any(m.start()<b and m.end()>a for a,b in occupied)]
            if not matches:continue
            occupied.extend(m.span() for m in matches)
            if not term_pattern(target).search(row['translation']):errors.append(f"{source['id']}: retain {term!r} as {target!r}")
    return errors

def grounded_updates(updates,items,glossary):
    sources='\n'.join(item['text'] for item in items)
    existing={key.casefold() for key in glossary}
    return {key:value for key,value in updates.items()
            if key.casefold() not in existing
            and enforce_term(key,value)
            and term_pattern(key,True).search(sources)}

# Pemanggilan (honorifik) yang sering dipilih acak oleh model: Pak/Mas/Tuan
# untuk sumber yang sama ("Mr. Takeru"). Semua varian sebelum nama yang sama
# dinormalkan ke satu bentuk kanonik agar tidak berubah antar halaman.
ADDRESS_TOKENS = (
    "Pak", "Bapak", "Mas", "Mbak", "Tuan", "Nona", "Nyonya", "Bu", "Kak",
    "Om", "Tante", "Sdr", "Saudara", "Mr", "Mr.", "Sir", "Madam", "Young Master",
)

GENERIC_ADDRESS = {
    "mr": "Tuan", "mr.": "Tuan", "mister": "Tuan", "sir": "Tuan",
    "young master": "Tuan Muda", "miss": "Nona", "mrs": "Nyonya", "mrs.": "Nyonya",
}

# Gender honorifik Indonesia. Dipakai untuk memverifikasi bahwa sapaan yang
# dipelajari cocok dengan gender di teks sumber, bukan sekadar kemunculan
# pertama hasil model (yang dulu mengunci "Bu Guru" untuk semua guru).
MALE_HONORIFICS = {"pak", "bapak", "mas", "tuan", "tuan muda", "om"}
FEMALE_HONORIFICS = {"bu", "ibu", "mbak", "nona", "nyonya", "tante"}

# Sinyal gender yang andal dari teks sumber Inggris. Kata ambigu seperti
# "miss" (bisa kata kerja) sengaja tidak dipakai supaya tidak salah kunci.
_MALE_SOURCE = re.compile(
    r"\b(he|him|his|himself|mr\.?|mister|sir|young master)\b", re.I
)
_FEMALE_SOURCE = re.compile(
    r"\b(she|her|hers|herself|mrs\.?|madam|young lady)\b", re.I
)


def honorific_gender(honorific: str) -> str:
    value = str(honorific or "").strip().casefold()
    if value in MALE_HONORIFICS:
        return "male"
    if value in FEMALE_HONORIFICS:
        return "female"
    return "neutral"


def source_gender(text: str) -> str | None:
    """Gender dari kata ganti/gelar sumber. None bila tidak ada bukti atau campur."""
    value = str(text or "")
    male = bool(_MALE_SOURCE.search(value))
    female = bool(_FEMALE_SOURCE.search(value))
    if male and not female:
        return "male"
    if female and not male:
        return "female"
    return None

_HONORIF_ALT = "|".join(re.escape(token) for token in ADDRESS_TOKENS)


def _address_overrides(policy: dict | None) -> dict[str, str]:
    """Peta `address` dari editorial-policy.json (kunci: frasa sumber)."""
    if not isinstance(policy, dict):
        return {}
    value = policy.get("address")
    if not isinstance(value, dict):
        return {}
    return {str(k).strip(): str(v).strip() for k, v in value.items() if str(k).strip() and str(v).strip()}


def _rewrite(text: str, name: str, canonical: str) -> str:
    """Ganti semua bentuk panggilan untuk satu nama dengan bentuk kanonik."""
    pattern = re.compile(r"\b(" + _HONORIF_ALT + r"|" + re.escape(name) + r"-(?:san|sama|kun|chan))\b[ .-]*"
                         r"(" + re.escape(name) + r")\b", re.IGNORECASE)

    def replace(match):
        # Huruf besar/kecil mengikuti honorifik aslinya supaya lettering kapital
        # tidak berubah jadi campuran.
        word = canonical.upper() if match.group(1).isupper() else canonical
        return f"{word} {match.group(2)}"

    text = pattern.sub(replace, text)
    # bentuk "Name-san" tanpa kata lain
    text = re.sub(r"\b" + re.escape(name) + r"-(?:san|sama|kun|chan)\b",
                  f"{canonical} {name}", text, flags=re.IGNORECASE)
    return text


def _canonical_honorific(canonical: str, name: str) -> str:
    """`Pak Takeru` + nama `Takeru` -> `Pak` supaya tidak dobel."""
    if canonical.casefold().endswith(name.casefold()):
        trimmed = canonical[: -len(name)].strip(" .-")
        return trimmed or canonical
    return canonical


def normalize_address_terms(translation: str, source: str, policy: dict | None = None) -> str:
    """Samakan honorifik untuk satu nama mengikuti bentuk kanonik.

    Contoh: sumber `Mr. Takeru`, hasil `Mas Takeru` / `Tuan Takeru` /
    `Takeru-san` semuanya menjadi `Pak Takeru` (atau sesuai peta judul).
    Hanya berjalan kalau sumber memang memakai honorifik untuk nama itu.
    """
    if not translation or not source:
        return translation
    overrides = _address_overrides(policy)
    text = translation
    # Peta berbasis nama: {"Takeru": "Pak Takeru"} hasil pembelajaran otomatis
    # dari chapter sebelumnya (tanpa perlu tahu frasa sumbernya).
    if isinstance(policy, dict):
        for name, canonical in (policy.get("address_names") or {}).items():
            name, canonical = str(name).strip(), str(canonical).strip()
            if name and canonical:
                text = _rewrite(text, name, _canonical_honorific(canonical, name))
    for phrase, canonical in overrides.items():
        if phrase.casefold() not in source.casefold():
            continue
        name = phrase.split()[-1]
        text = _rewrite(text, name, _canonical_honorific(canonical, name))
    def _key(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", value.casefold())

    for match in re.finditer(r"\b(Mr\.?|Mister|Sir|Young Master|Miss|Mrs\.?)\s+([A-Z][A-Za-z'\-]+)", source):
        title = match.group(1).lower()
        # Gelar/kata sifat ("Mr. Guru", "Miss Muda") bukan nama diri; jangan
        # dipaksa jadi honorifik gender ke seluruh judul.
        from chapter_context import NON_NAME_TOKENS
        if match.group(2).casefold() in NON_NAME_TOKENS:
            continue
        # Lewati kalau sapaan+nama ini sudah diatur peta judul atau hasil belajar.
        learned = {_key(name) for name in (policy.get("address_names") or {})} if isinstance(policy, dict) else set()
        if _key(f"{match.group(1)} {match.group(2)}") in {_key(phrase) for phrase in overrides}:
            continue
        if _key(match.group(2)) in learned:
            continue
        canonical = GENERIC_ADDRESS.get(title) or GENERIC_ADDRESS.get(title.rstrip("."))
        if not canonical:
            continue
        text = _rewrite(text, match.group(2), canonical)
    return text


def enforce_established_address(text: str, established: list[str] | None) -> str:
    """Pakai sapaan yang sudah muncul di halaman sebelumnya.

    Konteks chapter menyimpan entri seperti "Pak Takeru"; kalau halaman ini
    menulis "Mas Takeru"/"Tuan Takeru", bentuk itu disamakan tanpa perlu peta
    per judul.
    """
    if not text or not established:
        return text
    for entry in established:
        parts = str(entry).strip().split()
        if len(parts) < 2:
            continue
        canonical, name = " ".join(parts[:-1]), parts[-1]
        text = _rewrite(text, name, canonical)
    return text
