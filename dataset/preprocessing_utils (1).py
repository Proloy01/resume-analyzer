
import re, contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

STOP_WORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

SECTION_KEYWORDS = {
    "skills"    : re.compile(r"(?i)^(technical\s+skills?|skills?|core\s+competencies|proficiencies|technologies)\s*:?\s*$"),
    "experience": re.compile(r"(?i)^(work\s+experience|professional\s+experience|experience|employment)\s*:?\s*$"),
    "education" : re.compile(r"(?i)^(education|academic|qualifications?|degrees?)\s*:?\s*$"),
    "summary"   : re.compile(r"(?i)^(summary|objective|profile|about\s+me|career\s+objective)\s*:?\s*$"),
}

ANY_HEADER = re.compile(
    r"(?i)^(skills?|experience|education|summary|objective|project|certification|"
    r"award|achievement|publication|reference|language|interest|profile|work|professional|"
    r"technical|qualification|employment|academic)\b"
)


def clean_text(text: str, remove_stops: bool = True) -> str:
    """Full cleaning pipeline — single source of truth."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = contractions.fix(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = text.lower()
    tokens = text.split()
    if remove_stops:
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def extract_section(text: str, section_key: str) -> str:
    """Line-by-line section extractor."""
    if not isinstance(text, str):
        return ""
    header_re = SECTION_KEYWORDS.get(section_key)
    if not header_re:
        return ""
    lines, inside, collected = text.split("\n"), False, []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if header_re.match(stripped):
            inside = True
            continue
        if inside:
            if ANY_HEADER.match(stripped) and len(stripped) < 60:
                break
            collected.append(stripped)
    return " ".join(collected).strip()
