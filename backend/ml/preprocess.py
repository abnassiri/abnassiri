"""Text preprocessing for SMS phishing detection."""

import re
import html

URL_PATTERN = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r'\s+')


def extract_urls(text: str) -> list[str]:
    return URL_PATTERN.findall(text)


def mask_urls(text: str) -> str:
    return URL_PATTERN.sub('URL_TOKEN', text)


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = mask_urls(text)
    text = text.lower()
    text = re.sub(r'[^\x00-\x7f]', ' ', text)
    text = WHITESPACE_PATTERN.sub(' ', text).strip()
    return text
