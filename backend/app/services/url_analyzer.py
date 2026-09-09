"""URL risk analyzer using heuristic rules. Fully offline — no external API calls."""

import re
import ipaddress
from dataclasses import dataclass, field
from urllib.parse import urlparse

import tldextract


SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "link", "work",
    "pw", "cc", "su", "online", "site", "tech", "loan", "win", "racing",
    "download", "stream", "gdn", "science",
}

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "ow.ly", "goo.gl", "short.io",
    "buff.ly", "ift.tt", "tiny.cc", "url4.eu", "is.gd", "snipurl.com",
    "shorte.st", "kl.am", "wp.me", "dlvr.it", "trib.al",
}

BRAND_KEYWORDS = {
    "paypal", "apple", "amazon", "google", "facebook", "microsoft",
    "netflix", "instagram", "whatsapp", "twitter", "linkedin", "ebay",
    "bank", "secure", "login", "verify", "account", "update", "confirm",
    "credit", "debit", "wallet", "ccp", "barid", "wafacash", "attijari",
    "maroc", "telecom", "inwi", "orange",
}

URL_REGEX = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)


@dataclass
class URLResult:
    url: str
    score: float
    flags: list[str] = field(default_factory=list)


def extract_urls(text: str) -> list[str]:
    return URL_REGEX.findall(text)


def _normalize_url(url: str) -> str:
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url


def analyze_url(url: str) -> URLResult:
    raw_url = url
    url = _normalize_url(url)
    score = 0.0
    flags: list[str] = []

    try:
        parsed = urlparse(url)
        extracted = tldextract.extract(url)
    except Exception:
        return URLResult(url=raw_url, score=50.0, flags=["parse_error"])

    hostname = parsed.hostname or ""
    tld = extracted.suffix.lower() if extracted.suffix else ""
    domain = extracted.domain.lower() if extracted.domain else ""
    subdomain = extracted.subdomain.lower() if extracted.subdomain else ""

    top_tld = tld.split(".")[-1] if tld else ""
    if top_tld in SUSPICIOUS_TLDS:
        score += 25
        flags.append("suspicious_tld")

    bare_domain = f"{domain}.{tld}".lower()
    if bare_domain in URL_SHORTENERS:
        score += 30
        flags.append("url_shortener")

    subdomain_parts = [p for p in subdomain.split(".") if p]
    if len(subdomain_parts) > 2:
        score += 20
        flags.append("excessive_subdomains")

    try:
        hostname.encode("ascii")
    except UnicodeEncodeError:
        score += 35
        flags.append("homograph_attack")

    full_domain_for_brand = (subdomain + " " + domain).lower()
    matched_brands = [b for b in BRAND_KEYWORDS if b in full_domain_for_brand]
    if matched_brands:
        legitimate_domains = {f"{b}.com" for b in matched_brands} | {f"{b}.net" for b in matched_brands}
        if bare_domain not in legitimate_domains:
            score += 40
            flags.append("brand_impersonation")

    try:
        ipaddress.ip_address(hostname)
        score += 30
        flags.append("ip_as_hostname")
    except ValueError:
        pass

    if parsed.scheme == "http":
        score += 10
        flags.append("no_https")

    if "@" in (parsed.netloc or ""):
        score += 50
        flags.append("at_symbol_in_url")

    if len(raw_url) > 100:
        score += 10
        flags.append("long_url")

    if re.search(r'\d{6,}', parsed.path or ""):
        score += 10
        flags.append("numeric_token_in_path")

    return URLResult(url=raw_url, score=min(score, 100.0), flags=flags)


def analyze_all_urls(text: str) -> list[URLResult]:
    return [analyze_url(u) for u in extract_urls(text)]
