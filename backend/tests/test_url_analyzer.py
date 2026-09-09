"""Tests for the URL heuristic analyzer."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from app.services.url_analyzer import analyze_url, analyze_all_urls, extract_urls


class TestExtractUrls:
    def test_http(self):
        assert "http://example.com/page" in extract_urls("Click: http://example.com/page")

    def test_https(self):
        assert "https://secure.example.com" in extract_urls("Go https://secure.example.com")

    def test_multiple(self):
        assert len(extract_urls("http://a.com and https://b.org")) == 2

    def test_none(self):
        assert extract_urls("No links here.") == []


class TestAnalyzeUrl:
    def test_suspicious_tld(self):
        r = analyze_url("http://login.bank-secure.tk/verify")
        assert r.score > 30
        assert "suspicious_tld" in r.flags

    def test_brand_impersonation(self):
        r = analyze_url("http://paypal-secure.xyz/login")
        assert "brand_impersonation" in r.flags
        assert r.score > 50

    def test_url_shortener(self):
        r = analyze_url("http://bit.ly/3xAbc12")
        assert "url_shortener" in r.flags

    def test_at_symbol(self):
        r = analyze_url("http://google.com@evil.com/phish")
        assert "at_symbol_in_url" in r.flags
        assert r.score >= 50

    def test_ip_hostname(self):
        r = analyze_url("http://192.168.1.1/login")
        assert "ip_as_hostname" in r.flags

    def test_no_https(self):
        r = analyze_url("http://example.com/page")
        assert "no_https" in r.flags

    def test_safe_url(self):
        r = analyze_url("https://www.google.com/search?q=weather")
        assert r.score < 30

    def test_score_capped(self):
        r = analyze_url("http://paypal.bank.verify.tk/login?token=123456@evil.xyz")
        assert r.score <= 100

    def test_long_url(self):
        r = analyze_url("http://example.com/" + "a" * 90)
        assert "long_url" in r.flags

    def test_excessive_subdomains(self):
        r = analyze_url("http://a.b.c.d.example.com/page")
        assert "excessive_subdomains" in r.flags


class TestAnalyzeAllUrls:
    def test_multiple_urls(self):
        results = analyze_all_urls("Visit http://paypal.tk/login or https://google.com")
        assert len(results) == 2
        scores = {r.url: r.score for r in results}
        assert scores["http://paypal.tk/login"] > scores["https://google.com"]

    def test_empty(self):
        assert analyze_all_urls("No URLs here.") == []
