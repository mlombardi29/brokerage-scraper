"""
brokerage_scraper.py
--------------------
Scrapes real estate brokerage contact information from a given URL and
outputs a HubSpot-compatible CSV (contacts.csv).

Usage:
    python3 brokerage_scraper.py "https://example.com/team" [options]

Options:
    --js                  Use Playwright to render JavaScript before scraping.
                          Required for React/Vue/SPA pages and JS-powered search
                          directories (e.g. Coveo). Also handles click-based
                          pagination automatically when next_page_click is set
                          in selectors.json.
    --append              Append new contacts to the existing CSV instead of
                          overwriting it. Deduplicates by email and phone across
                          both the existing file and the new scrape.
    --config PATH         Path to a JSON file with site-specific CSS selectors
                          (default: selectors.json if present in current dir).
    --output PATH         Output CSV path (required — name it after the brokerage, e.g. cushman-wakefield.csv).
    --proxies PATH        Path to a text file with one proxy URL per line.
                          Proxies are rotated randomly per request.
    --log-level LEVEL     Logging verbosity: DEBUG, INFO, WARNING, ERROR
                          (default: INFO).

Core dependencies:
    pip install requests beautifulsoup4 lxml tenacity

Optional dependencies:
    pip install playwright          # only needed for --js flag
    playwright install chromium     # download browser binary

Extraction priority (per page):
    1. VCard links  — fetches .vcf / GetVCard endpoints for structured data
    2. JSON-LD      — parses <script type="application/ld+json"> Person objects
    3. Card-based   — locates agent cards via CSS selectors or class-name hints
    4. Page-wide    — last-resort email/phone regex scan across all page text

Selectors config (selectors.json) — all keys optional:
    {
      "example.com": {
        "card":            ".agent-card",       # CSS selector for each person card
        "name":            ".agent-name",       # name element within card
        "email":           ".agent-email",      # email element within card
        "phone":           ".agent-phone",      # phone element within card
        "title":           ".agent-title",      # job title element within card
        "vcard_link":      "a[href*='vcard']",  # VCard download link selector
        "wait_for":        ".results-list",     # wait for this selector before scraping (--js)
        "next_page_click": ".pager-next span"   # click this to advance pages (--js)
      }
    }

Proxy file (proxies.txt) — one URL per line:
    http://user:pass@proxy1.example.com:8080
    http://user:pass@proxy2.example.com:8080
"""

import sys
import re
import csv
import json
import logging
import random
import time
import unicodedata
import argparse
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


# ---------------------------------------------------------------------------
# Logging (improvement #8)
# ---------------------------------------------------------------------------

log = logging.getLogger("brokerage_scraper")


def configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        format="[%(levelname)s] %(message)s",
        level=level,
        stream=sys.stderr,
    )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CSV_COLUMNS = ["Email", "Email Source", "First Name", "Last Name", "Phone Number", "Job Title", "Company Name"]

# CSS class/id fragments that commonly indicate agent/broker cards
AGENT_CLASS_HINTS = [
    "agent", "broker", "realtor", "team-member", "staff", "person",
    "contact", "profile", "card", "member", "associate", "advisor",
]

# Titles/roles commonly found in real estate
RE_TITLES = re.compile(
    r"\b(broker|realtor|agent|associate|director|president|vice president|vp|"
    r"manager|owner|principal|partner|consultant|advisor|coordinator|"
    r"listing agent|buyer[''s]* agent|sales associate|property manager)\b",
    re.IGNORECASE,
)

# Phone: matches (123) 456-7890, 123-456-7890, +1 123 456 7890, etc.
RE_PHONE = re.compile(
    r"(\+?1[\s.\-]?)?(\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4})"
)

# Email
RE_EMAIL = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")

# Common name prefixes/suffixes to strip when splitting full names
NAME_PREFIXES = {"mr", "mrs", "ms", "dr", "prof", "rev"}
NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "phd", "esq", "crs", "gri", "abr"}

# Pagination: link text patterns that indicate a "next page" link
RE_NEXT_PAGE = re.compile(r"\bnext\b|»|›|→|>>", re.IGNORECASE)

# Rotate these User-Agents to reduce bot-detection fingerprinting (improvement #7)
USER_AGENTS = [
    ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
     "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
     "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"),
    ("Mozilla/5.0 (X11; Linux x86_64) "
     "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36"),
    ("Mozilla/5.0 (Macintosh; Intel Mac OS X 13_4) "
     "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.4 Safari/605.1.15"),
]


# ---------------------------------------------------------------------------
# Site-specific selector config (improvement #4)
# ---------------------------------------------------------------------------

def load_selector_config(path: str) -> dict:
    """
    Load a JSON file mapping domain strings to CSS selector overrides.
    Returns an empty dict if the file doesn't exist or can't be parsed.

    Expected format:
        {
          "example.com": {
            "card":  ".agent-card",
            "name":  ".agent-name",
            "email": ".agent-email",
            "phone": ".agent-phone",
            "title": ".agent-title"
          }
        }
    """
    try:
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
        log.debug("Loaded selector config from %s", path)
        return config
    except FileNotFoundError:
        log.debug("No selector config found at %s; using generic extraction.", path)
        return {}
    except (json.JSONDecodeError, OSError) as e:
        log.warning("Could not parse selector config %s: %s", path, e)
        return {}


def get_domain_selectors(config: dict, url: str) -> dict:
    """Return the selector overrides for the best-matching domain in config."""
    hostname = urlparse(url).hostname or ""
    # Try progressively shorter domain suffixes so "sub.example.com" matches "example.com"
    parts = hostname.split(".")
    for i in range(len(parts)):
        candidate = ".".join(parts[i:])
        if candidate in config:
            log.debug("Using site-specific selectors for domain: %s", candidate)
            return config[candidate]
    return {}


# ---------------------------------------------------------------------------
# Proxy support (improvement #7)
# ---------------------------------------------------------------------------

def load_proxies(path: str) -> list[str]:
    """Load proxy URLs from a newline-delimited text file."""
    try:
        with open(path, encoding="utf-8") as f:
            proxies = [line.strip() for line in f if line.strip()]
        log.info("Loaded %d proxy/proxies from %s", len(proxies), path)
        return proxies
    except FileNotFoundError:
        log.warning("Proxy file not found: %s", path)
        return []


def pick_proxy(proxies: list[str]) -> dict | None:
    """Return a random requests-compatible proxy dict, or None if list is empty."""
    if not proxies:
        return None
    url = random.choice(proxies)
    return {"http": url, "https": url}


# ---------------------------------------------------------------------------
# Fetching with retries (improvements #6 & #7)
# ---------------------------------------------------------------------------

@retry(
    retry=retry_if_exception_type((requests.Timeout, requests.ConnectionError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def _get_with_retry(url: str, proxies: dict | None) -> requests.Response:
    """Internal GET with tenacity retry on transient network errors."""
    headers = {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept-Language": "en-US,en;q=0.9",
    }
    log.debug("GET %s (proxy=%s)", url, proxies)
    response = requests.get(url, headers=headers, proxies=proxies, timeout=20)
    response.raise_for_status()
    return response


def fetch_html_requests(url: str, proxy_list: list[str]) -> str:
    """Fetch page HTML using requests + tenacity retries + proxy rotation."""
    proxy = pick_proxy(proxy_list)
    response = _get_with_retry(url, proxy)
    return response.text


def fetch_html_playwright(url: str, wait_for: str = "") -> str:
    """
    Fetch page HTML using Playwright (improvement #1).
    Waits for network idle, then optionally waits for a CSS selector to appear
    (useful for JS search pages that render results after idle fires).
    Requires: pip install playwright && playwright install chromium
    """
    try:
        from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout
    except ImportError:
        log.error(
            "Playwright is not installed. Run: pip install playwright && playwright install chromium"
        )
        sys.exit(1)

    log.info("Using Playwright to render JavaScript for %s", url)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(
            user_agent=random.choice(USER_AGENTS),
            extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
        )
        try:
            page.goto(url, wait_until="networkidle", timeout=30_000)
        except PWTimeout:
            log.warning("Playwright networkidle timeout; using whatever loaded so far.")

        # If a site-specific selector is given, wait for it to appear in the DOM
        # before grabbing HTML (handles search pages that load results lazily).
        if wait_for:
            try:
                log.debug("Waiting for selector '%s' to appear...", wait_for)
                page.wait_for_selector(wait_for, timeout=15_000)
                log.debug("Selector '%s' found.", wait_for)
            except PWTimeout:
                log.warning("Selector '%s' never appeared; proceeding anyway.", wait_for)

        html = page.content()
        browser.close()
    return html


def fetch_html(url: str, use_js: bool, proxy_list: list[str], wait_for: str = "") -> str:
    """Top-level fetch dispatcher: Playwright or requests."""
    if use_js:
        return fetch_html_playwright(url, wait_for=wait_for)
    return fetch_html_requests(url, proxy_list)


def parse_soup(html: str) -> BeautifulSoup:
    """Parse HTML; prefer lxml for speed, fall back to html.parser."""
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:
        return BeautifulSoup(html, "html.parser")


# ---------------------------------------------------------------------------
# Pagination (improvement #2)
# ---------------------------------------------------------------------------

def find_next_page_url(soup: BeautifulSoup, current_url: str) -> str | None:
    """
    Detect a 'next page' link in the soup and return its absolute URL,
    or None if no next page is found.
    Looks for <a> tags whose text or rel attribute indicates forward navigation.
    """
    for a in soup.find_all("a", href=True):
        text = clean_text(a.get_text())
        rel = " ".join(a.get("rel") or [])
        aria = a.get("aria-label", "")
        if (
            RE_NEXT_PAGE.search(text)
            or "next" in rel.lower()
            or RE_NEXT_PAGE.search(aria)
        ):
            href = a["href"].strip()
            # Skip anchor-only links
            if href and not href.startswith("#"):
                return urljoin(current_url, href)
    return None


def fetch_all_pages_playwright_click(
    start_url: str,
    wait_for: str,
    next_click_sel: str,
    delay: float = 1.5,
    max_pages: int = 100,
) -> list[BeautifulSoup]:
    """
    Playwright-based paginator for JS search pages that advance via button
    clicks rather than href links (e.g. Coveo-powered directories).

    Keeps one browser session open, clicks the next-page button after each
    page load, and collects HTML from every page until the button disappears
    or max_pages is reached.
    """
    try:
        from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout
    except ImportError:
        log.error("Playwright is not installed. Run: pip install playwright && playwright install chromium")
        sys.exit(1)

    soups = []
    log.info("Using Playwright click-based pagination (next: '%s')", next_click_sel)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(
            user_agent=random.choice(USER_AGENTS),
            extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
        )
        try:
            page.goto(start_url, wait_until="networkidle", timeout=30_000)
        except PWTimeout:
            log.warning("Playwright networkidle timeout on initial load.")

        # Dismiss cookie consent banners before interacting with the page.
        # Tries common OneTrust / generic accept button selectors.
        consent_selectors = [
            "#onetrust-accept-btn-handler",
            ".onetrust-accept-btn-handler",
            "button[id*='accept']",
            "button[class*='accept']",
            "button[aria-label*='Accept']",
            ".cookie-accept",
            "#cookie-accept",
        ]
        for cs in consent_selectors:
            btn = page.query_selector(cs)
            if btn and btn.is_visible():
                log.debug("Dismissing cookie consent via '%s'.", cs)
                btn.click()
                time.sleep(0.5)
                break
        else:
            # Fallback: force-remove the overlay via JS if no button matched
            page.evaluate("""
                const sdk = document.getElementById('onetrust-consent-sdk');
                if (sdk) sdk.remove();
                document.querySelectorAll('.onetrust-pc-dark-filter').forEach(e => e.remove());
            """)

        for page_num in range(1, max_pages + 1):
            # Wait for the results container to be populated
            if wait_for:
                try:
                    page.wait_for_selector(wait_for, timeout=15_000)
                except PWTimeout:
                    log.warning("Results selector '%s' not found on page %d.", wait_for, page_num)
                    break

            log.info("Collecting page %d of results...", page_num)
            soups.append(parse_soup(page.content()))

            # Check if a next-page button exists and is not disabled
            next_btn = page.query_selector(next_click_sel)
            if not next_btn:
                log.debug("Next-page button not found; pagination complete at page %d.", page_num)
                break

            # Some pagers hide the button but keep it in DOM — check visibility and enabled state
            if not next_btn.is_visible():
                log.debug("Next-page button hidden; pagination complete at page %d.", page_num)
                break

            if not next_btn.is_enabled():
                log.debug("Next-page button disabled; pagination complete at page %d.", page_num)
                break

            log.debug("Clicking next-page button for page %d → %d.", page_num, page_num + 1)
            next_btn.click()

            # Polite delay and let the new results render
            time.sleep(delay)

        browser.close()

    log.info("Click-based pagination collected %d page(s).", len(soups))
    return soups


def fetch_all_pages(
    start_url: str,
    use_js: bool,
    proxy_list: list[str],
    wait_for: str = "",
    next_page_click: str = "",
    delay: float = 1.5,
    max_pages: int = 100,
) -> list[BeautifulSoup]:
    """
    Fetch the start URL and all subsequent pages.

    If next_page_click is set (and use_js=True), uses Playwright click-based
    pagination for JS-rendered search pages.
    Otherwise follows href-based next-page links via requests.

    Returns a list of BeautifulSoup objects, one per page.
    """
    if use_js and next_page_click:
        return fetch_all_pages_playwright_click(
            start_url, wait_for=wait_for, next_click_sel=next_page_click,
            delay=delay, max_pages=max_pages,
        )

    soups = []
    url = start_url
    visited: set[str] = set()

    for page_num in range(1, max_pages + 1):
        if url in visited:
            log.debug("Already visited %s; stopping pagination.", url)
            break
        visited.add(url)

        log.info("Fetching page %d: %s", page_num, url)
        html = fetch_html(url, use_js, proxy_list, wait_for=wait_for)
        soup = parse_soup(html)
        soups.append(soup)

        next_url = find_next_page_url(soup, url)
        if not next_url:
            log.debug("No next-page link found; pagination complete.")
            break

        log.debug("Next page detected: %s", next_url)
        # Polite delay between paginated requests (improvement #6)
        if page_num < max_pages:
            log.debug("Sleeping %.1fs before next page request.", delay)
            time.sleep(delay)
        url = next_url

    return soups


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Normalize whitespace and remove invisible/control characters."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    return " ".join(text.split()).strip()


def slugify_name(name: str) -> str:
    """Normalise a name component for email construction (lowercase ASCII letters and hyphens only)."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z\-]", "", name.lower())


def split_full_name(full_name: str) -> tuple[str, str]:
    """
    Split a full name string into (first_name, last_name).
    Handles 'First Last', 'Last, First', and multi-word last names naively.
    Returns ('', '') for unrecognizable input.
    """
    full_name = clean_text(full_name).strip(".,;:")
    if not full_name:
        return "", ""

    # Handle "Last, First" format
    if "," in full_name:
        parts = [p.strip() for p in full_name.split(",", 1)]
        return parts[1], parts[0]

    tokens = full_name.split()
    while tokens and tokens[0].lower().rstrip(".") in NAME_PREFIXES:
        tokens.pop(0)
    while tokens and tokens[-1].lower().rstrip(".") in NAME_SUFFIXES:
        tokens.pop()

    if not tokens:
        return "", ""
    if len(tokens) == 1:
        return tokens[0], ""
    return tokens[0], " ".join(tokens[1:])


def extract_emails(soup_or_text) -> list[str]:
    """Extract all email addresses from a BeautifulSoup object or plain text."""
    if hasattr(soup_or_text, "get_text"):
        hrefs = [
            a.get("href", "")
            for a in soup_or_text.find_all("a", href=re.compile(r"^mailto:", re.I))
        ]
        mailto_emails = [h.split("mailto:")[-1].split("?")[0].strip() for h in hrefs]
        text_emails = RE_EMAIL.findall(soup_or_text.get_text(" "))
        return list(dict.fromkeys(mailto_emails + text_emails))
    return RE_EMAIL.findall(str(soup_or_text))


def extract_phones(soup_or_text) -> list[str]:
    """Extract all phone numbers from a BeautifulSoup object or plain text."""
    if hasattr(soup_or_text, "get_text"):
        hrefs = [
            a.get("href", "")
            for a in soup_or_text.find_all("a", href=re.compile(r"^tel:", re.I))
        ]
        tel_phones = [h.replace("tel:", "").strip() for h in hrefs]
        text_phones = [m[1] for m in RE_PHONE.findall(soup_or_text.get_text(" "))]
        return list(dict.fromkeys(tel_phones + text_phones))
    return [m[1] for m in RE_PHONE.findall(str(soup_or_text))]


def extract_title(container, title_selector: str = "") -> str:
    """
    Look for a job title within a card/container element.
    Uses a CSS selector override if provided, otherwise checks common class
    names then falls back to regex on text.
    """
    if title_selector:
        el = container.select_one(title_selector)
        if el:
            t = clean_text(el.get_text())
            if t and len(t) < 80:
                return t

    title_hints = ["title", "position", "role", "designation", "job", "specialty"]
    for hint in title_hints:
        el = container.find(class_=re.compile(hint, re.I))
        if el:
            t = clean_text(el.get_text())
            if t and len(t) < 80:
                return t

    for line in container.get_text("\n").splitlines():
        line = clean_text(line)
        if line and RE_TITLES.search(line) and len(line) < 80:
            return line
    return ""


def get_page_company_name(soup: BeautifulSoup) -> str:
    """
    Derive the brokerage/company name from the page.
    Tries OG tags, <title>, then common header selectors.
    """
    og = soup.find("meta", property="og:site_name")
    if og and og.get("content"):
        return clean_text(og["content"])

    title_tag = soup.find("title")
    if title_tag:
        raw = clean_text(title_tag.get_text())
        for sep in [" | ", " - ", " — ", " :: "]:
            if sep in raw:
                raw = raw.split(sep)[0]
        if raw:
            return raw

    for sel in ["#logo", ".logo", ".site-name", ".brand", "header h1", ".navbar-brand"]:
        el = soup.select_one(sel)
        if el:
            t = clean_text(el.get_text())
            if t:
                return t

    return ""


# ---------------------------------------------------------------------------
# JSON-LD structured data extraction (improvement #3)
# ---------------------------------------------------------------------------

def extract_contacts_from_jsonld(soup: BeautifulSoup, fallback_company: str) -> list[dict]:
    """
    Parse <script type="application/ld+json"> blocks and return contacts for
    any object with "@type": "Person". This is highly reliable when present.
    """
    contacts = []
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except (json.JSONDecodeError, TypeError):
            continue

        # Normalize: data may be a single object or a list
        items = data if isinstance(data, list) else [data]

        # Flatten @graph arrays if present
        flat = []
        for item in items:
            if isinstance(item, dict) and "@graph" in item:
                flat.extend(item["@graph"])
            else:
                flat.append(item)

        for item in flat:
            if not isinstance(item, dict):
                continue
            item_type = item.get("@type", "")
            # Accept "Person" and "RealEstateAgent" schema types
            if not re.search(r"\bPerson\b|\bRealEstateAgent\b", str(item_type), re.I):
                continue

            full_name = clean_text(item.get("name", ""))
            first, last = split_full_name(full_name)

            # Email may be a string or list
            raw_email = item.get("email", "")
            if isinstance(raw_email, list):
                raw_email = raw_email[0] if raw_email else ""
            email = RE_EMAIL.search(str(raw_email))
            email = email.group(0) if email else ""

            # Telephone may be a string or list
            raw_phone = item.get("telephone", "")
            if isinstance(raw_phone, list):
                raw_phone = raw_phone[0] if raw_phone else ""
            phone = clean_text(str(raw_phone))

            title = clean_text(item.get("jobTitle", ""))
            company = clean_text(
                item.get("worksFor", {}).get("name", "") if isinstance(item.get("worksFor"), dict) else ""
            ) or fallback_company

            if first or email or phone:
                contacts.append({
                    "Email": email,
                    "First Name": first,
                    "Last Name": last,
                    "Phone Number": phone,
                    "Job Title": title,
                    "Company Name": company,
                })
                log.debug("JSON-LD contact: %s %s <%s>", first, last, email)

    return contacts


# ---------------------------------------------------------------------------
# VCard extraction (for sites that expose .vcf / GetVCard links)
# ---------------------------------------------------------------------------

def parse_vcard(text: str) -> dict:
    """
    Parse a VCard 3.0/4.0 text block into a contact dict.
    Handles N (name), FN, EMAIL, TEL, TITLE, ORG fields.
    """
    contact: dict = {k: "" for k in CSV_COLUMNS}
    for line in text.splitlines():
        line = line.strip()
        # Strip property parameters (e.g. "TEL;WORK;VOICE:" → "TEL:")
        key_raw, _, value = line.partition(":")
        key = key_raw.split(";")[0].upper()
        value = value.strip()
        if not value:
            continue

        if key == "N":
            # VCard N field: Last;First;Middle;Prefix;Suffix
            parts = [p.strip() for p in value.split(";")]
            contact["Last Name"] = parts[0] if len(parts) > 0 else ""
            contact["First Name"] = parts[1] if len(parts) > 1 else ""
        elif key == "FN" and not (contact["First Name"] or contact["Last Name"]):
            # Fall back to FN (full name) only if N wasn't parsed
            first, last = split_full_name(value)
            contact["First Name"] = first
            contact["Last Name"] = last
        elif key == "EMAIL":
            if not contact["Email"]:
                m = RE_EMAIL.search(value)
                contact["Email"] = m.group(0) if m else ""
        elif key == "TEL":
            if not contact["Phone Number"]:
                contact["Phone Number"] = value
        elif key == "TITLE":
            if not contact["Job Title"]:
                contact["Job Title"] = value
        elif key == "ORG":
            if not contact["Company Name"]:
                contact["Company Name"] = value.replace(";", " ").strip()

    return contact


def extract_contacts_from_vcards(
    soup: BeautifulSoup, base_url: str, proxy_list: list[str], vcard_selector: str = ""
) -> list[dict]:
    """
    Find VCard download links in the page, fetch each one, and parse it.
    Matches hrefs containing 'GetVCard' or ending in '.vcf', or a custom selector.
    Returns a list of contact dicts, or [] if no VCard links are found.
    """
    selector = vcard_selector or "a[href]"
    links = soup.select(selector) if vcard_selector else soup.find_all("a", href=True)

    vcard_urls = []
    for a in links:
        href = a.get("href", "").strip()
        if "GetVCard" in href or href.lower().endswith(".vcf"):
            vcard_urls.append(urljoin(base_url, href))

    if not vcard_urls:
        return []

    log.info("Found %d VCard link(s); fetching each for contact details.", len(vcard_urls))
    contacts = []
    for vc_url in vcard_urls:
        try:
            proxy = pick_proxy(proxy_list)
            resp = _get_with_retry(vc_url, proxy)
            contact = parse_vcard(resp.text)
            if contact["First Name"] or contact["Email"]:
                contacts.append(contact)
                log.debug("VCard contact: %s %s <%s>", contact["First Name"], contact["Last Name"], contact["Email"])
        except Exception as e:
            log.warning("Failed to fetch VCard %s: %s", vc_url, e)

    return contacts


# ---------------------------------------------------------------------------
# Card detection
# ---------------------------------------------------------------------------

def find_agent_cards(soup: BeautifulSoup, card_selector: str = "") -> list:
    """
    Attempt to locate individual agent/contact card elements.

    If card_selector (from site-specific config) is provided, use it directly.
    Otherwise, try (in order of confidence):
      1. Elements whose class/id contains known agent keywords.
      2. Schema.org Person markup.
      3. Repeated sibling structure heuristic.
    """
    # Site-specific override (improvement #4)
    if card_selector:
        cards = soup.select(card_selector)
        if cards:
            log.debug("Site-specific selector '%s' matched %d card(s).", card_selector, len(cards))
            return cards
        log.warning("Site-specific card selector '%s' matched nothing; falling back.", card_selector)

    # Strategy 1: class/id keyword matching
    def has_agent_class(tag):
        classes = " ".join(tag.get("class", [])).lower()
        tag_id = (tag.get("id") or "").lower()
        return any(hint in classes or hint in tag_id for hint in AGENT_CLASS_HINTS)

    candidates = soup.find_all(has_agent_class)
    if candidates:
        return candidates

    # Strategy 2: Schema.org Person
    schema_cards = soup.find_all(attrs={"itemtype": re.compile(r"schema\.org/Person", re.I)})
    if schema_cards:
        return schema_cards

    # Strategy 3: sibling heuristic — largest group of same-tag siblings each
    # containing at least one email or phone
    def siblings_with_contacts(tag_name):
        groups = []
        for parent in soup.find_all(True):
            children = [c for c in parent.children if getattr(c, "name", None) == tag_name]
            if len(children) >= 2:
                with_contact = [c for c in children if extract_emails(c) or extract_phones(c)]
                if len(with_contact) >= 2:
                    groups.append(with_contact)
        return max(groups, key=len) if groups else []

    for tag in ("li", "div", "article", "section"):
        found = siblings_with_contacts(tag)
        if found:
            return found

    return []


# ---------------------------------------------------------------------------
# Contact extraction
# ---------------------------------------------------------------------------

def extract_contacts_from_cards(
    cards: list,
    fallback_company: str,
    selectors: dict,
) -> list[dict]:
    """
    Given a list of card elements, extract one contact dict per card.
    Uses site-specific CSS selectors where provided.
    """
    contacts = []
    for card in cards:
        # Use override selectors if available (improvement #4)
        emails = (
            [clean_text(card.select_one(selectors["email"]).get_text())]
            if selectors.get("email") and card.select_one(selectors["email"])
            else extract_emails(card)
        )
        phones = (
            [clean_text(card.select_one(selectors["phone"]).get_text())]
            if selectors.get("phone") and card.select_one(selectors["phone"])
            else extract_phones(card)
        )
        title = extract_title(card, selectors.get("title", ""))

        # Name: try override selector, then class hints, then headings
        name = ""
        if selectors.get("name"):
            el = card.select_one(selectors["name"])
            if el:
                # If the matched element is a container with headings, use the last
                # heading (the actual name) rather than all concatenated text.
                headings = el.find_all(re.compile(r"^h[1-6]$"))
                if headings:
                    name = clean_text(headings[-1].get_text())
                else:
                    name = clean_text(el.get_text())

        if not name:
            for name_hint in ["name", "agent-name", "broker-name", "person-name",
                               "full-name", "member-name", "staff-name"]:
                el = card.find(class_=re.compile(name_hint, re.I))
                if el:
                    # If the matched element is a container with multiple headings
                    # (e.g. <h5>Job Title</h5><h4>Full Name</h4>), use only the
                    # last heading to avoid prepending title text onto the name.
                    headings = el.find_all(re.compile(r"^h[1-6]$"))
                    if headings:
                        name = clean_text(headings[-1].get_text())
                    else:
                        name = clean_text(el.get_text())
                    if name:
                        break

        if not name:
            for htag in ["h1", "h2", "h3", "h4", "h5"]:
                el = card.find(htag)
                if el:
                    candidate = clean_text(el.get_text())
                    if candidate and " " in candidate and len(candidate) < 60:
                        name = candidate
                        break

        first, last = split_full_name(name)
        contacts.append({
            "Email": emails[0] if emails else "",
            "First Name": first,
            "Last Name": last,
            "Phone Number": phones[0] if phones else "",
            "Job Title": title,
            "Company Name": fallback_company,
        })

    return contacts


def extract_contacts_from_soup(
    soup: BeautifulSoup, selectors: dict, base_url: str = "", proxy_list: list[str] = []
) -> list[dict]:
    """
    Extract contacts from a single parsed page.
    Priority order:
      1. VCard links (most reliable when present — full name/email/phone/title)
      2. JSON-LD structured data
      3. Card-based HTML extraction
      4. Page-wide email/phone fallback
    """
    company = get_page_company_name(soup)

    # VCard links (e.g. Cushman & Wakefield GetVCard endpoints)
    if base_url:
        vcard_contacts = extract_contacts_from_vcards(
            soup, base_url, proxy_list, selectors.get("vcard_link", "")
        )
        if vcard_contacts:
            # Fill company name if VCard didn't provide one
            for c in vcard_contacts:
                if not c["Company Name"]:
                    c["Company Name"] = company
            log.info("Extracted %d contact(s) via VCard links.", len(vcard_contacts))
            return vcard_contacts

    # Attempt JSON-LD extraction (improvement #3)
    jsonld_contacts = extract_contacts_from_jsonld(soup, company)
    if jsonld_contacts:
        log.info("Extracted %d contact(s) via JSON-LD.", len(jsonld_contacts))
        return jsonld_contacts

    # Card-based extraction
    cards = find_agent_cards(soup, selectors.get("card", ""))
    if cards:
        contacts = extract_contacts_from_cards(cards, company, selectors)
        contacts = [c for c in contacts if any(c[k] for k in ["Email", "Phone Number", "First Name"])]
        if contacts:
            log.info("Extracted %d contact(s) from %d card(s).", len(contacts), len(cards))
            return contacts

    # Page-wide fallback
    log.warning("No agent cards detected; falling back to page-wide contact scan.")
    emails = extract_emails(soup)
    phones = extract_phones(soup)
    contacts = []
    for i, email in enumerate(emails):
        contacts.append({
            "Email": email,
            "First Name": "",
            "Last Name": "",
            "Phone Number": phones[i] if i < len(phones) else "",
            "Job Title": "",
            "Company Name": company,
        })
    if not contacts:
        for phone in phones:
            contacts.append({
                "Email": "",
                "First Name": "",
                "Last Name": "",
                "Phone Number": phone,
                "Job Title": "",
                "Company Name": company,
            })
    return contacts


# ---------------------------------------------------------------------------
# Deduplication (improvement #5)
# ---------------------------------------------------------------------------

def deduplicate_contacts(contacts: list[dict]) -> list[dict]:
    """
    Remove duplicate contacts.
    Two contacts are considered duplicates if they share the same non-empty
    email OR the same non-empty phone number.
    The first occurrence is kept.
    """
    seen_emails: set[str] = set()
    seen_phones: set[str] = set()
    unique = []
    for c in contacts:
        email = c["Email"].lower().strip()
        phone = re.sub(r"\D", "", c["Phone Number"])  # digits only for comparison

        is_dup = (
            (email and email in seen_emails)
            or (phone and phone in seen_phones)
        )
        if is_dup:
            log.debug("Duplicate contact skipped: %s %s", c["First Name"], c["Last Name"])
            continue

        if email:
            seen_emails.add(email)
        if phone:
            seen_phones.add(phone)
        unique.append(c)

    removed = len(contacts) - len(unique)
    if removed:
        log.info("Removed %d duplicate contact(s).", removed)
    return unique


# ---------------------------------------------------------------------------
# Email pattern inference (for sites that hide contact emails behind forms)
# ---------------------------------------------------------------------------

_GENERIC_EMAIL_RE = re.compile(
    r"^(info|contact|admin|support|noreply|no-reply|hello|office|reception|"
    r"realestate|enquir|inquiry|enquiry|mail|webmaster|marketing|media|pr|"
    r"careers|jobs|legal|privacy|security)@",
    re.IGNORECASE,
)

_EMAIL_PATTERNS: list[tuple[str, object]] = [
    ("first.last",  lambda f, l: f"{f}.{l}"),
    ("f.last",      lambda f, l: f"{f[0]}.{l}" if f else ""),
    ("flast",       lambda f, l: f"{f[0]}{l}" if f else ""),
    ("firstlast",   lambda f, l: f"{f}{l}"),
    ("first_last",  lambda f, l: f"{f}_{l}"),
    ("last.first",  lambda f, l: f"{l}.{f}"),
    ("first",       lambda f, l: f"{f}"),
]


def infer_email_pattern(
    hostname: str,
    contacts: list[dict],
    proxy_list: list[str],
) -> tuple | None:
    """
    Scan common pages on the brokerage domain for exposed email addresses,
    determine the local-part pattern (e.g. first.last), and return
    (pattern_label, email_domain, pattern_fn) or None if inconclusive.
    """
    log.info("Scanning %s for email address pattern...", hostname)
    sample_emails: list[str] = []

    for path in ["/contact", "/about", "/our-team", "/team", "/staff",
                 "/about-us", "/contact-us", "/"]:
        try:
            html = fetch_html_requests(f"https://{hostname}{path}", proxy_list)
            found = RE_EMAIL.findall(html)
            real = [e for e in found if not _GENERIC_EMAIL_RE.match(e)]
            sample_emails.extend(real)
            log.debug("Found %d real email(s) on %s%s", len(real), hostname, path)
            if len(sample_emails) >= 5:
                break
        except Exception as exc:
            log.debug("Could not fetch %s%s: %s", hostname, path, exc)

    if not sample_emails:
        log.warning("No exposed emails found on %s — cannot infer pattern.", hostname)
        return None

    # Determine the most common email domain across samples
    from collections import Counter
    email_doms = [e.split("@")[1].lower() for e in sample_emails if "@" in e]
    if not email_doms:
        return None
    email_domain = Counter(email_doms).most_common(1)[0][0]
    local_parts = {
        e.split("@")[0].lower()
        for e in sample_emails
        if "@" in e and e.split("@")[1].lower() == email_domain
    }
    log.debug("Sample local parts from %s: %s", email_domain, list(local_parts)[:6])

    # Score each pattern by matching against contact names we already have
    best_label, best_fn, best_score = None, None, 0
    for label, fn in _EMAIL_PATTERNS:
        score = 0
        for c in contacts[:30]:
            f = slugify_name(c.get("First Name", ""))
            l = slugify_name(c.get("Last Name", ""))
            if not f or not l:
                continue
            try:
                guess = fn(f, l)
            except (IndexError, TypeError):
                continue
            if guess in local_parts:
                score += 1
        if score > best_score:
            best_score, best_label, best_fn = score, label, fn

    # If no contact-name match, infer from the shape of local parts themselves
    if best_score == 0:
        dot_parts = [lp for lp in local_parts if "." in lp and len(lp.split(".")) == 2]
        underscore_parts = [lp for lp in local_parts if "_" in lp]
        avg_len = sum(len(lp) for lp in local_parts) / len(local_parts) if local_parts else 0
        if dot_parts:
            best_label, best_fn = "first.last", lambda f, l: f"{f}.{l}"
        elif underscore_parts:
            best_label, best_fn = "first_last", lambda f, l: f"{f}_{l}"
        elif avg_len < 9:
            best_label, best_fn = "flast", lambda f, l: f"{f[0]}{l}" if f else ""
        else:
            best_label, best_fn = "firstlast", lambda f, l: f"{f}{l}"

    if best_fn is None:
        return None

    # Confidence: fraction of checked contacts whose name matched a real scraped email
    checked = min(len(contacts), 30)
    confidence = (best_score / checked * 100) if checked > 0 and best_score > 0 else 0

    log.info(
        "Inferred email pattern: %s@%s (name-match confidence: %.0f%%)",
        best_label, email_domain, confidence,
    )
    return best_label, email_domain, best_fn, confidence


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def load_existing_contacts(path: str) -> list[dict]:
    """Read existing contacts from a CSV, returning [] if the file doesn't exist."""
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def write_csv(contacts: list[dict], path: str, append: bool = False) -> None:
    """
    Write contacts to a UTF-8 CSV file with HubSpot-compatible headers.
    When append=True, existing rows are read first, new contacts are merged
    (deduped by email/phone), and the full set is written back out.
    """
    if append:
        existing = load_existing_contacts(path)
        contacts = deduplicate_contacts(existing + contacts)
        log.info("Appending: %d existing + new contacts → %d unique total.", len(existing), len(contacts))

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(contacts)
    log.info("Wrote %d contact(s) to %s", len(contacts), path)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape real estate brokerage contacts into a HubSpot CSV.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("url", help="URL of the team/agents page to scrape.")
    parser.add_argument(
        "--js",
        action="store_true",
        help="Use Playwright to render JavaScript before scraping.",
    )
    parser.add_argument(
        "--config",
        default="selectors.json",
        metavar="PATH",
        help="Path to site-specific CSS selector config JSON (default: selectors.json).",
    )
    parser.add_argument(
        "--proxies",
        default="",
        metavar="PATH",
        help="Path to a text file of proxy URLs, one per line.",
    )
    parser.add_argument(
        "--output",
        required=True,
        metavar="PATH",
        help="Output CSV file path (e.g. cushman-wakefield.csv). Required.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append new contacts to an existing CSV instead of overwriting it.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    # Load optional config and proxies
    selector_config = load_selector_config(args.config)
    domain_selectors = get_domain_selectors(selector_config, args.url)
    proxy_list = load_proxies(args.proxies) if args.proxies else []

    wait_for = domain_selectors.get("wait_for", "")
    next_page_click = domain_selectors.get("next_page_click", "")

    # Fetch all pages (handles pagination automatically)
    try:
        soups = fetch_all_pages(
            args.url, use_js=args.js, proxy_list=proxy_list,
            wait_for=wait_for, next_page_click=next_page_click,
        )
    except requests.RequestException as e:
        log.error("Failed to fetch URL: %s", e)
        sys.exit(1)

    # Extract contacts from every page and aggregate
    all_contacts: list[dict] = []
    for soup in soups:
        page_contacts = extract_contacts_from_soup(
            soup, domain_selectors, base_url=args.url, proxy_list=proxy_list
        )
        all_contacts.extend(page_contacts)

    # Deduplicate across pages
    all_contacts = deduplicate_contacts(all_contacts)

    if not all_contacts:
        log.warning("No contacts found on this page.")
    else:
        log.info("Total unique contact(s) found: %d", len(all_contacts))

    # Mark scraped emails and infer missing ones if coverage is low
    for c in all_contacts:
        c["Email Source"] = "scraped" if c.get("Email") else ""

    if all_contacts:
        emails_present = sum(1 for c in all_contacts if c.get("Email"))
        coverage = emails_present / len(all_contacts)
        if coverage < 0.25:
            log.info(
                "Email coverage is %.0f%% — attempting to infer pattern from domain.",
                coverage * 100,
            )
            hostname = urlparse(args.url).hostname or ""
            result = infer_email_pattern(hostname, all_contacts, proxy_list)
            if result:
                pat_label, email_domain, pat_fn, confidence = result

                # If confidence is below 90%, warn and ask for confirmation
                # before writing potentially invalid inferred emails to CSV.
                if confidence < 90:
                    sample_contact = next(
                        (c for c in all_contacts if not c.get("Email")
                         and slugify_name(c.get("First Name", ""))
                         and slugify_name(c.get("Last Name", ""))),
                        None,
                    )
                    sample_email = ""
                    if sample_contact:
                        try:
                            sf = slugify_name(sample_contact.get("First Name", ""))
                            sl = slugify_name(sample_contact.get("Last Name", ""))
                            sample_email = f"{pat_fn(sf, sl)}@{email_domain}"
                        except (IndexError, TypeError):
                            pass

                    print(
                        f"\n⚠️  LOW CONFIDENCE: Email pattern '{pat_label}@{email_domain}' "
                        f"matched only {confidence:.0f}% of sampled contacts (threshold: 90%).\n"
                        f"   Sample inferred address: {sample_email or 'n/a'}\n"
                        f"   Before sending to the full list, send ONE test email to the sample "
                        f"address above and confirm it does not bounce.\n"
                    )
                    confirm = input("   Proceed and write inferred emails to CSV anyway? [y/N] ").strip().lower()
                    if confirm != "y":
                        log.info("Skipping email inference at user request.")
                        result = None

                if result:
                    filled = 0
                    for c in all_contacts:
                        if not c.get("Email"):
                            f = slugify_name(c.get("First Name", ""))
                            l = slugify_name(c.get("Last Name", ""))
                            if f and l:
                                try:
                                    c["Email"] = f"{pat_fn(f, l)}@{email_domain}"
                                    c["Email Source"] = "inferred"
                                    filled += 1
                                except (IndexError, TypeError):
                                    pass
                    log.info(
                        "Filled %d inferred email(s) using pattern '%s@%s'.",
                        filled, pat_label, email_domain,
                    )

    write_csv(all_contacts, args.output, append=args.append)


if __name__ == "__main__":
    main()
