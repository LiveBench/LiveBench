"""web_search and scrape_url_content: search through a pluggable provider API, fetch page text
through the sandbox's own scrapeUrls endpoint. No auxiliary model is involved on either path, so
the benchmarked model is the only model in the run.

Provider is chosen by LIVEBENCH_SEARCH_PROVIDER (brave | serpapi | serper | exa | keenable | fixture; default brave) and
keyed by BRAVE_API_KEY / SERPAPI_API_KEY / SERPER_API_KEY / EXA_API_KEY / KEENABLE_API_KEY. `fixture` needs no key: it answers from the
JSON file named by LIVEBENCH_SEARCH_FIXTURE, for offline tests and frozen-corpus runs.

Every URL the model was shown is logged in ctx (search_log, scrape_log), so a grader can tell a cited source the
model actually saw from one it made up.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
from dataclasses import dataclass

import requests

from livebench.harness.tools.base import (
    Tool,
    ToolEnvironmentFault,
    ToolParam,
    ToolResult,
    truncate_text,
)

SEARCH_TIMEOUT = 20
SCRAPE_TIMEOUT = 90
PAGE_TOKEN_CAP = 2_000        # per fetched page
TOTAL_TOKEN_CAP = 12_000      # all pages of one search
SCRAPE_TOKEN_CAP = 6_000      # per page for scrape_url_content
CITE_NOTE = ('\nWeb search complete. Please cite the relevant results with their URLs while referencing information from them. '
             'To cite sources, use direct markdown links. e.g., [source_name](www.source_url.com).\n\n')


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str
    page: str | None = None      # the page text, when the provider has it (a frozen corpus); else it is fetched


class SearchProvider:
    name = ''

    def __init__(self, api_key: str):
        self.api_key = api_key

    def search(self, query: str, num_results: int, fresh: bool) -> list[SearchHit]:
        raise NotImplementedError


class BraveProvider(SearchProvider):
    name = 'brave'

    def search(self, query, num_results, fresh):
        params = {'q': query, 'count': num_results}
        if fresh:
            params['freshness'] = 'py'
        r = requests.get('https://api.search.brave.com/res/v1/web/search', params=params, timeout=SEARCH_TIMEOUT,
                         headers={'Accept': 'application/json', 'x-subscription-token': self.api_key})
        r.raise_for_status()
        hits = []
        for item in (r.json().get('web') or {}).get('results') or []:
            hits.append(SearchHit(item.get('title') or '', item.get('url') or '', item.get('description') or ''))
        return hits


class SerperProvider(SearchProvider):
    name = 'serper'

    def search(self, query, num_results, fresh):
        body = {'q': query, 'num': num_results}
        if fresh:
            body['tbs'] = 'qdr:y'
        r = requests.post('https://google.serper.dev/search', json=body, timeout=SEARCH_TIMEOUT,
                          headers={'X-API-KEY': self.api_key, 'Content-Type': 'application/json'})
        r.raise_for_status()
        return [SearchHit(i.get('title') or '', i.get('link') or '', i.get('snippet') or '') for i in r.json().get('organic') or []]


class SerpApiProvider(SearchProvider):
    """serpapi.com, Google results via the google_light engine."""
    name = 'serpapi'

    def search(self, query, num_results, fresh):
        params = {'engine': 'google_light', 'q': query, 'num': num_results, 'api_key': self.api_key}
        if fresh:
            params['tbs'] = 'qdr:y'
        r = requests.get('https://serpapi.com/search', params=params, timeout=SEARCH_TIMEOUT)
        r.raise_for_status()
        return [SearchHit(i.get('title') or '', i.get('link') or '', i.get('snippet') or '') for i in r.json().get('organic_results') or []]


class ExaProvider(SearchProvider):
    name = 'exa'

    def search(self, query, num_results, fresh):
        body = {'query': query, 'numResults': num_results, 'type': 'auto', 'contents': {'highlights': {'maxCharacters': 500}}}
        if fresh:
            body['startPublishedDate'] = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=365)).strftime('%Y-%m-%dT00:00:00Z')
        r = requests.post('https://api.exa.ai/search', json=body, timeout=SEARCH_TIMEOUT,
                          headers={'x-api-key': self.api_key, 'Content-Type': 'application/json'})
        r.raise_for_status()
        hits = []
        for i in r.json().get('results') or []:
            snippet = ' '.join(i.get('highlights') or [])[:500] or (i.get('text') or '')[:500]
            hits.append(SearchHit(i.get('title') or '', i.get('url') or '', snippet))
        return hits


class KeenableProvider(SearchProvider):
    name = 'keenable'

    def search(self, query, num_results, fresh):
        # cards.keenable.ai URLs expire after a day, so they are left out of a scored run
        body = {'query': query, 'max_results': num_results, 'disable_cards': True}
        if fresh:
            body['published_after'] = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=365)).strftime('%Y-%m-%d')
        r = requests.post('https://api.keenable.ai/v1/search', json=body, timeout=SEARCH_TIMEOUT,
                          headers={'X-API-Key': self.api_key, 'Content-Type': 'application/json',
                                   'X-Keenable-Title': 'LiveBench'})
        r.raise_for_status()
        return [SearchHit(i.get('title') or '', i.get('url') or '', i.get('snippet') or '') for i in r.json().get('results') or []]


class FixtureProvider(SearchProvider):
    """Search results from a JSON file: {"<query substring>": [{"title", "url", "snippet", "page"?}], "*": [...]}. The
    first key found (case-insensitively) in the query wins; "*" is the fallback. A hit with "page" is a frozen page:
    its text is returned as is and nothing is fetched."""
    name = 'fixture'

    def __init__(self, path: str):
        with open(path) as fh:
            self.table = json.load(fh)

    def search(self, query: str, n: int, fresh: bool) -> list[SearchHit]:
        q = query.lower()
        key = next((k for k in self.table if k != '*' and k.lower() in q), '*')
        return [SearchHit(h.get('title', ''), h['url'], h.get('snippet', ''), h.get('page')) for h in self.table.get(key, [])][:n]


# Provider statuses that reject the bench's key rather than the query (Brave answers an invalid token with 422
# SUBSCRIPTION_TOKEN_INVALID; it uses 422 for bad parameters too, so 422 counts only with that code).
SEARCH_AUTH_STATUSES = (401, 403)
SEARCH_AUTH_CODES = ('SUBSCRIPTION_TOKEN_INVALID',)


def is_search_auth_failure(e: Exception) -> bool:
    if not isinstance(e, requests.HTTPError) or e.response is None:
        return False
    return e.response.status_code in SEARCH_AUTH_STATUSES or any(c in (e.response.text or '') for c in SEARCH_AUTH_CODES)


PROVIDERS = {'brave': ('BRAVE_API_KEY', BraveProvider), 'serpapi': ('SERPAPI_API_KEY', SerpApiProvider),
             'serper': ('SERPER_API_KEY', SerperProvider), 'exa': ('EXA_API_KEY', ExaProvider),
             'keenable': ('KEENABLE_API_KEY', KeenableProvider)}


def get_provider(name: str | None = None) -> SearchProvider:
    name = (name or os.environ.get('LIVEBENCH_SEARCH_PROVIDER') or 'brave').lower()
    if name == 'fixture':
        path = os.environ.get('LIVEBENCH_SEARCH_FIXTURE')
        if not path:
            raise ToolEnvironmentFault('search provider fixture needs LIVEBENCH_SEARCH_FIXTURE (a JSON file)')
        return FixtureProvider(path)
    if name not in PROVIDERS:
        raise ValueError(f'unknown search provider {name!r}; expected one of {sorted([*PROVIDERS, "fixture"])}')
    env, cls = PROVIDERS[name]
    key = os.environ.get(env)
    if not key:
        raise ToolEnvironmentFault(f'search provider {name!r} needs {env} in the environment')
    return cls(key)


def search_provider_problem() -> str | None:
    """Why the configured search provider cannot be built (a suite's preflight), or None when it can."""
    try:
        get_provider()
    except (ToolEnvironmentFault, ValueError) as e:
        return f'{e}; set LIVEBENCH_SEARCH_PROVIDER and its key, or fixture with LIVEBENCH_SEARCH_FIXTURE'
    return None


def scrape_pages(sandbox, urls: list[str], include_links: bool = False) -> list[str | None]:
    """Fetch page text through the sandbox image (its own crawler; no model). One entry per URL,
    None where the fetch failed."""
    try:
        resp = sandbox.post('scrapeUrls', {'urls': urls, 'include_links': include_links}, timeout=SCRAPE_TIMEOUT)
    except Exception as e:  # noqa: BLE001
        logging.warning(f'scrapeUrls failed: {e}')
        return [None] * len(urls)
    out = resp.get('output')
    if isinstance(out, dict):
        return [out.get(u) if isinstance(out.get(u), str) else None for u in urls]
    if isinstance(out, list):
        norm = []
        for item in out:
            if isinstance(item, str):
                norm.append(item)
            elif isinstance(item, dict):
                norm.append(item.get('content') or item.get('text') or item.get('markdown') or None)
            else:
                norm.append(None)
        return (norm + [None] * len(urls))[:len(urls)]
    return [None] * len(urls)


class WebSearchTool(Tool):
    name = 'web_search'
    description = ('Performs a web search and returns relevant search results. Use this tool to get latest up-to-date information beyond '
                   'the knowledge cutoff date on any topic. For example - latest news, latest product launches, new developments in a field, '
                   'financial news, political news, answering or verifying a fact, geopolitical events, celebrity news, etc.')

    @property
    def parameters(self):  # type: ignore[override]
        today = self.ctx.get('current_date') or datetime.datetime.now().strftime('%Y-%m-%d')
        return [
            ToolParam('query', 'string', (f'Search query for the web search. If the search is date sensitive, specify a date in the query. Use current date ({today}) '
                                          'when needed (not the cutoff date). When looking for "latest" on something, use the "current date" or no date at all.')),
            ToolParam('num_results', 'integer', 'Integer number of results to return. Minimum is 5, maximum is 10.', required=False),
            ToolParam('is_time_gated_search', 'boolean', ('Set is_time_gated_search to true when the query explicitly restricts results to a time period or implicitly '
                                                          'requests up-to-date information where freshness clearly matters (e.g., “in 2025”, “this year”, “latest”, “top X in 2025”).'), required=False),
        ]

    def run(self, params: dict) -> ToolResult:
        query = (params.get('query') or '').strip()
        if not query:
            return ToolResult(content='Error: query is required')
        n = params.get('num_results') or 5
        n = max(5, min(10, int(n)))
        fresh = bool(params.get('is_time_gated_search'))
        provider = get_provider(self.ctx.get('search_provider'))
        try:
            hits = provider.search(query, n, fresh)
        except Exception as e:
            if is_search_auth_failure(e):
                raise ToolEnvironmentFault(f'search provider {provider.name!r} rejected the bench key: HTTP {e.response.status_code}') from e
            return ToolResult(content=f'Error: web search failed: {type(e).__name__}: {e}')
        hits = [h for h in hits if h.url][:n]
        if not hits:
            return ToolResult(content='No results found')
        to_fetch = [h.url for h in hits if h.page is None]
        fetched = dict(zip(to_fetch, scrape_pages(self.sandbox, to_fetch))) if to_fetch else {}
        pages = [h.page if h.page is not None else fetched.get(h.url) for h in hits]
        sections = []
        budget = TOTAL_TOKEN_CAP * 4
        for i, (h, page) in enumerate(zip(hits, pages), 1):
            body = (page or '').strip() or h.snippet
            body = truncate_text(body, PAGE_TOKEN_CAP, suffix='\n... [page truncated]')
            seg = f'### {i}. {h.title}\nURL: {h.url}\n\n{body}'
            if budget - len(seg) < 0:
                seg = seg[:max(0, budget)] + '\n... [truncated]'
            budget -= len(seg)
            sections.append(seg)
            if budget <= 0:
                break
        text = f'## Search Queries\n- {query}\n\n## Pages\n\n' + '\n\n'.join(sections) + CITE_NOTE
        self.ctx.setdefault('search_log', []).append({'query': query, 'provider': provider.name, 'urls': [h.url for h in hits]})
        return ToolResult(content=text)


class ScrapeUrlContentTool(Tool):
    name = 'scrape_url_content'
    description = ('Scrapes the contents of one or more URLs (maximum 5) and returns the text. This specialized tool is useful for quickly '
                   'fetching the text contents of multiple websites (like blogs, articles, research, news, etc.) WITHOUT having to visit them '
                   'in the browser. It helps in getting answers quickly from several URLs at once.')
    parameters = [
        ToolParam('urls', {'type': 'array', 'items': {'type': 'string'}}, 'One or more URLs of sites whose content needs to be fetched. You can provide multiple URLs (maximum 5).'),
        ToolParam('include_content_hyperlinks', 'boolean', ('Whether to include hyperlinks in the parsed textual content of the website. This is useful if you '
                                                            'specifically need to inspect them. By default, content is sanitized and hyperlinks are not included.'), required=False),
    ]

    def run(self, params: dict) -> ToolResult:
        urls = params.get('urls') or []
        if isinstance(urls, str):
            urls = [urls]
        urls = [u for u in urls if isinstance(u, str) and u.strip()]
        if not urls:
            return ToolResult(content='Error: urls is required')
        if len(urls) > 5:
            return ToolResult(content='Maximum 5 URLs can be scraped at once')
        pages = scrape_pages(self.sandbox, urls, include_links=bool(params.get('include_content_hyperlinks')))
        sections = []
        for u, page in zip(urls, pages):
            if page is None or not page.strip():
                sections.append(f'### {u}\n\nError: could not fetch this URL.')
            else:
                sections.append(f'### {u}\n\n' + truncate_text(page.strip(), SCRAPE_TOKEN_CAP, suffix='\n... [page truncated]'))
        self.ctx.setdefault('scrape_log', []).append({'urls': urls, 'ok': [u for u, page in zip(urls, pages) if page and page.strip()]})
        return ToolResult(content='\n\n'.join(sections))
