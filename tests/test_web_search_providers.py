"""Offline tests for the pluggable LIVEBENCH_SEARCH_PROVIDER registry, including KeenableProvider."""
from __future__ import annotations

from unittest.mock import patch

import pytest
import requests

from livebench.harness.tools.base import ToolEnvironmentFault
from livebench.harness.tools.web_search import KeenableProvider, PROVIDERS, get_provider


def test_default_provider_is_brave(monkeypatch):
    monkeypatch.delenv('LIVEBENCH_SEARCH_PROVIDER', raising=False)
    monkeypatch.setenv('BRAVE_API_KEY', 'brave-key')
    provider = get_provider()
    assert provider.name == 'brave'
    assert provider.api_key == 'brave-key'


def test_keenable_is_registered_and_needs_its_key(monkeypatch):
    assert PROVIDERS['keenable'][0] == 'KEENABLE_API_KEY'
    monkeypatch.setenv('LIVEBENCH_SEARCH_PROVIDER', 'keenable')
    monkeypatch.delenv('KEENABLE_API_KEY', raising=False)
    with pytest.raises(ToolEnvironmentFault, match='KEENABLE_API_KEY'):
        get_provider()
    monkeypatch.setenv('KEENABLE_API_KEY', 'kee-key')
    provider = get_provider()
    assert isinstance(provider, KeenableProvider)
    assert provider.api_key == 'kee-key'


def test_keenable_search_posts_to_keyed_endpoint_and_maps_results():
    provider = KeenableProvider('kee-key')
    payload = {
        'results': [
            {'title': 'One', 'url': 'https://example.com/one', 'snippet': 'first'},
            {'title': 'Two', 'url': 'https://example.com/two', 'snippet': 'second'},
        ]
    }

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    with patch('livebench.harness.tools.web_search.requests.post', return_value=_Resp()) as post:
        hits = provider.search('example query', 5, False)

    post.assert_called_once()
    args, kwargs = post.call_args
    assert args[0] == 'https://api.keenable.ai/v1/search'
    assert kwargs['json'] == {'query': 'example query', 'max_results': 5, 'disable_cards': True}
    assert 'published_after' not in kwargs['json']
    assert kwargs['headers']['X-API-Key'] == 'kee-key'
    assert kwargs['headers']['X-Keenable-Title'] == 'LiveBench'
    assert kwargs['timeout'] == 20
    assert [(h.title, h.url, h.snippet) for h in hits] == [
        ('One', 'https://example.com/one', 'first'),
        ('Two', 'https://example.com/two', 'second'),
    ]


def test_keenable_fresh_sets_published_after_to_past_year():
    provider = KeenableProvider('kee-key')

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {'results': []}

    with patch('livebench.harness.tools.web_search.requests.post', return_value=_Resp()) as post:
        provider.search('latest news', 8, True)

    body = post.call_args.kwargs['json']
    assert body['published_after']
    assert body['query'] == 'latest news'
    assert body['max_results'] == 8
    assert body['disable_cards'] is True


def test_keenable_http_error_is_raised():
    provider = KeenableProvider('kee-key')

    class _Resp:
        status_code = 401
        text = 'unauthorized'

        def raise_for_status(self):
            raise requests.HTTPError('401', response=self)

        def json(self):
            return {}

    with patch('livebench.harness.tools.web_search.requests.post', return_value=_Resp()):
        with pytest.raises(requests.HTTPError):
            provider.search('q', 5, False)
