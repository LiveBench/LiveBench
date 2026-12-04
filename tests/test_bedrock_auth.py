"""`auth: bedrock` (livebench/harness/llm/bedrock_auth.py): a Bedrock bearer key minted from the host's own AWS credentials,
re-minted on schedule, near expiry and after a 401, so a run never dies mid-way on a key refresh."""
import pytest

from livebench.harness import litellm_pin
from livebench.harness.config import ModelConfig
from livebench.harness.llm import bedrock_auth as ba
from livebench.harness.llm import litellm_model as lm


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def expired():
    return lm.litellm.exceptions.AuthenticationError(
        message='{"error":{"message":"Bearer Token has expired","type":"permission_denied_error","code":"access_denied"}}',
        model='m', llm_provider='openai')


def test_auth_values_are_checked():
    with pytest.raises(ValueError, match='unknown auth'):
        ModelConfig(protocol='openai', model='openai/x', auth='bogus')


class RoleCreds:
    """botocore-shaped refreshable credentials expiring `left` seconds from now."""

    def __init__(self, left):
        from datetime import datetime, timedelta, timezone
        self._expiry_time = datetime.now(timezone.utc) + timedelta(seconds=left)
        self.refreshes, self.n = 0, 0

    def _refresh(self):
        from datetime import datetime, timedelta, timezone
        self.refreshes += 1
        self._expiry_time = datetime.now(timezone.utc) + timedelta(hours=6)

    def get_frozen_credentials(self):
        from botocore.credentials import Credentials
        self.n += 1
        return Credentials(f'AKIAEXAMPLE{self.n}', 'secret', 'session').get_frozen_credentials()


class RoleSession:
    def __init__(self, creds):
        self.creds = creds

    def get_credentials(self):
        return self.creds


def _decode(token):
    import base64
    return base64.b64decode(token.removeprefix(ba.BEDROCK_KEY_PREFIX)).decode()


def test_role_key_is_a_presigned_call_with_bearer_token_in_the_region_cut_to_the_credentials():
    import time
    token, expires_at = ba.mint_bearer_key(RoleSession(RoleCreds(7200)), 'us-east-1')
    url = _decode(token)
    assert token.startswith('bedrock-api-key-') and url.startswith('bedrock.amazonaws.com/?Action=CallWithBearerToken')
    assert 'us-east-1%2Fbedrock%2Faws4_request' in url and url.endswith('&Version=1')
    assert abs(expires_at - (time.time() + 7200)) < 5


def test_role_credentials_near_expiry_are_refreshed_before_minting():
    import time
    c = RoleCreds(600)
    _, expires_at = ba.mint_bearer_key(RoleSession(c), 'us-east-1')
    assert c.refreshes == 1 and expires_at - time.time() > 5 * 3600


def test_role_key_is_reminted_on_schedule_near_expiry_and_after_a_refusal():
    clock = Clock()
    c = RoleCreds(6 * 3600)
    cache = ba.RoleTokens('us-east-1', session=RoleSession(c), clock=clock)
    k1 = cache.get_token()
    assert cache.get_token() == k1 and c.n == 1
    clock.t += ba.BEDROCK_KEY_REMINT_SECONDS
    k2 = cache.get_token()
    assert c.n == 2 and k2 != k1
    cache.invalidate()                      # Bedrock 401: the next call mints, never resends k2
    assert cache.get_token() != k2 and c.n == 3
    cache._expires_at = clock() + ba.BEDROCK_KEY_MIN_LEFT_SECONDS   # held key nearing expiry
    cache.get_token()
    assert c.n == 4


def test_role_cache_takes_the_region_from_the_base_url():
    assert ba.role_token_cache('https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1').region == 'us-west-2'
    with pytest.raises(ValueError, match='bedrock-runtime'):
        ba.role_token_cache('https://api.openai.com/v1')


def test_bedrock_auth_401_is_resent_with_a_freshly_minted_key(monkeypatch):
    clock = Clock()
    c = RoleCreds(6 * 3600)
    cache = ba.RoleTokens('us-east-1', session=RoleSession(c), clock=clock)
    monkeypatch.setattr(ba, 'role_token_cache', lambda base_url: cache)
    seen, queue = [], [expired()]

    def completion(**kw):
        seen.append(kw['api_key'])
        if queue:
            raise queue.pop(0)
        raise RuntimeError('stop here')
    monkeypatch.setattr(lm.litellm, 'completion', completion)
    monkeypatch.setattr(lm.time, 'sleep', lambda s: None)
    # litellm.completion is replaced above, so no request is built and the installed version doesn't matter.
    monkeypatch.setenv(litellm_pin.OVERRIDE_ENV, 'unit test: completion is mocked')
    cfg = ModelConfig(protocol='openai', model='openai/global.amazon.ergo-1.0', auth='bedrock', display_name='ergo',
                      base_url='https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1', use_responses_api=True)
    with pytest.raises(RuntimeError, match='stop here'):
        lm.LitellmModel(cfg, max_retries=1).chat([{'role': 'user', 'content': 'hi'}], tools=[])
    assert len(seen) == 2 and seen[0] != seen[1] and all(k.startswith('bedrock-api-key-') for k in seen)
