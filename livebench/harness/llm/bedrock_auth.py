"""`auth: bedrock`: a short-term Amazon Bedrock API key minted from the host's own AWS credentials, for Bedrock's
OpenAI-compatible endpoint (https://bedrock-runtime.<region>.amazonaws.com/openai/v1). No key in the environment.

The key is `bedrock-api-key-` + base64 of a SigV4-presigned `bedrock:CallWithBearerToken` URL (the scheme of AWS's
aws-bedrock-token-generator), signed with the credentials botocore finds (an instance profile, AWS_PROFILE, the usual
chain). Minting is local signing, so it cannot stall. A key dies with the credentials that signed it, so RoleTokens
re-mints every BEDROCK_KEY_REMINT_SECONDS, before the held key has less than BEDROCK_KEY_MIN_LEFT_SECONDS left, and after a
refusal (`invalidate()`: Bedrock answers an expired key 401 'Bearer Token has expired'). The credentials must be allowed
to invoke the model (bedrock:InvokeModel*, bedrock:CallWithBearerToken). Needs botocore (`pip install -e .[bedrock]`).

One cache per process and region: every LitellmModel of the run shares it.
"""
import threading
import time

BEDROCK_KEY_PREFIX = 'bedrock-api-key-'
BEDROCK_KEY_MIN_LEFT_SECONDS = 900
BEDROCK_KEY_SECONDS = 43200          # the presign's own cap; the role's session credentials usually end it sooner
BEDROCK_KEY_REMINT_SECONDS = 300
BEDROCK_KEY_MIN_CREDENTIAL_SECONDS = 1200
_role_caches: dict = {}
_cache_lock = threading.Lock()


def mint_bearer_key(session, region: str) -> tuple[str, int]:
    """(key, expires_at) for Bedrock's OpenAI-compatible endpoint in `region`, signed with `session`'s credentials: the
    short-term Bedrock API key scheme (aws-bedrock-token-generator). It dies with those credentials, so it is cut to them;
    credentials with less than BEDROCK_KEY_MIN_CREDENTIAL_SECONDS left are refreshed first."""
    import base64
    from datetime import datetime, timezone
    from botocore.auth import SigV4QueryAuth
    from botocore.awsrequest import AWSRequest
    creds = session.get_credentials()
    if creds is None:
        raise RuntimeError('auth: bedrock needs AWS credentials (an instance profile, AWS_PROFILE or the usual chain) to mint a Bedrock key')
    expiry = getattr(creds, '_expiry_time', None)
    if expiry is not None and (expiry - datetime.now(timezone.utc)).total_seconds() < BEDROCK_KEY_MIN_CREDENTIAL_SECONDS:
        creds._refresh()   # noqa: SLF001 - botocore refreshes only inside its own 15-min advisory window
        expiry = getattr(creds, '_expiry_time', None)
    expires_at = int(time.time()) + BEDROCK_KEY_SECONDS
    if expiry is not None:
        expires_at = min(expires_at, int(expiry.timestamp()))
    req = AWSRequest(method='POST', url='https://bedrock.amazonaws.com/', params={'Action': 'CallWithBearerToken'},
                     headers={'host': 'bedrock.amazonaws.com'})
    SigV4QueryAuth(creds.get_frozen_credentials(), 'bedrock', region, expires=BEDROCK_KEY_SECONDS).add_auth(req)
    return BEDROCK_KEY_PREFIX + base64.b64encode(f'{req.url.removeprefix("https://")}&Version=1'.encode()).decode(), expires_at


class RoleTokens:
    """`auth: bedrock`: a key minted from this host's own AWS role, re-minted every BEDROCK_KEY_REMINT_SECONDS and before
    it nears expiry; `invalidate()` (a 401) re-mints on the next call. Minting is local signing, so it cannot stall."""

    def __init__(self, region: str, session=None, clock=time.time):
        self.region, self._session, self._clock = region, session, clock
        self._token, self._expires_at, self._minted_at = None, 0, 0.0
        self._lock = threading.Lock()

    def get_token(self) -> str:
        with self._lock:
            now = self._clock()
            if (self._token is None or now - self._minted_at >= BEDROCK_KEY_REMINT_SECONDS
                    or self._expires_at - now <= BEDROCK_KEY_MIN_LEFT_SECONDS):
                if self._session is None:
                    import botocore.session
                    self._session = botocore.session.get_session()
                self._token, self._expires_at = mint_bearer_key(self._session, self.region)
                self._minted_at = now
            return self._token

    def invalidate(self) -> None:
        with self._lock:
            self._token = None


def role_token_cache(base_url: str) -> RoleTokens:
    """One RoleTokens per process and region (bedrock-runtime.<region>.amazonaws.com)."""
    from urllib.parse import urlparse
    host = urlparse(base_url or '').hostname or ''
    if not host.startswith('bedrock-runtime.'):
        raise ValueError(f'auth: bedrock needs a bedrock-runtime.<region>.amazonaws.com base_url, got {base_url!r}')
    region = host.split('.')[1]
    with _cache_lock:
        if region not in _role_caches:
            _role_caches[region] = RoleTokens(region)
        return _role_caches[region]
