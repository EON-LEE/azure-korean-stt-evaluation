"""Entra ID token from the Azure CLI login for every route (key auth is disabled on the accounts).

The token is cached in memory and refreshed 5 minutes before it expires.
"""

from __future__ import annotations

import threading
import time

from azure.core.credentials import AccessToken, TokenCredential

SCOPE = "https://cognitiveservices.azure.com/.default"

_lock = threading.Lock()
_credential = None
_token: AccessToken | None = None


def get_token() -> AccessToken:
    global _credential, _token
    with _lock:  # one `az` call at a time; concurrent callers then share the cached token
        if _token is None or _token.expires_on - time.time() < 300:
            if _credential is None:
                from azure.identity import AzureCliCredential

                _credential = AzureCliCredential(process_timeout=30)
            _token = _credential.get_token(SCOPE)
        return _token


def bearer() -> dict[str, str]:
    return {"Authorization": "Bearer " + get_token().token}


class CachedCredential(TokenCredential):
    """TokenCredential for the Speech SDK. AzureCliCredential alone would start `az` for every session."""

    def get_token(self, *scopes, **kwargs) -> AccessToken:
        return get_token()
