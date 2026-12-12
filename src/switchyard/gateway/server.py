"""Build a Gateway from config files and run it with uvicorn."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import httpx

from switchyard.calls import GuardedCaller
from switchyard.catalog import Catalog, build_providers
from switchyard.config import Settings
from switchyard.gateway.app import Gateway
from switchyard.gateway.routing import PolicyStore
from switchyard.providers.base import Provider
from switchyard.providers.mock import MockModelSpec, MockProvider
from switchyard.store import Store

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
# A gateway request waits at most this long for a rate-limit slot, then falls back.
MAX_SLOT_WAIT_S = 5.0


class UnsafeBind(ValueError):
    pass


def check_bind(host: str, settings: Settings) -> None:
    """An open proxy in front of your keys would let anyone spend your quota."""
    if host not in LOCAL_HOSTS and settings.gateway_api_key is None:
        raise UnsafeBind(
            f"refusing to listen on {host} without GATEWAY_API_KEY; set it in .env, "
            "or listen on 127.0.0.1"
        )


def mock_catalog(catalog: Catalog) -> Catalog:
    """The same models with the providers' limits lifted: mock calls use no real quota."""
    providers = {
        name: cfg.model_copy(
            update={
                "requests_per_minute": 1_000_000,
                "requests_per_day": None,
                "max_concurrency": 1_000,
            }
        )
        for name, cfg in catalog.providers.items()
    }
    return catalog.model_copy(update={"providers": providers})


def mock_providers(catalog: Catalog) -> dict[str, Provider]:
    """One offline mock per provider, answering for every catalog model. Costs nothing."""
    out: dict[str, Provider] = {}
    for pname in catalog.providers:
        specs = [
            MockModelSpec(name=m.model_id, accuracy=1.0, base_latency_ms=20.0, jitter_ms=20.0)
            for m in catalog.models.values()
            if m.provider == pname
        ]
        out[pname] = MockProvider(specs, sleep=True)
    return out


def build_gateway(
    catalog: Catalog,
    settings: Settings,
    store: Store,
    policy_path: Path,
    providers: Mapping[str, Provider],
) -> Gateway:
    caller = GuardedCaller(catalog, providers, store, settings, max_slot_wait_s=MAX_SLOT_WAIT_S)
    return Gateway(catalog, caller, PolicyStore(policy_path, catalog), store, settings)


def real_providers(
    catalog: Catalog, settings: Settings, client: httpx.AsyncClient
) -> dict[str, Provider]:
    """HTTP providers for every provider whose key (or URL) is set; the rest are left out.

    A model whose provider is missing is skipped at call time with a clear reason,
    so the gateway falls back instead of refusing to start.
    """
    out: dict[str, Provider] = {}
    for pname in catalog.providers:
        names = [m.name for m in catalog.models.values() if m.provider == pname]
        if not names:
            continue
        try:
            out.update(build_providers(catalog, settings, client, names[:1]))
        except ValueError:
            continue  # no key for this provider
    return out


async def serve(
    *,
    catalog: Catalog,
    settings: Settings,
    db: Path,
    policy_path: Path,
    host: str,
    port: int,
    mock: bool,
) -> None:
    """Run the gateway until stopped. The HTTP client lives exactly as long as the server."""
    import uvicorn

    from switchyard.gateway.app import create_app

    check_bind(host, settings)
    store = Store(db)
    try:
        async with httpx.AsyncClient() as client:
            if mock:
                catalog = mock_catalog(catalog)
                providers = mock_providers(catalog)
            else:
                providers = real_providers(catalog, settings, client)
            gateway = build_gateway(catalog, settings, store, policy_path, providers)
            config = uvicorn.Config(create_app(gateway), host=host, port=port, log_level="info")
            await uvicorn.Server(config).serve()
    finally:
        store.close()
