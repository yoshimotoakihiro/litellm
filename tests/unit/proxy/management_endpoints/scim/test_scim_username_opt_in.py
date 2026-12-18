"""Compatibility and opt-in behavior for scim_settings.user_name."""

import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient

import litellm.proxy.management_endpoints.scim.scim_v2 as scim_v2_module
from litellm.proxy._types import LiteLLM_UserTable
from tests.unit.proxy.management_endpoints.scim import test_scim_v2_endpoints as endpoints

proxy_scim_client = endpoints.proxy_scim_client
proxy_admin_caller = endpoints.proxy_admin_caller


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fallback", "saved", "expected"),
    [
        ("user_id", None, "object-id"),
        ("user_email", None, "person@example.com"),
        ("user_id", "assigned-name", "assigned-name"),
        ("user_email", "assigned-name", "assigned-name"),
        (None, "assigned-name", "person@example.com"),
        (None, None, "person@example.com"),
    ],
)
async def test_scim_username_precedence_on_first_read(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    fallback: str | None,
    saved: str | None,
    expected: str,
) -> None:
    from litellm.proxy import proxy_server

    settings: Final = {"scim_settings": {"user_name": {"fallback": fallback}}} if fallback else {}
    monkeypatch.setattr(proxy_server.proxy_config, "config", settings)
    user: Final = LiteLLM_UserTable(
        user_id="object-id",
        user_email="person@example.com",
        teams=[],
        metadata={"scim_metadata": {"userName": saved}} if saved else {},
    )
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=user)
    users.find_many = AsyncMock(return_value=[user])
    users.count = AsyncMock(return_value=1)
    users.update = AsyncMock()
    endpoints._proxy_database(monkeypatch, users=users, teams=MagicMock())
    async with proxy_scim_client as client:
        direct: Final = await client.get("/scim/v2/Users/object-id")
        lookup: Final = await client.get("/scim/v2/Users", params={"filter": f'userName eq "{expected}"'})
        listed: Final = await client.get("/scim/v2/Users")
    assert direct.status_code == lookup.status_code == listed.status_code == 200
    assert direct.json()["userName"] == expected
    assert direct.json()["displayName"] == "person@example.com"
    assert lookup.json()["Resources"] == listed.json()["Resources"] == [direct.json()]
    users.update.assert_not_called()


def _username_database(monkeypatch: pytest.MonkeyPatch, users: MagicMock) -> MagicMock:
    db: Final = endpoints._proxy_database(monkeypatch, users=users, teams=MagicMock())
    tx: Final = db.tx.return_value.__aenter__.return_value
    tx.litellm_usertable = users
    tx.query_raw = AsyncMock()
    return db


@pytest.fixture
def scim_username_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    config: Final = {"scim_settings": {"user_name": {"fallback": "user_id"}}}
    monkeypatch.setattr(proxy_server.proxy_config, "config", config)
    monkeypatch.setattr(proxy_server.proxy_config, "get_config", AsyncMock(return_value=config))


@pytest.mark.asyncio
@pytest.mark.usefixtures("scim_username_enabled")
@pytest.mark.parametrize(
    "operation",
    [
        {"op": "Replace", "path": "userName", "value": "renamed"},
        {"op": "Add", "value": {"userName": "renamed"}},
    ],
)
async def test_scim_username_patch_keeps_the_row_id_and_other_metadata(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    operation: dict[str, object],
) -> None:
    user: Final = LiteLLM_UserTable(
        user_id="object-id",
        user_email="person@example.com",
        teams=[],
        metadata={"scim_metadata": {"familyName": "Surname"}, "other": "untouched"},
    )
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=user)
    users.find_many = AsyncMock(return_value=[])
    users.update = AsyncMock(
        return_value=user.model_copy(update={"metadata": {"scim_metadata": {"userName": "renamed"}}})
    )
    _username_database(monkeypatch, users)
    async with proxy_scim_client as client:
        reply: Final = await client.patch("/scim/v2/Users/object-id", json={"Operations": [operation]})
    assert reply.status_code == 200
    assert reply.json()["id"] == "object-id"
    assert reply.json()["userName"] == "renamed"
    assert users.update.await_args.kwargs["where"] == {
        "user_id": "object-id",
        "metadata": {"path": ["scim_metadata", "userName"], "equals": "AnyNull"},
    }
    written: Final = users.update.await_args.kwargs["data"]
    assert set(written) == {"metadata"}
    assert json.loads(written["metadata"]) == {
        "scim_metadata": {"familyName": "Surname", "userName": "renamed", "userNameKey": "renamed"},
        "other": "untouched",
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("scim_username_enabled")
async def test_scim_username_change_rejects_an_existing_match(
    proxy_scim_client: AsyncClient, proxy_admin_caller: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=LiteLLM_UserTable(user_id="one", teams=[]))
    users.find_many = AsyncMock(return_value=[LiteLLM_UserTable(user_id="two", teams=[])])
    users.update = AsyncMock()
    _username_database(monkeypatch, users)
    async with proxy_scim_client as client:
        reply: Final = await client.patch(
            "/scim/v2/Users/one",
            json={"Operations": [{"op": "Replace", "path": "userName", "value": "two"}]},
        )
    assert reply.status_code == 409
    users.update.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("scim_username_enabled")
async def test_scim_email_reprovision_preserves_username_and_existing_id(
    proxy_scim_client: AsyncClient, proxy_admin_caller: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: Final = LiteLLM_UserTable(
        user_id="internal-id",
        user_email="jane@example.com",
        teams=[],
        metadata={"scim_metadata": {"userName": "entra-id", "userNameKey": "entra-id"}},
    )
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=None)
    users.find_first = AsyncMock(return_value=row)
    users.find_many = AsyncMock(return_value=[row])
    users.update = AsyncMock(return_value=row)
    _username_database(monkeypatch, users)
    async with proxy_scim_client as client:
        for extra in ({"userName": "entra-id"}, {}):
            response = await client.post(
                "/scim/v2/Users",
                json={
                    "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
                    "emails": [{"value": "jane@example.com"}],
                    **extra,
                },
            )
            assert response.status_code == 201
            assert response.json()["id"] == "internal-id"
            assert (
                json.loads(users.update.await_args.kwargs["data"]["metadata"])["scim_metadata"]["userName"]
                == "entra-id"
            )


@pytest.mark.asyncio
@pytest.mark.usefixtures("scim_username_enabled")
async def test_scim_stale_profile_update_reports_conflict(
    proxy_scim_client: AsyncClient, proxy_admin_caller: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    users: Final = MagicMock()
    users.find_unique = AsyncMock(
        return_value=LiteLLM_UserTable(user_id="linked", teams=[], metadata={"scim_metadata": {"userName": "before"}})
    )
    users.update = AsyncMock(return_value=None)
    _username_database(monkeypatch, users)
    async with proxy_scim_client as client:
        response = await client.patch(
            "/scim/v2/Users/linked",
            json={"Operations": [{"op": "replace", "path": "name.familyName", "value": "After"}]},
        )
    assert response.status_code == 409
    assert users.update.await_args.kwargs["where"]["metadata"]["equals"] == json.dumps("before")


@pytest.mark.asyncio
@pytest.mark.usefixtures("scim_username_enabled")
async def test_scim_conflicting_user_name_precedes_roster_mutations(
    proxy_scim_client: AsyncClient, proxy_admin_caller: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=LiteLLM_UserTable(user_id="one", teams=[]))
    users.find_many = AsyncMock(return_value=[LiteLLM_UserTable(user_id="two", teams=[])])
    roster: Final = AsyncMock()
    monkeypatch.setattr(scim_v2_module, "_sync_requested_teams", roster)
    _username_database(monkeypatch, users)
    async with proxy_scim_client as client:
        response = await client.put(
            "/scim/v2/Users/one",
            json={
                "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
                "userName": "two",
                "groups": [{"value": "group-1"}],
            },
        )
    assert response.status_code == 409
    roster.assert_not_awaited()
    users.update.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", [{}, {"scim_settings": {}}, {"scim_settings": {"unrelated": True}}])
async def test_unconfigured_username_ignores_saved_identity_after_rollback(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, object],
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server.proxy_config, "config", settings)
    row: Final = LiteLLM_UserTable(
        user_id="object-id",
        user_email="person@example.com",
        teams=[],
        metadata={"scim_metadata": {"userName": "Saved", "userNameKey": "saved"}},
    )
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=row)
    users.find_many = AsyncMock(return_value=[row])
    users.count = AsyncMock(return_value=1)
    users.update = AsyncMock(return_value=row)
    db: Final = endpoints._proxy_database(monkeypatch, users=users, teams=MagicMock())
    async with proxy_scim_client as client:
        path: Final = "/scim/v2/Users/object-id"
        assert (await client.get(path)).json()["userName"] == "person@example.com"
        for alias in ("object-id", "person@example.com"):
            reply = await client.get("/scim/v2/Users", params={"filter": f'userName eq "{alias}"'})
            assert reply.json()["Resources"][0]["userName"] == alias
            assert users.find_many.await_args.kwargs["where"] == {"OR": [{"user_email": alias}, {"user_id": alias}]}
        users.update.assert_not_awaited()
        response: Final = await client.patch(
            path,
            json={"Operations": [{"op": "Replace", "path": "userName", "value": "different"}]},
        )
        assert response.status_code == 200
        assert response.json()["userName"] == "person@example.com"
        assert users.update.await_args.kwargs["where"] == {"user_id": "object-id"}
        assert json.loads(users.update.await_args.kwargs["data"]["metadata"]) == {
            **(row.metadata or {}),
            "username": "different",
        }
        db.tx.assert_not_called()


@pytest.mark.asyncio
async def test_email_fallback_cannot_be_changed_to_another_accounts_username(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server.proxy_config, "config", {"scim_settings": {"user_name": {"fallback": "user_email"}}}
    )
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=LiteLLM_UserTable(user_id="one", user_email="one@example.com", teams=[]))
    users.find_many = AsyncMock(return_value=[LiteLLM_UserTable(user_id="two", teams=[])])
    users.update = AsyncMock()
    _username_database(monkeypatch, users)
    async with proxy_scim_client as client:
        response: Final = await client.put(
            "/scim/v2/Users/one",
            json={"schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"], "emails": [{"value": "two@example.com"}]},
        )
    assert response.status_code == 409
    users.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize("enabled", [False, True])
async def test_scim_username_writes_require_opt_in(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    enabled: bool,
) -> None:
    from litellm.proxy import proxy_server

    settings: Final = {"scim_settings": {"user_name": {"fallback": "user_id"}}} if enabled else {}
    monkeypatch.setattr(proxy_server.proxy_config, "config", settings)
    row: Final = LiteLLM_UserTable(user_id="linked", user_email="one@example.com", teams=[], metadata={})
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=None if method == "POST" else row)
    users.find_first = AsyncMock(return_value=row)
    users.find_many = AsyncMock(return_value=[])
    users.update = AsyncMock(return_value=row)
    db: Final = _username_database(monkeypatch, users)
    async with proxy_scim_client as client:
        response: Final = await client.request(
            method,
            "/scim/v2/Users" if method == "POST" else "/scim/v2/Users/linked",
            json={
                "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
                "userName": "CaseSensitive",
                "emails": [{"value": "one@example.com"}],
            },
        )
    assert response.status_code == (201 if method == "POST" else 200)
    assert response.json()["id"] == "linked"
    written: Final = users.update.await_args.kwargs
    names: Final = json.loads(written["data"]["metadata"])["scim_metadata"]
    if enabled:
        assert names["userName"] == "CaseSensitive"
        assert names["userNameKey"] == "casesensitive"
    else:
        assert "userName" not in names and "userNameKey" not in names
        assert response.json()["userName"] == "one@example.com"
        assert written["where"] == {"user_id": "linked"}
        users.find_many.assert_not_awaited()
        db.tx.assert_not_called()
