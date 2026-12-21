"""Outreach remains authoritative when browser notification delivery fails."""

import base64
from email.utils import formatdate
from types import SimpleNamespace

import pytest
import requests
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.character_chat import repository, router
from app.dependencies import get_current_user
from character.library import CharacterSettings
from db.database import SQLiteDB
from repositories import character_chat_push
from repositories.character_chat_proactive import CharacterChatProactiveRepository
from repositories.character_chat_push import CharacterChatPushRepository
from repositories.character_library import CharacterNotFoundError
from services.character_web_push import WebPushConfig, _PushSession, validate_endpoint


def encoded(value):
    return base64.urlsafe_b64encode(value).decode().rstrip("=")


def device_keys():
    public = ec.generate_private_key(ec.SECP256R1()).public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    return encoded(public), encoded(bytes(16))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(character_chat_push, "time", lambda: 100)
    database = SQLiteDB(tmp_path / "push.db")
    proactive = CharacterChatProactiveRepository(database)
    character = proactive.chats.characters.create("a", CharacterSettings(name="角色", persona="直率", greeting="你好"))
    session = proactive.chats.create("a", character["id"], "会话")
    settings = dict(enabled=True, cadence_hours=24, timezone="UTC", quiet_start=None, quiet_end=None)
    proactive.set_policy("a", session["id"], 0, **settings)
    try:
        yield proactive, CharacterChatPushRepository(database), session, settings
    finally:
        database.close_connection()


def test_retry_never_duplicates_application_message(setup, monkeypatch):
    proactive, push, session, _ = setup
    monkeypatch.setattr(type(proactive.chats), "get", lambda *_: pytest.fail("Reminder loaded the full chat"))
    identity = session["id"]
    endpoint = "https://fcm.googleapis.com/fcm/send/fixture"
    push.register("a", identity, endpoint, *device_keys())
    proactive.schedule("a", identity, 1, "message", "event", "PRIVATE TOPIC", 101, now=100)
    assert proactive.deliver_due(now=101) == 1
    received = []

    class Sender:
        def send(self, address, public_key, auth, tag):
            assert address == endpoint
            received.append(tag)
            return 503 if len(received) == 1 else 201

    for now in (101, 110, 161, 250):
        push.deliver(Sender(), now=now)
    assert len(received) == 2 and received[0] == received[1]
    message, = proactive.view("a", identity)["jobs"]
    assert message["status"] == "sent" and "PRIVATE TOPIC" in message["content"]
    assert len(proactive.inbox("a")) == 1


@pytest.mark.parametrize(("retry_after", "retry_at"), [
    ("120", 231),
    (formatdate(241, usegmt=True), 241),
    ("10", 171),
    ("invalid", 171),
    ("900", None),
])
def test_provider_retry_after_delays_only_browser_reminder(setup, monkeypatch, retry_after, retry_at):
    outreach, push, session, _ = setup
    identity = session["id"]
    endpoint = "https://fcm.googleapis.com/fcm/send/fixture"
    push.register("a", identity, endpoint, *device_keys())
    outreach.schedule("a", identity, 1, "message", "event", "fixture", 101, now=100)
    assert outreach.deliver_due(now=101) == 1
    contact = WebPushConfig(encoded((1).to_bytes(32, "big")), "", "mailto:test@example.invalid")
    requests_sent = []
    now = 101

    def capture(_client, _method, _url, **kwargs):
        nonlocal now
        requests_sent.append(kwargs["headers"]["Topic"])
        if len(requests_sent) == 1:
            now += 10
        response = requests.Response()
        response._content = b""
        response.status_code = 429 if len(requests_sent) == 1 else 201
        response.headers["Retry-After"] = retry_after
        return response

    monkeypatch.setattr(requests.Session, "request", capture)
    monkeypatch.setattr(character_chat_push, "time", lambda: now)
    push.deliver(contact)
    if retry_at is None:
        push.deliver(contact, now=400)
        assert len(requests_sent) == 1
    else:
        push.deliver(contact, now=retry_at - 1)
        assert len(requests_sent) == 1
        push.deliver(contact, now=retry_at)
        assert len(requests_sent) == 2 and requests_sent[0] == requests_sent[1]
    assert [item["id"] for item in outreach.inbox("a")] == ["message"]


@pytest.mark.parametrize("boundary", ["quiet", "expired", "lease", "unregistered"])
def test_recheck_reminder_after_claim(setup, monkeypatch, boundary):
    outreach, push, session, settings = setup
    sid = session["id"]
    outreach.set_policy("a", sid, 1, **{**settings, "quiet_start": 22 * 60, "quiet_end": 8 * 60})
    device = push.register("a", sid, "https://fcm.googleapis.com/fcm/send/fixture", *device_keys())
    sent = 22 * 3600 - 0.01 if boundary == "quiet" else 12 * 3600
    outreach.schedule("a", sid, 2, "message", "event", "fixture", sent, now=100)
    assert outreach.deliver_due(now=sent) == 1
    now = sent + 300 if boundary == "expired" else sent
    monkeypatch.setattr(character_chat_push, "time", lambda: now)
    commit = push.db.revision_transaction
    claimed = False

    def delayed_claim(statements):
        nonlocal now, claimed
        commit(statements)
        claimed = True
        monkeypatch.setattr(push.db, "revision_transaction", commit)
        now += 60 if boundary == "lease" else 0.02
        if boundary == "unregistered":
            push.unregister("a", sid, device["id"])

    monkeypatch.setattr(push.db, "revision_transaction", delayed_claim)
    calls = []
    sender = SimpleNamespace(send=lambda *_: calls.append(now) or 201)
    push.deliver(sender)
    assert claimed and not calls
    if boundary == "lease":
        push.deliver(sender)
        assert len(calls) == 1
    if boundary == "unregistered":
        assert not push.registered("a", sid)
    assert [item["id"] for item in outreach.inbox("a")] == ["message"]


@pytest.mark.parametrize("newer_attempt", [False, True])
def test_invalid_endpoint_response_requires_current_attempt_but_not_current_chat_revision(setup, newer_attempt):
    proactive, push, session, _ = setup
    identity = session["id"]
    endpoint = "https://fcm.googleapis.com/fcm/send/fixture"
    device = push.register("a", identity, endpoint, *device_keys())["id"]
    proactive.schedule("a", identity, 1, "message", "event", "fixture", 101, now=100)
    assert proactive.deliver_due(now=101) == 1
    successful = []

    class FirstSender:
        def send(self, *_):
            if newer_attempt:
                def accepted(*_):
                    successful.append(True)
                    return 201

                push.deliver(SimpleNamespace(send=accepted), now=161)
            else:
                current = proactive.chats.get("a", identity)
                proactive.chats.update_relationship("a", identity, current["revision"], "familiar", "手动设置")
            return 410

    push.deliver(FirstSender(), now=101)
    assert push.registered("a", identity) == ([device] if newer_attempt else [])
    assert successful == ([True] if newer_attempt else [])
    assert not push.has_due(161)
    assert len(proactive.inbox("a")) == 1


def test_quiet_candidates_do_not_starve_later_devices_or_expand_send_budget(setup):
    proactive, push, original, settings = setup
    quiet_begins = 22 * 3600
    keys = device_keys()
    expected = set()
    for index in range(13):
        quiet = index < 10
        session = proactive.chats.create("a", original["character_id"], f"session-{index}")
        policy = {**settings, "quiet_start": 22 * 60, "quiet_end": 8 * 60} if quiet else settings
        proactive.set_policy("a", session["id"], 0, **policy)
        for device in range(5):
            endpoint = f"https://fcm.googleapis.com/fcm/send/fixture-{index}-{device}"
            push.register("a", session["id"], endpoint, *keys)
            if not quiet:
                expected.add(endpoint)
        due = quiet_begins - 1 if quiet else quiet_begins + 1
        proactive.schedule("a", session["id"], 1, "message", "event", "fixture", due, now=100)

    assert proactive.deliver_due(now=quiet_begins - 1) == 10
    assert proactive.deliver_due(now=quiet_begins + 1) == 3
    received = []

    class Sender:
        def send(self, endpoint, p256dh, auth, tag):
            received.append(endpoint)
            return 201

    for count in (12, 15, 15):
        push.deliver(Sender(), now=quiet_begins + 1)
        assert len(received) == count
    assert set(received) == expected


def test_unregister_and_revocation_prevent_queued_push(setup):
    proactive, push, session, settings = setup
    identity = session["id"]
    endpoint = "https://fcm.googleapis.com/fcm/send/fixture"
    keys = device_keys()
    record = push.register("a", identity, endpoint, *keys)
    with pytest.raises(CharacterNotFoundError):
        push.unregister("other", identity, record["id"])
    proactive.schedule("a", identity, 1, "message", "event", "fixture", 101, now=100)
    proactive.deliver_due(now=101)
    push.unregister("a", identity, record["id"])
    assert not push.has_due(101)
    push.register("a", identity, endpoint, *keys)
    proactive.set_policy("a", identity, 1, **{**settings, "enabled": False})
    assert not push.has_due(101)
    assert len(proactive.inbox("a")) == 1
    proactive.set_policy("a", identity, 2, **settings)
    assert not push.registered("a", identity)


def test_browser_push_http_owner_and_endpoint_validation(setup, monkeypatch):
    proactive, _, session, settings = setup
    owner = "a"
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: {"user_id": owner}
    app.dependency_overrides[repository] = lambda: proactive.chats
    path = f"/api/character-chats/{session['id']}/browser-push"
    public_key, auth = device_keys()
    payload = {"endpoint": "https://fcm.googleapis.com/fcm/send/fixture", "p256dh": public_key, "auth": auth}
    with TestClient(app) as client:
        monkeypatch.delenv("CHARACTER_WEB_PUSH_PRIVATE_KEY", raising=False)
        assert client.get(path).json() == {"public_key": None, "subscription_ids": []}
        assert client.post(path, json=payload).status_code == 503
        monkeypatch.setenv("CHARACTER_WEB_PUSH_PRIVATE_KEY", encoded((1).to_bytes(32, "big")))
        monkeypatch.setenv("CHARACTER_WEB_PUSH_SUBJECT", "mailto:test@example.invalid")
        assert client.post(path, json={**payload, "endpoint": "https://127.0.0.1/fixture"}).status_code == 422
        proactive.set_policy(owner, session["id"], 1, **{**settings, "enabled": False})
        proactive.set_policy(owner, session["id"], 2, **settings)
        assert client.post(path, json={**payload, "policy_revision": 1}).status_code == 409
        assert client.get(path).json()["subscription_ids"] == []
        assert client.post(path, json={**payload, "policy_revision": 3}).status_code == 201
        response = client.post(path, json=payload)
        assert response.status_code == 201
        identity = response.json()["id"]
        assert client.get(path).json()["subscription_ids"] == [identity]
        owner = "other"
        assert client.get(path).status_code == 404
        assert client.post(path, json=payload).status_code == 404
        assert client.delete(f"{path}/{identity}").status_code == 404
        owner = "a"
        assert client.delete(f"{path}/{identity}").status_code == 200
        assert client.get(path).json()["subscription_ids"] == []


@pytest.mark.parametrize("endpoint", [
    "http://fcm.googleapis.com/fcm/send/fixture", "https://127.0.0.1/fixture",
    "https://fcm.googleapis.com@127.0.0.1/fixture", "https://fcm.googleapis.com.example.org/fixture",
    "https://fcm.googleapis.com:8443/fixture",
])
def test_endpoint_validation_rejects_non_provider_authorities(endpoint):
    with pytest.raises(ValueError):
        validate_endpoint(endpoint)


def test_web_push_encrypts_generic_payload_and_disallows_redirects(monkeypatch):
    monkeypatch.setenv("CHARACTER_WEB_PUSH_PRIVATE_KEY", encoded((1).to_bytes(32, "big")))
    monkeypatch.setenv("CHARACTER_WEB_PUSH_SUBJECT", "mailto:test@example.invalid")
    config = WebPushConfig.from_env()
    endpoint = "https://fcm.googleapis.com/fcm/send/fixture"
    tag = "f" * 32
    calls = []

    def capture(client, method, address, **kwargs):
        assert not client.trust_env
        assert method == "POST" and address == endpoint
        assert kwargs["allow_redirects"] is False
        headers = {key.lower(): value for key, value in kwargs["headers"].items()}
        assert headers["topic"] == tag
        assert headers["content-encoding"] == "aes128gcm"
        assert headers["authorization"].startswith("vapid ")
        assert tag.encode() not in kwargs["data"]
        calls.append(address)
        return SimpleNamespace(status_code=201, text="", headers={})

    monkeypatch.setattr(requests.Session, "request", capture)
    assert config.send(endpoint, *device_keys(), tag).status == 201
    assert calls == [endpoint]
    with _PushSession() as session, pytest.raises(ValueError):
        session.post("https://127.0.0.1/private")


@pytest.mark.parametrize("proxy", ["", "http://proxy.test:8080", "https://proxy.test"])
def test_push_transport_only_uses_explicit_proxy(monkeypatch, proxy):
    monkeypatch.setenv("HTTPS_PROXY", "http://ambient.test:8123")
    monkeypatch.setenv("CHARACTER_WEB_PUSH_PROXY", proxy)
    calls = []

    def capture(client, request, **kwargs):
        assert kwargs["verify"] is True
        calls.append(dict(kwargs["proxies"]))

    monkeypatch.setattr(requests.Session, "send", capture)
    with _PushSession() as session:
        session.post("https://fcm.googleapis.com/fcm/send/fixture")
    assert calls == [{"https": proxy} if proxy else {}]


@pytest.mark.parametrize("proxy", ["proxy.test", "http://proxy.test:bad", "https://proxy.test/path"])
def test_invalid_push_proxy_never_falls_back_to_direct(monkeypatch, proxy):
    monkeypatch.setenv("CHARACTER_WEB_PUSH_PROXY", proxy)
    with pytest.raises(ValueError, match="^Invalid CHARACTER_WEB_PUSH_PROXY$"):
        _PushSession()
