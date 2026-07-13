"""Deterministic validators (SPEC §16) and the FakeAdapter."""

from __future__ import annotations

from llm_token_router.adapters import FakeAdapter
from llm_token_router.adapters.base import AdapterResponse
from llm_token_router.contracts.request import CanonicalRequest, Message, TaskSpec
from llm_token_router.validators import JsonParseValidator, RequiredFieldsValidator


def test_json_parse_validator() -> None:
    ok = JsonParseValidator().validate('{"a": 1}')
    assert ok.ok and not ok.hard_failure

    bad = JsonParseValidator().validate("not json")
    assert not bad.ok and bad.hard_failure


def test_required_fields_validator() -> None:
    v = RequiredFieldsValidator(["title", "body"])
    assert v.validate('{"title": "t", "body": "b"}').ok
    result = v.validate('{"title": "t"}')
    assert not result.ok and result.hard_failure
    assert "body" in result.detail


def _request(text: str = "hello world") -> CanonicalRequest:
    return CanonicalRequest(
        request_id="r",
        messages=[Message(role="user", content=text)],
        task=TaskSpec(family="f", operation="op"),
    )


def test_fake_adapter_is_deterministic_and_records_calls() -> None:
    adapter = FakeAdapter()
    r1 = adapter.generate("m1", _request())
    r2 = adapter.generate("m1", _request())
    assert r1 == r2
    assert r1.model_id == "m1"
    assert r1.input_tokens == 2  # "hello world"
    assert adapter.calls == [("m1", "hello world"), ("m1", "hello world")]


def test_fake_adapter_scripted_response() -> None:
    scripted = AdapterResponse(model_id="m1", content="canned", output_tokens=1)
    adapter = FakeAdapter(scripted={"m1": scripted})
    assert adapter.generate("m1", _request()).content == "canned"


def test_fake_adapter_satisfies_protocol() -> None:
    from llm_token_router.adapters.base import ModelAdapter

    assert isinstance(FakeAdapter(), ModelAdapter)
