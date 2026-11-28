import pytest

from app.chains.kyc_router import detect_kyc_intent


@pytest.mark.parametrize(
    ("message", "expected_intent"),
    [
        ("fill my kyc", "start"),
        ("start my kyc", "start"),
        ("kyc", "start"),
        ("view my kyc", "view"),
        ("show me my kyc", "view"),
        ("my kyc", "view"),
        ("kyc details", "view"),
        ("check my kyc status", "view"),
        ("demo savings bank", "none"),
    ],
)
def test_detect_kyc_intent_routes_messages_correctly(message: str, expected_intent: str) -> None:
    assert detect_kyc_intent(message)["intent"] == expected_intent
