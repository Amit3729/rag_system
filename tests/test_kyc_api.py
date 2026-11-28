import asyncio
import importlib.util
from pathlib import Path
import tempfile

from app.kyc import api


def test_normalize_submit_response_unwraps_mcp_backend_payload() -> None:
    payload = {
        "status": "submitted",
        "backend_response": {
            "success": True,
            "message": "KYC submitted successfully",
        },
    }

    assert api._normalize_submit_response(payload) == {
        "success": True,
        "message": "KYC submitted successfully",
    }


def test_fetch_kyc_schema_works_inside_running_event_loop(monkeypatch) -> None:
    async def fake_fetch_via_mcp_async(bank_id: str):
        assert bank_id == "1"
        return {
            "bank_id": "1",
            "fields": [
                {
                    "key": "full_name",
                    "label": "Full Name",
                    "type": "text",
                    "required": True,
                    "hint": "Enter your full name",
                }
            ],
        }

    monkeypatch.setattr(api, "USE_MCP", True)
    monkeypatch.setattr(api, "_fetch_via_mcp_async", fake_fetch_via_mcp_async)

    async def _run_test():
        return api.fetch_kyc_schema(bank_id="1")

    result = asyncio.run(_run_test())

    assert result == {
        "fields": {
            "full_name": {
                "type": "text",
                "required": True,
                "label": "Full Name",
                "hint": "Enter your full name",
                "options": [],
                "follow_ups": None,
            }
        }
    }


def test_build_form_data_skips_address_parent_and_encodes_lists() -> None:
    schema_fields = {
        "permanent": {"type": "address"},
        "crops_grown": {"type": "multi_select"},
    }
    form_data, files = api._build_form_data(
        {"permanent": "x", "permanent_province": "3", "crops_grown": ["rice", "maize"], "empty": ""},
        schema_fields,
    )

    assert files == {}
    assert form_data == {"permanent_province": "3", "crops_grown": '["rice", "maize"]'}


def test_build_mcp_submit_payload_marks_file_uploads_with_file_marker() -> None:
    with tempfile.NamedTemporaryFile(suffix=".jpg") as fh:
        fh.write(b"fake-image")
        fh.flush()

        payload = api._build_mcp_submit_payload(
            {"full_name": "Hari"},
            {"id_photo": fh},
        )

        assert payload["full_name"] == "Hari"
        assert payload["id_photo"][api.MCP_FILE_MARKER] == fh.name
        assert payload["id_photo"]["filename"] == Path(fh.name).name


def test_mcp_server_prepare_multipart_form_reopens_marked_file() -> None:
    server_path = Path(__file__).resolve().parents[1] / "app" / "kyc" / "mcp_server.py"
    spec = importlib.util.spec_from_file_location("kyc_mcp_server_test_prepare", server_path)
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with tempfile.NamedTemporaryFile(suffix=".jpg") as fh:
        fh.write(b"fake-image")
        fh.flush()

        multipart_data, opened_files = module._prepare_multipart_form({
            "id_photo": {
                module.MCP_FILE_MARKER: fh.name,
                "filename": "id_card.jpg",
            },
            "full_name": "Hari",
        })

        try:
            assert multipart_data[0][0] == "id_photo"
            filename, file_handle, content_type = multipart_data[0][1]
            assert filename == "id_card.jpg"
            assert file_handle.read() == b"fake-image"
            assert content_type == "image/jpeg"
            assert multipart_data[1] == ("full_name", (None, "Hari"))
        finally:
            for file_handle in opened_files:
                file_handle.close()


def test_mcp_server_module_imports_without_name_collision() -> None:
    server_path = Path(__file__).resolve().parents[1] / "app" / "kyc" / "mcp_server.py"
    spec = importlib.util.spec_from_file_location("kyc_mcp_server_test", server_path)
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert hasattr(module, "mcp")
