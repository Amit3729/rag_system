"""
app/kyc/api.py

Client for the bank KYC API. By default it talks to the fake demo bank in
app/kyc/demo_bank.py (KYC_API_BASE=http://localhost:8001). With USE_MCP=true,
form fetches and submissions go through the MCP server in app/kyc/mcp_server.py.
"""
import asyncio
import json
import os
import queue
import threading
import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from app.core.config import settings
from app.kyc.schema import TYPE_ADDRESS, TYPE_LAND_AREA, UPLOAD_TYPES, field_meta

USE_MCP = settings.USE_MCP
MCP_SERVER_ARGS = ["app/kyc/mcp_server.py"]
MCP_FILE_MARKER = "__mcp_file_path__"


def _run_async(awaitable_factory):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable_factory())

    result_queue: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)

    def _runner() -> None:
        try:
            result_queue.put((True, asyncio.run(awaitable_factory())))
        except Exception as exc:
            result_queue.put((False, exc))

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    ok, payload = result_queue.get()
    thread.join()

    if ok:
        return payload
    raise payload


def _url(path: str) -> str:
    base = settings.KYC_API_BASE
    if not base:
        raise ValueError("KYC_API_BASE is not set. For the demo bank use http://localhost:8001")
    return f"{base.rstrip('/')}/{path.lstrip('/')}"


def _headers() -> dict:
    return {"Authorization": f"Bearer {settings.KYC_API_TOKEN}"}


def _transform_form_response(data: dict) -> dict:
    """Bank form ({"fields": [<field>, ...]}) -> {"fields": {key: meta}} for the agent."""
    if not isinstance(data, dict) or not isinstance(data.get("fields"), list):
        raise ValueError(f"Unexpected KYC form shape: {data}")
    fields = {field["key"]: field_meta(field) for field in data["fields"] if field.get("key")}
    if not fields:
        raise ValueError(f"No fields in KYC form: {data}")
    return {"fields": fields}


# ── Banks ──────────────────────────────────────────────────────────────

def list_banks() -> list[dict]:
    """[{"id": "1", "name": "Demo Savings Bank"}, ...]"""
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(_url("banks"), headers=_headers())
        resp.raise_for_status()
        return resp.json()


# ── Form schema ────────────────────────────────────────────────────────

async def _fetch_via_mcp_async(bank_id: str):
    server_params = StdioServerParameters(command="python", args=MCP_SERVER_ARGS)
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "fetch_kyc_schema",
                arguments={"api_endpoint": _url(f"forms/{bank_id}"), "headers": _headers()},
            )
            return result.content[0].text if result.content else None


def _fetch_via_mcp(bank_id: str):
    raw = _run_async(lambda: _fetch_via_mcp_async(bank_id))
    if not raw:
        raise ValueError("Empty response from MCP tool fetch_kyc_schema")
    data = json.loads(raw) if isinstance(raw, str) else raw
    return _transform_form_response(data)


def _fetch_http(bank_id: str):
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(_url(f"forms/{bank_id}"), headers=_headers())
        resp.raise_for_status()
        return _transform_form_response(resp.json())


def fetch_kyc_schema(bank_id: str = "1"):
    if USE_MCP:
        return _fetch_via_mcp(bank_id)
    return _fetch_http(bank_id)


# ── Submit ─────────────────────────────────────────────────────────────

def _build_form_data(collected: dict, schema_fields: dict) -> tuple[dict, dict]:
    form_data: dict = {}
    files: dict     = {}

    for key, value in collected.items():
        if value in (None, ""):
            continue

        field_type = schema_fields.get(key, {}).get("type")
        if field_type == TYPE_ADDRESS:
            continue  # stored as <key>_province / _district / _municipality

        if field_type in UPLOAD_TYPES:
            path = str(value)
            if os.path.isfile(path):
                files[key] = open(path, "rb")
            else:
                form_data[key] = path
        elif field_type == TYPE_LAND_AREA and isinstance(value, dict):
            form_data[key] = json.dumps(value, ensure_ascii=False)
        elif isinstance(value, (list, dict)):
            form_data[key] = json.dumps(value, ensure_ascii=False)
        else:
            form_data[key] = str(value)

    return form_data, files


def _build_mcp_submit_payload(form_data: dict, files: dict) -> dict:
    payload = dict(form_data)
    for key, file_handle in files.items():
        file_path = file_handle.name if hasattr(file_handle, "name") else str(file_handle)
        payload[key] = {
            MCP_FILE_MARKER: file_path,
            "filename": os.path.basename(file_path) or key,
        }
    return payload


def _normalize_submit_response(data: dict) -> dict:
    if not isinstance(data, dict):
        return {"success": False, "raw_response": data}

    backend_response = data.get("backend_response")
    if isinstance(backend_response, dict):
        return backend_response
    return data


async def _submit_via_mcp_async(form_data: dict, files: dict, bank_id: str):
    """Submit via MCP server using multipart."""
    # File entries are tagged so the MCP server can reopen them and send
    # actual multipart file bytes instead of plain path strings.
    payload = _build_mcp_submit_payload(form_data, files)

    server_params = StdioServerParameters(command="python", args=MCP_SERVER_ARGS)
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "submit_kyc_form",
                arguments={
                    "api_endpoint": _url(f"submissions/{bank_id}"),
                    "headers": _headers(),
                    "data": payload,
                },
            )
            raw = result.content[0].text if result.content else "{}"
            return _normalize_submit_response(json.loads(raw))


def submit_kyc_form(data: dict, bank_id: str = "1", schema: dict | None = None) -> dict:
    schema_fields = (schema or {}).get("fields", {})
    form_data, files = _build_form_data(data, schema_fields)

    try:
        if USE_MCP:
            return _run_async(lambda: _submit_via_mcp_async(form_data, files, bank_id))

        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                _url(f"submissions/{bank_id}"),
                headers=_headers(),
                data=form_data,
                files=files if files else None,
            )
            resp.raise_for_status()
            return _normalize_submit_response(resp.json())
    finally:
        for fh in files.values():
            try:
                fh.close()
            except Exception:
                pass


# ── View ───────────────────────────────────────────────────────────────

def _format_kyc_details(data: dict) -> str:
    submissions = data.get("submissions") or []
    if not submissions:
        return "No KYC submitted yet. Say 'kyc' to start."

    lines = [""]
    for submission in submissions:
        lines.append(f"  【 {submission.get('bank_name')} · {submission.get('submitted_at')} 】")
        for label, value in (submission.get("values") or {}).items():
            lines.append(f"    {label}: {value if value not in (None, '') else '—'}")
        lines.append("")
    return "\n".join(lines)


def get_kyc_details() -> str:
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(_url("submissions/latest"), headers=_headers())
        resp.raise_for_status()
        return _format_kyc_details(resp.json())
