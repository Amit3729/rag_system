import json
import mimetypes
import os

import requests
from fastmcp import FastMCP

mcp = FastMCP("kyc_backend")
MCP_FILE_MARKER = "__mcp_file_path__"


@mcp.tool()
def fetch_kyc_schema(api_endpoint: str, headers: dict) -> str:
    resp = requests.get(api_endpoint, headers=headers, timeout=10)
    resp.raise_for_status()
    return json.dumps(resp.json())


def _normalise_form_value(value):
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value)


def _prepare_submit_headers(headers: dict) -> dict:
    cleaned_headers = dict(headers or {})
    for header_name in list(cleaned_headers):
        if header_name.lower() == "content-type":
            cleaned_headers.pop(header_name)
    return cleaned_headers


def _prepare_multipart_form(data: dict) -> tuple[list[tuple[str, object]], list[object]]:
    multipart_data = []
    opened_files = []
    for key, value in (data or {}).items():
        if isinstance(value, dict) and isinstance(value.get(MCP_FILE_MARKER), str):
            file_path = value[MCP_FILE_MARKER]
            if not os.path.isfile(file_path):
                raise ValueError(f"Missing upload file for field '{key}': {file_path}")
            filename = str(value.get("filename") or os.path.basename(file_path) or key)
            content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
            file_handle = open(file_path, "rb")
            opened_files.append(file_handle)
            multipart_data.append((key, (filename, file_handle, content_type)))
            continue
        if hasattr(value, "read"):
            filename = os.path.basename(getattr(value, "name", key)) or key
            content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
            multipart_data.append((key, (filename, value, content_type)))
            continue
        if isinstance(value, (bytes, bytearray)):
            multipart_data.append((key, (f"{key}.bin", bytes(value), "application/octet-stream")))
            continue
        if (
            isinstance(value, (tuple, list))
            and 2 <= len(value) <= 4
            and isinstance(value[0], str)
            and (hasattr(value[1], "read") or isinstance(value[1], (str, bytes, bytearray)))
        ):
            multipart_data.append((key, tuple(value)))
            continue
        multipart_data.append((key, (None, _normalise_form_value(value))))
    return multipart_data, opened_files


def _parse_response_body(resp: requests.Response) -> dict:
    try:
        return resp.json()
    except ValueError:
        return {"status_code": resp.status_code, "text": resp.text}


@mcp.tool()
def submit_kyc_form(api_endpoint: str, headers: dict, data: dict) -> str:
    multipart_data, opened_files = _prepare_multipart_form(data)
    try:
        resp = requests.post(
            api_endpoint,
            headers=_prepare_submit_headers(headers),
            files=multipart_data,
            timeout=10,
        )
        backend_response = _parse_response_body(resp)
        if resp.status_code >= 400:
            message = backend_response.get("message") or backend_response.get("detail") or json.dumps(backend_response)
            raise ValueError(f"KYC submit failed ({resp.status_code}): {message}")
        return json.dumps({"status": "submitted", "backend_response": backend_response})
    finally:
        for file_handle in opened_files:
            try:
                file_handle.close()
            except Exception:
                pass


if __name__ == "__main__":
    mcp.run()
