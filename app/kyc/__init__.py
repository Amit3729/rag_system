"""
app/kyc: conversational KYC form filling.

    schema.py     field types and field format (no app imports)
    agent.py      KYCAgent: asks one field at a time, parses replies with an LLM
    api.py        client for the bank KYC API (HTTP or MCP)
    mcp_server.py MCP tools that proxy the bank API
    demo_bank.py  fake bank API used by default (uvicorn app.kyc.demo_bank:app --port 8001)

Nothing is imported here, so `app.kyc.schema` can be used without loading settings.
"""
