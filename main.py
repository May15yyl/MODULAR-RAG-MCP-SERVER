"""Run the actual MCP server; stdout is reserved for protocol traffic."""

def main() -> int:
    from src.mcp_server.server import main as serve
    return serve()

if __name__ == "__main__":
    raise SystemExit(main())
