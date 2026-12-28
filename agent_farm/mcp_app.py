"""Single MCPServer instance, so tool modules can register without cycles."""

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("agent-farm")
