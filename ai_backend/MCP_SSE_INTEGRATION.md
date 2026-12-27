# MCP SSE Integration Guide

## Overview

The MCP (Model Context Protocol) client now connects to an external MCP server via HTTP Server-Sent Events (SSE) at `http://127.0.0.1:4154/sse`.

## Architecture

```
┌─────────────────┐         HTTP POST          ┌─────────────────┐
│                 │  ────────────────────────>  │                 │
│  MCP Client     │                             │  MCP Server     │
│  (Python)       │  <────────────────────────  │  (Port 4154)    │
│                 │    SSE Response Stream      │                 │
└─────────────────┘                             └─────────────────┘
```

## Installation

```bash
# Install MCP dependencies
pip install -r requirements_mcp.txt

# Or install directly
pip install httpx>=0.27.0
```

## Configuration

The MCP client is configured in `app/modules/agents/orchestrators/mcp/mcp_client.py`:

```python
_MCP_SSE_URL = "http://127.0.0.1:4154/sse"
_REQUEST_TIMEOUT = 30.0  # seconds
```

To change the endpoint:

```python
# Option 1: Environment variable (recommended)
import os
MCP_SSE_URL = os.getenv("MCP_SSE_URL", "http://127.0.0.1:4154/sse")

# Option 2: Direct initialization
client = MCPClient(sse_url="http://your-server:port/sse")
```

## Usage

### 1. List Available Tools

```python
from app.modules.agents.orchestrators.mcp.mcp_client import MCPClient

client = MCPClient()

# Get tool catalog
tools = await client.list_tools()
print(f"Available tools: {len(tools)}")

for tool in tools:
    print(f"- {tool['name']}: {tool['description']}")
```

### 2. Call a Single Tool

```python
# Call weather tool
result = await client.call_tool(
    name="get_weather",
    args={"city": "London"}
)
print(result)
# Output: {"city": "London", "temperature_c": 15, "description": "Cloudy", ...}
```

### 3. Call Multiple Tools in Parallel

```python
# Execute multiple tools
tool_calls = [
    {"name": "get_weather", "args": {"city": "London"}},
    {"name": "get_stock_price", "args": {"symbol": "AAPL"}},
    {"name": "web_search", "args": {"query": "AI news"}},
]

results = await client.call_tools_parallel(tool_calls)

for result in results:
    print(f"{result['tool']}: {result['duration_ms']}ms")
    print(f"Result: {result['result']}")
```

### 4. Close the Client

```python
# Always close when done
await client.close()
```

## JSON-RPC Protocol

The client uses JSON-RPC 2.0 over HTTP:

### Request Format

```json
{
  "jsonrpc": "2.0",
  "id": 1234567890,
  "method": "tools/call",
  "params": {
    "name": "get_weather",
    "arguments": {
      "city": "London"
    }
  }
}
```

### Response Format

```json
{
  "jsonrpc": "2.0",
  "id": 1234567890,
  "result": {
    "content": [
      {
        "type": "text",
        "text": "{\"city\": \"London\", \"temperature_c\": 15}"
      }
    ]
  }
}
```

### Error Response

```json
{
  "jsonrpc": "2.0",
  "id": 1234567890,
  "error": {
    "code": -32600,
    "message": "Invalid request"
  }
}
```

## API Endpoints

### POST /sse

Main endpoint for all MCP operations.

**Methods:**

1. **tools/list** - Get available tools
   ```json
   {
     "jsonrpc": "2.0",
     "id": 1,
     "method": "tools/list",
     "params": {}
   }
   ```

2. **tools/call** - Execute a tool
   ```json
   {
     "jsonrpc": "2.0",
     "id": 2,
     "method": "tools/call",
     "params": {
       "name": "get_weather",
       "arguments": {"city": "London"}
     }
   }
   ```

## Integration with Agent Workflows

The MCP client integrates seamlessly with existing agent workflows:

```python
# In autogen_orchestrator.py
from app.modules.agents.orchestrators.mcp.mcp_client import MCPClient

# Replace local tool execution with MCP
mcp_client = MCPClient()

# Instead of:
# result = await asyncio.to_thread(func, **args)

# Use:
result = await mcp_client.call_tool(tool_name, args)
```

## Logging

The client provides comprehensive logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Logs include:
# - MCP_REQUEST: method=%s params=%s
# - MCP_RESPONSE: status=%d data=%s
# - MCP_LIST_TOOLS: returned %d tools
# - MCP_CALL_TOOL: success | name=%s | result_type=json
# - MCP_PARALLEL: completed %d/%d tools
```

## Error Handling

The client handles errors gracefully:

```python
try:
    result = await client.call_tool("invalid_tool", {})
except Exception as e:
    print(f"Error: {e}")
    # Output: MCP error: Tool not found
```

All tool calls return error envelopes on failure:

```python
{
  "status": "error",
  "error": "Connection refused"
}
```

## Testing

### Test MCP Server Connection

```bash
# Test if server is running
curl -X POST http://127.0.0.1:4154/sse \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/list",
    "params": {}
  }'
```

### Test via Agent API

```bash
# Use MCP orchestrator
curl -X POST "http://localhost:8000/api/agents/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the weather in London?",
    "workflow": "smart_assistant",
    "orchestrator_type": "mcp",
    "max_steps": 5
  }'
```

## Performance

- **Connection**: New HTTP connection per request (stateless)
- **Timeout**: 30 seconds default
- **Parallel Execution**: Uses asyncio.gather for concurrent tool calls
- **Caching**: Not implemented (can be added via Redis)

## Production Considerations

### 1. Connection Pooling

```python
# Use persistent client
class MCPClientPool:
    def __init__(self):
        self._client = httpx.AsyncClient(
            timeout=30.0,
            limits=httpx.Limits(max_connections=100)
        )
```

### 2. Retry Logic

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def call_tool_with_retry(self, name: str, args: Dict[str, Any]) -> Any:
    return await self.call_tool(name, args)
```

### 3. Circuit Breaker

```python
from circuitbreaker import circuit

@circuit(failure_threshold=5, recovery_timeout=60)
async def call_tool_protected(self, name: str, args: Dict[str, Any]) -> Any:
    return await self.call_tool(name, args)
```

### 4. Monitoring

```python
from prometheus_client import Counter, Histogram

mcp_requests = Counter('mcp_requests_total', 'Total MCP requests', ['method', 'status'])
mcp_duration = Histogram('mcp_request_duration_seconds', 'MCP request duration')
```

## Troubleshooting

### Connection Refused

```
Error: MCP request failed: Connection refused
```

**Solution**: Ensure MCP server is running on port 4154:
```bash
# Check if server is running
netstat -an | findstr 4154

# Start MCP server
python mcp/server.py
```

### Timeout Errors

```
Error: MCP request failed: Timeout
```

**Solution**: Increase timeout or check server performance:
```python
client = MCPClient(timeout=60.0)  # 60 seconds
```

### Invalid JSON Response

```
Warning: MCP_CALL_TOOL: result_type=text
```

**Solution**: Ensure server returns valid JSON in content blocks.

## Migration from stdio to SSE

### Before (stdio)

```python
from mcp.client.stdio import stdio_client

async with stdio_client(params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        result = await session.call_tool(name, args)
```

### After (SSE)

```python
from app.modules.agents.orchestrators.mcp.mcp_client import MCPClient

client = MCPClient()
result = await client.call_tool(name, args)
await client.close()
```

## Summary

✅ **Implemented**:
- HTTP SSE transport
- JSON-RPC 2.0 protocol
- Parallel tool execution
- Comprehensive logging
- Error handling

🚀 **Ready for**:
- Production deployment
- Integration with existing workflows
- External MCP server connections

📝 **Next Steps**:
- Add connection pooling
- Implement retry logic
- Add circuit breaker
- Set up monitoring
