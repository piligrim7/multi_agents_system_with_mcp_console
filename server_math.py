# server_math.py
from pydantic import BaseModel, Field
from mcp.server.fastmcp import FastMCP

mcp = FastMCP(name="MathServer")

class MathInput(BaseModel):
    a: float = Field(..., description="Первое число")
    b: float = Field(..., description="Второе число")

@mcp.tool(
    name="add_numbers",
    description="Сложить два числа и вернуть результат"
)
def add_numbers(a: float, b: float) -> float:
    data = MathInput(a=a, b=b)
    return data.a + data.b

@mcp.tool(
    name="multiply_numbers",
    description="Умножить два числа и вернуть результат"
)
def multiply_numbers(a: float, b: float) -> float:
    data = MathInput(a=a, b=b)
    return data.a * data.b

if __name__ == "__main__":
    mcp.run(transport="stdio")
