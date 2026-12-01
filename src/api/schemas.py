"""HTTP 与 MCP 共用的请求、响应数据模型。"""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """流式接口沿用原请求契约。"""

    question: str = Field(..., min_length=1, max_length=200, description="用户问题")


class Vehicle(BaseModel):
    """本轮结构化车型过滤条件。"""

    brand: str = Field(..., min_length=1, max_length=32)
    model: str = Field(..., min_length=1, max_length=64)
    year: str | None = Field(default=None, max_length=16)


class AskRunRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=200, description="用户问题")
    run_id: str = Field(..., min_length=1, max_length=64)
    vehicle: Vehicle | None = None
    required_doc_types: list[str] = Field(default_factory=list)


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=200, description="用户问题")
    run_id: str = Field(..., min_length=1, max_length=64)
    vehicle: Vehicle | None = None
    top_k: int = Field(default=5, ge=1, le=5)


class StopRequest(BaseModel):
    run_id: str = Field(..., min_length=1, max_length=64)


class Source(BaseModel):
    page: int
    chapter: str
    section: str
    text: str
    brand: str = ""
    model: str = ""
    doc_type: str = ""
    score: float | None = None
    is_table: bool = False


class CoverageItem(BaseModel):
    brand: str
    model: str


class Coverage(BaseModel):
    found: list[CoverageItem]
    missing: list[CoverageItem]


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    grounded: bool
    coverage: Coverage


class RetrieveResponse(BaseModel):
    sources: list[Source]
    vehicle_options: list[Vehicle]

class StopResponse(BaseModel):
    run_id: str
    status: str


class ListVehiclesResponse(BaseModel):
    vehicles: list[Vehicle]
