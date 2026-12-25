from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Customer's question"
    )


class Source(BaseModel):
    source_id: int
    document: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]