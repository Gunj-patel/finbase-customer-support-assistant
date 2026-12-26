
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(
        ...,
        pattern="^(user|assistant)$"
    )
    content: str = Field(
        ...,
        min_length=1,
        max_length=4000
    )


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Customer's latest question"
    )
    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=10,
        description="Recent conversation messages"
    )


class Source(BaseModel):
    source_id: int
    document: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
