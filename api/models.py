"""Pydantic request and response models for NovaLake Core API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=10000)
    use_cache: bool = True


class ColumnInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    type: str = Field(..., description="INT64, DOUBLE, STRING, BOOL, or DATE")
    nullable: bool = True


class CreateTableRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    columns: list[ColumnInput] = Field(..., min_length=1)
    primary_key: str | None = None
    partition_by: str | None = None


class InsertRowsRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(..., min_length=1, max_length=5000)


class CreateMVRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    sql: str = Field(..., min_length=1, max_length=4000)
