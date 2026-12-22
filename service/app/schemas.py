from pydantic import BaseModel, ConfigDict, Field


class CarRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    brand: str = Field(min_length=1, max_length=100)
    year: int = Field(ge=1886, le=2100, strict=True)
    km_driven: int = Field(ge=0, le=1000000, strict=True)
    fuel: str = Field(min_length=1, max_length=50)
    transmission: str = Field(min_length=1, max_length=50)


class PredictionResponse(BaseModel):
    price: float
    model_group: str
    model_version: str