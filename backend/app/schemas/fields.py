"""Field types matching the database columns, so a bad value is a 422 here
instead of a constraint error (a 500) there."""
from decimal import Decimal
from typing import Annotated

from pydantic import Field

Money = Annotated[Decimal, Field(ge=0, max_digits=10, decimal_places=2)]
Percentage = Annotated[Decimal, Field(ge=0, le=100, decimal_places=2)]
Temperature = Annotated[Decimal, Field(ge=-90, le=70)]
Stock = Annotated[int, Field(ge=0, le=1_000_000_000)]
LeadTimeDays = Annotated[int, Field(ge=0, le=365)]
Label = Annotated[str, Field(max_length=100)]
