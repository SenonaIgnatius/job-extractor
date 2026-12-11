from typing import Optional, Literal
from pydantic import BaseModel, Field, model_validator


class JobPosting(BaseModel):
    job_title: str
    company: Optional[str] = None
    location: Optional[str] = None
    work_mode: Optional[Literal["onsite", "hybrid", "remote"]] = None
    employment_type: Optional[
        Literal["full_time", "part_time", "contract", "internship"]
    ] = None
    min_experience_years: Optional[int] = Field(default=None, ge=0, le=40)
    skills: list[str] = Field(default_factory=list)
    salary_min: Optional[int] = Field(default=None, ge=0)
    salary_max: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_salary_order(self):
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            raise ValueError("salary_min cannot exceed salary_max")
        return self
