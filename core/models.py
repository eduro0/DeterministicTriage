from __future__ import annotations
from typing import Optional, Any, Literal
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class TriageLevel(str, Enum):
    """Standardized triage levels"""
    URGENT = "Urgent"
    MODERATE = "Moderate"
    MILD = "Mild"
    UNMATCHED = "Unmatched"


class TriageResult(BaseModel):
    """Standardized triage output"""
    level: TriageLevel
    reason: str
    specialty: str
    confidence: float = 1.0  # For future ML integration
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: dict[str, Any] = Field(default_factory=dict)
    extraction_raw: str = ""  # Raw extraction output for debugging


class PatientContext(BaseModel):
    """Common patient information across all specialties"""
    age_str: str
    age_months: Optional[int] = None
    sex: Optional[str] = None
    reason_for_consultation: str
    
    class Config:
        extra = "allow"  # Allow additional fields
    
    @property
    def is_neonate(self) -> bool:
        """Check if patient is a neonate (0-28 days)"""
        return self.age_months is not None and self.age_months <= 1
