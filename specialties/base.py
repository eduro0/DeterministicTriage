from abc import ABC, abstractmethod
from typing import Optional, TypeVar, Any, Generic
from pydantic import BaseModel, Field

from core.models import PatientContext
from core.triage import TriageResult

T = TypeVar('T', bound='SpecialtyModel')


class SpecialtyModel(BaseModel, ABC):
    """Base class for all specialty-specific models"""
    
    # Common fields
    patient_context: PatientContext
    source_text: Optional[str] = None
    extracted_entities: dict[str, Any] = Field(default_factory=dict)
    
    @abstractmethod
    def populate_from_extraction(self, extracted_data: dict[str, Any]) -> None:
        """Populate model fields from extractor output"""
        pass
    
    @classmethod
    @abstractmethod
    def get_extraction_template(cls) -> str:
        """Return the JSON template for this specialty"""
        pass

    @classmethod
    @abstractmethod
    def get_icl_examples(cls) -> list[dict[str,str]]:
        """Return the JSON template for this specialty"""
        pass
    
    @abstractmethod
    def validate_for_triage(self) -> bool:
        """Check if model has sufficient data for triage"""
        pass

class SpecialtyRuler(ABC, Generic[T]):
    """Base class for specialty-specific triage rules"""
    
    @abstractmethod
    def apply_triage(self, model: T) -> TriageResult:
        """Apply triage rules and return result"""
        pass
    
    @property
    @abstractmethod
    def specialty_name(self) -> str:
        """Return the name of this specialty"""
        pass