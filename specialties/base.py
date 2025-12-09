from abc import ABC, abstractmethod
from typing import Optional, TypeVar, Any, Generic
from pydantic import BaseModel, Field

from core.models import PatientContext
from core.triage import TriageResult

T = TypeVar('T', bound='SpecialtyModel')


class SpecialtyModel(BaseModel, ABC):
    """Base class for all specialty-specific models"""
    @classmethod
    def get_model_instructions(cls) -> str:
        """
        Recursively extracts field names and descriptions from a Pydantic model
        to create a comprehensive system prompt guide, handling nested models.
        """
        schema = cls.model_json_schema()
        properties = schema.get("properties", {})
        
        instructions = []
        
        for field_name, props in properties.items():
            desc = props.get("description", "No specific description provided.")
            
            # 1. Check for nested Pydantic Model reference
            # This checks if the field is a reference to another definition in the schema
            ref = props.get("$ref")
            
            if ref:
                # Extract the definition name from the reference (e.g., '#/definitions/FeverDuration')
                def_name = ref.split("/")[-1]
                
                # Find the actual definition of the nested model
                nested_props = schema.get("definitions", {}).get(def_name, {}).get("properties", {})
                
                # Start the instruction block for the nested model
                instructions.append(f"- **{field_name}** (Object: {desc}):")
                
                # 2. Add instructions for the nested model's fields
                for nested_field_name, nested_props_data in nested_props.items():
                    nested_desc = nested_props_data.get("description", "No specific description provided.")
                    # Indent the nested field instructions for clarity
                    instructions.append(f"  - **{nested_field_name}**: {nested_desc}")
                
            else:
                # 3. Handle simple, non-nested fields
                instructions.append(f"- **{field_name}**: {desc}")

        return "\n".join(instructions)
    
    @classmethod
    def validate_ie_result(cls: type[T], res_json_str: str) -> T:
        return cls.model_validate_json(res_json_str)
    
    @classmethod
    @abstractmethod
    def run_ie_extractor(cls: type[T], reason: str, extractor: Any) -> str:
        """Run the information extraction process for this specialty"""
        pass

class SpecialtyRuler(ABC, Generic[T]): # abstract and generic
    """Base class for specialty-specific triage rules"""
    specialty_name: str  # Declare as class attribute

    def __init__(self, patient_ctx: PatientContext, model: T):
        self.patient_ctx = patient_ctx
        self.model = model
        
    @abstractmethod
    def apply_triage(self) -> TriageResult:
        """Apply triage rules and return result"""
        pass