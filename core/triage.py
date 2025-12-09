from typing import Optional, Any
from core.models import PatientContext, TriageResult, TriageLevel
from specialties.base import SpecialtyModel, SpecialtyRuler
from utils.parsing import _age_str_to_months
from specialties.fever.model import FeverModel
from specialties.fever.ruler import FeverRuler
# from specialties.respiratory.model import RespiratoryModel
# from specialties.respiratory.ruler import RespiratoryRuler
# from specialties.cardiology.model import CardiologyModel
# from specialties.cardiology.ruler import CardiologyRuler
# (...)


class RBTriageEngine:
    def __init__(self, extractor: Any):
        self.extractor = extractor
        
        # Registry: maps specialty name -> (ModelClass, RulerClass)
        self.specialty_registry: dict[str, tuple[type[SpecialtyModel], type[SpecialtyRuler]]] = {
            "fever": (FeverModel, FeverRuler),
            # "respiratory": (RespiratoryModel, RespiratoryRuler),
            # ... other specialties
        }
    
    def identify_specialties(self, reason_text: str) -> list[str]:
        """
        Identify which specialty applies to this case.
        Start with simple keyword matching, can be ML-based or agentic later.
        """
        reason_lower = reason_text.lower()
        
        # Simple keyword matching (improve with ML/NLP later)
        specialties = []
        if any(kw in reason_lower for kw in ['fever', 'temperature', 'hot']):
            specialties.append('fever')
        elif any(kw in reason_lower for kw in ['chest pain', 'palpitation', 'heart']):
            specialties.append('cardiology')
        elif any(kw in reason_lower for kw in ['cough', 'breathing', 'dyspnea']):
            specialties.append('respiratory')
        
        return specialties
    
    def _triage_specialty(
        self,
        specialty_name: str,
        patient_ctx: PatientContext,
        reason_text: str
    ) -> tuple[TriageResult, dict]:
        """Execute triage for a single specialty"""
        
        try:
            # 1. Get the model and ruler classes from registry
            model_class, ruler_class = self.specialty_registry[specialty_name]
            
            # 2. Extract structured data using the specialty model
            extracted_json = model_class.run_ie_extractor(
                reason=reason_text,
                extractor=self.extractor
            )
            
            # 3. Validate and instantiate the model
            specialty_model = model_class.validate_ie_result(extracted_json)
            
            # 4. Create ruler with patient context and extracted model
            ruler = ruler_class(patient_ctx=patient_ctx, model=specialty_model)
            
            # 5. Apply triage rules
            return ruler.apply_triage(), specialty_model.model_dump()
            
        except KeyError:
            return TriageResult(
                level=TriageLevel.UNMATCHED,
                reason=f"Unknown specialty: {specialty_name}",
                specialty=specialty_name
            ), {}
        except Exception as e:
            # Log the error appropriately
            return TriageResult(
                level=TriageLevel.UNMATCHED,
                reason=f"Error processing {specialty_name}: {str(e)}",
                specialty=specialty_name
            ), {}
    
    def triage_patient(
        self,
        age_str: str,
        reason_text: str,
        sex: Optional[str] = None,
    ) -> tuple[list[TriageResult], list[dict]]:
        """Main entry point for triaging a patient."""
        
        # 1. Create patient context
        patient_ctx = PatientContext(
            age_str=age_str,
            age_months=_age_str_to_months(age_str),
            sex=sex,
            reason_for_consultation=reason_text
        )
        
        # 2. Identify relevant specialties
        # specialty_names = self.identify_specialties(reason_text)
        
        # if not specialty_names:
        #     return [TriageResult(
        #         level=TriageLevel.UNMATCHED,
        #         reason="Unable to identify appropriate specialty",
        #         specialty="unknown"
        #     )], [{}]
        specialty_names = ['fever']
        
        # 3. Process each specialty
        results = []
        ie_results = []
        for specialty_name in specialty_names:
            result, extracted_json = self._triage_specialty(
                specialty_name=specialty_name,
                patient_ctx=patient_ctx,
                reason_text=reason_text
            )
            results.append(result)
            ie_results.append(extracted_json)
        
        return results, ie_results