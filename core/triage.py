from typing import Optional, Dict, Type
from core.extractor import Extractor
from core.models import PatientContext, TriageResult, TriageLevel
from specialties.base import SpecialtyModel, SpecialtyRuler
from utils.parsing import _age_str_to_months


class TriageSystem:
    """Main orchestrator for multi-specialty triage"""
    
    def __init__(self, extractor: Optional[Extractor] = None):
        self.extractor = extractor or Extractor()
        self.specialties: Dict[str, tuple[Type[SpecialtyModel], SpecialtyRuler]] = {}
        
    def register_specialty(
        self, 
        name: str, 
        model_class: Type[SpecialtyModel], 
        ruler: SpecialtyRuler
    ):
        """Register a new specialty for triage"""
        self.specialties[name] = (model_class, ruler)
    
    def identify_specialties(self, reason_text: str) -> set[str]:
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
        
        return set(specialties)
    
    def triage_specialty(
        self,
        patient_ctx: PatientContext,
        model_class: Type[SpecialtyModel],
        ruler: SpecialtyRuler
    ) -> TriageResult:
        
        # Extract information
        template = model_class.get_extraction_template()
        examples = model_class.get_icl_examples()
        extraction_results, raw_extraction = self.extractor.predict_NuExtract(
            text=patient_ctx.reason_for_consultation,
            template=template,
            examples=examples
        )
        
        # Create and populate specialty model
        specialty_model = model_class(
            patient_context=patient_ctx
        )
        
        if extraction_results:
            specialty_model.populate_from_extraction(extraction_results)
        
        # Validate sufficient data
        if not specialty_model.validate_for_triage():
            return TriageResult(
                level=TriageLevel.UNMATCHED,
                reason="Insufficient data extracted for triage",
                specialty=ruler.specialty_name,
                metadata={"extracted": specialty_model.extracted_entities}
            )
        
        # Apply triage rules
        result = ruler.apply_triage(specialty_model)
        result.metadata["model_data"] = specialty_model.model_dump()
        result.extraction_raw = raw_extraction

        return result
    
    def triage_patient(
        self,
        age_str: str,
        reason_text: str,
        sex: Optional[str] = None,
        specialties_subset: list[str] = []
    ) -> list[TriageResult]:
        """
        Main entry point for triaging a patient.
        
        Args:
            age_str: Age as string (e.g., "3 years", "18 months")
            reason_text: Chief complaint / reason for consultation
            sex: Patient sex (optional)
            specialty_override: Force a specific specialty (optional)
        
        Returns:
            A list with TriageResult with level, reason, and metadata for each specialty
        """
        
        # Create patient context
        patient_ctx = PatientContext(
            age_str=age_str,
            age_months=_age_str_to_months(age_str),
            sex=sex,
            reason_for_consultation=reason_text
        )
        
        # Identify specialty / specialties
        # specialty_names = set(specialties_override).union(self.identify_specialties(reason_text)) # for now, there isn't a specialty identification module
        if len(specialties_subset) > 0:
            specialty_names = set(specialties_subset).intersection(self.specialties) # for now, there isn't a specialty identification module
        else:
            specialty_names = self.specialties
        
        if not specialty_names:
            return [TriageResult(
                level=TriageLevel.UNMATCHED,
                reason="Unable to identify appropriate specialty",
                specialty="unknown"
            )]
        
        results = []
        for specialty_name in specialty_names:
            model_class, ruler = self.specialties[specialty_name]
            spec_result = self.triage_specialty(
                patient_ctx=patient_ctx,
                model_class=model_class,
                ruler=ruler
            )
            results.append(spec_result)

        return results