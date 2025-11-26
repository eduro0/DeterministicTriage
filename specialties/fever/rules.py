from ..base import SpecialtyRuler
from .model import FeverModel
from core.models import TriageResult, TriageLevel


class FeverRuler(SpecialtyRuler[FeverModel]):
    """Triage rules for fever cases"""
    
    @property
    def specialty_name(self) -> str:
        return "fever"
    
    def apply_triage(self, model: FeverModel) -> TriageResult:
        """Apply deterministic fever triage rules"""
        
        # URGENT: sepsis signs
        if model.has_sepsis_signs:
            return TriageResult(
                level=TriageLevel.URGENT,
                reason="fever with sepsis signs",
                specialty=self.specialty_name
            )
        
        # URGENT: neonate
        if model.is_neonate:
            return TriageResult(
                level=TriageLevel.URGENT,
                reason="neonate with fever",
                specialty=self.specialty_name
            )
        
        # URGENT: immunosuppressed
        if model.immunosuppressed:
            return TriageResult(
                level=TriageLevel.URGENT,
                reason="fever with vulnerable condition",
                specialty=self.specialty_name
            )
        
        # URGENT: suspected tropical disease
        if model.recent_tropical_travel_flag:
            return TriageResult(
                level=TriageLevel.URGENT,
                reason="fever with suspected tropical disease",
                specialty=self.specialty_name
            )
        
        # URGENT: long duration
        duration = model.fever_duration_days
        if duration is not None and duration > 7:
            return TriageResult(
                level=TriageLevel.URGENT,
                reason="fever for more than 7 days",
                specialty=self.specialty_name
            )
        
        # Age-based rules
        age_months = model.patient_context.age_months
        
        if age_months is not None and age_months < 24:
            if duration is not None and duration > 1:
                return TriageResult(
                    level=TriageLevel.MODERATE,
                    reason="fever in child < 2 yrs for more than one day",
                    specialty=self.specialty_name
                )
            if duration is not None and duration <= 1:
                return TriageResult(
                    level=TriageLevel.MILD,
                    reason="fever in child < 2 yrs for one day or less",
                    specialty=self.specialty_name
                )
        
        if age_months is not None and age_months >= 24:
            if duration is not None and duration > 3:
                return TriageResult(
                    level=TriageLevel.MODERATE,
                    reason="fever in child over 2 yrs for more than 3 days",
                    specialty=self.specialty_name
                )
            if duration is not None and duration <= 3:
                return TriageResult(
                    level=TriageLevel.MILD,
                    reason="fever in child over 2 yrs for 3 days or less",
                    specialty=self.specialty_name
                )
        
        # Fallback
        return TriageResult(
            level=TriageLevel.UNMATCHED,
            reason="insufficient information for triage",
            specialty=self.specialty_name
        )