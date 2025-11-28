from ..base import SpecialtyRuler
from .model import NeuroModel
from core.models import TriageResult, TriageLevel


class NeuroRuler(SpecialtyRuler[NeuroModel]):
    """Triage rules for fever cases"""
    
    @property
    def specialty_name(self) -> str:
        return "neurological"
    
    def apply_triage(self, model: NeuroModel) -> TriageResult:
        """Apply deterministic fever triage rules"""
        if model.urgent_neur_sign:
            return TriageResult(
                    level=TriageLevel.URGENT,
                    reason="urgent signs in neurological condition",
                    specialty=self.specialty_name
                )
        if model.has_meningitis:
            return TriageResult(
                    level=TriageLevel.URGENT,
                    reason="meningitis suspicion (neck stiffness, bulging fontanelle, petechiae fever)",
                    specialty=self.specialty_name
                )
        
        if model.has_sudden_changes:
            return TriageResult(
                    level=TriageLevel.URGENT,
                    reason="has sudden mental changes (mental_state, difficulty_speaking, sensation_loss, mobility_loss)",
                    specialty=self.specialty_name
                )
        if model.headache_severity=='severe':
            return TriageResult(
                    level=TriageLevel.URGENT,
                    reason="Severe headache (VAS >7)",
                    specialty=self.specialty_name
                )

        if model.seizure:
            if model.non_urgent_seizure:
                return TriageResult(
                    level=TriageLevel.MODERATE,
                    reason="seizure is <5 mins and fits one of these 2 contexts: patient is febrile or has a history of seizures",
                    specialty=self.specialty_name
                )
            else:
                return TriageResult(
                    level=TriageLevel.URGENT,
                    reason="seizure",
                    specialty=self.specialty_name
                )
            
        if model.moderate_neur_sign:
            return TriageResult(
                    level=TriageLevel.MODERATE,
                    reason="moderate sign (dizziness, vertigo or moderate headache)",
                    specialty=self.specialty_name
                )
        
        # assume isolation since none of the previous flags are called!!!!
        if model.isolated_paresthesia:
            return TriageResult(
                    level=TriageLevel.MODERATE,
                    reason="isolated paresthesia sign (tinglingh or numbness)",
                    specialty=self.specialty_name
                )
        
        if model.headache_severity == 'mild':
            return TriageResult(
                    level=TriageLevel.MILD,
                    reason="mild headache without other neurological symptoms",
                    specialty=self.specialty_name
                )
        
        if model.mild_neur_sign:
            return TriageResult(
                    level=TriageLevel.MILD,
                    reason="mild neurological signs (tics or sleep disorder)",
                    specialty=self.specialty_name
                )
        
        # Fallback
        return TriageResult(
            level=TriageLevel.UNMATCHED,
            reason="insufficient information for triage",
            specialty=self.specialty_name
        )