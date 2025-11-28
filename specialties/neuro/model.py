from ..base import SpecialtyModel
from .icl import NEURO_EXTRACTION_TEMPLATE, NEURO_ICL_EXAMPLES
from core.models import PatientContext
from utils.parsing import _safe_bool, _duration_2_min
from typing import Optional, Any


class NeuroModel(SpecialtyModel):
    """Neuro-specific clinical data model"""
    
    # Quantitative fields
    seizure: bool = False
    seizure_ep_duration_minutes: Optional[float] = None
    seizure_ep_ct: Optional[int] = None

    headache_severity: Optional[str] = None

    # meningitis_signs
    neck_stiffness: bool = False
    bulging_fontanelle: bool = False
    petechiae: bool = False # when accompanied by fever

    # urgent consciousness sings
    decreased_consciousness: bool = False
    diminished_response: bool = False
    high_irritability: bool = False
    high_somnolence: bool = False
    ataxia: bool = False
    gait_disturbance: bool = False

    # sudden characteristics
    mental_state: bool = False
    difficulty_speaking: bool = False
    sensation_loss: bool = False
    mobility_loss: bool = False

    # other symptoms
    fever: bool = False
    seizure_history: bool = False
    tingling: bool = False
    numbness: bool = False
    dizziness: bool = False
    vertigo: bool = False
    smell_loss: bool = False
    involuntary_tics: bool = False
    sleep_disorder: bool = False

    @classmethod
    def get_extraction_template(cls) -> str:
        return NEURO_EXTRACTION_TEMPLATE
    
    @classmethod
    def get_icl_examples(cls) -> list[dict[str,str]]:
        return NEURO_ICL_EXAMPLES
    
    def validate_for_triage(self) -> bool:
        """Check if we have minimum required data, case specific"""
        return (
            self.patient_context.age_months is not None 
        )
    
    @property
    def febrile_petechiae(self) -> bool:
        return self.fever and self.petechiae
    
    @property
    def has_meningitis(self) -> bool:
        return any([self.neck_stiffness, self.bulging_fontanelle, self.febrile_petechiae])

    @property
    def non_urgent_seizure(self) -> bool:
        if self.seizure_ep_duration_minutes is None or self.seizure_ep_ct is None:
            return False # this should be the case, we just use as fallback. In another version, I want to somehow cascade this missing information to the decoder models in order to aid their question proposing
        return (self.seizure_ep_duration_minutes < 5 and self.seizure_ep_ct == 'single') and (self.fever or self.seizure_history)

    @property
    def has_sudden_changes(self) -> bool:
        return any([
            self.mental_state, self.difficulty_speaking, 
            self.sensation_loss, self.mobility_loss
        ])
    
    @property
    def urgent_neur_sign(self) -> bool:
        return any([
            self.decreased_consciousness, self.diminished_response, 
            self.high_irritability, self.high_somnolence, 
            self.ataxia, self.gait_disturbance
        ])
    
    @property
    def moderate_neur_sign(self) -> bool:
        return any([
            self.dizziness, self.vertigo, 
            (self.headache_severity == 'moderate')
        ])
    
    @property
    def mild_neur_sign(self) -> bool:
        return any([
            self.involuntary_tics, self.sleep_disorder,
            (self.headache_severity == 'mild')
        ])
    
    @property
    def isolated_paresthesia(self) -> bool: # to be set at the end, assume isolation if none of the previous flags are called
        return self.tingling or self.numbness
    
    @property
    def mild_neurological_disorders(self) -> bool:
        return any([
            (self.headache_severity == 'mild'), self.smell_loss, 
            self.involuntary_tics, self.sleep_disorder
        ])

    def populate_from_extraction(self, extracted_data: dict[str, Any]) -> None:
        """Implementation of abstract method"""
        if not extracted_data:
            return
        
        self.extracted_entities = dict(extracted_data)
        
        # Duration
        if seizure_json := extracted_data.get("seizures"):
            if ep_json := seizure_json.get("episodes_duration"):
                if (qt:=ep_json.get("quantity")) and (unit:=ep_json.get("time_unit")):
                    self.seizure_ep_duration_minutes = _duration_2_min(qt, unit.lower())
                    self.seizure = True
            
            if ep_ct:=seizure_json.get('episodes_quantity'):
                self.seizure_ep_ct = ep_ct
                self.seizure = True
        
        if headache := extracted_data.get("headache"):
            if sev:=headache.get('severity'):
                self.headache_severity = sev

        ### BOOLEAN ASSOCIATION
        # meningitis flags
        men_flags = extracted_data.get("meningitis_signs", {})
        men_att_map = {
            "neck_stiffness": "neck_stiffness",
            "bulging_fontanelle": "bulging_fontanelle",
            "petechiae": "petechiae"
        }
        for extraction_key, cls_key in men_att_map.items(): 
            val = _safe_bool(men_flags.get(extraction_key))
            setattr(self, cls_key, val)

        # sudden change flags
        sudd_flags = extracted_data.get("sudden_change", {})
        sudd_att_map = {
            "mental_state": "mental_state",
            "difficulty_speaking": "difficulty_speaking",
            "sensation_loss": "sensation_loss",
            "mobility_loss": "mobility_loss"
        }
        for extraction_key, cls_key in sudd_att_map.items(): 
            val = _safe_bool(sudd_flags.get(extraction_key))
            setattr(self, cls_key, val)
        
        # general flags
        general_map = {
            "decreased_consciousness": "decreased_consciousness",
            "diminished_response": "diminished_response",
            "high_irritability": "high_irritability",
            "high_somnolence": "high_somnolence",
            "ataxia": "ataxia",
            "gait_disturbance": "gait_disturbance",
            "fever": "fever",
            "seizure_history": "seizure_history",
            "tingling": "tingling",
            "numbness": "numbness",
            "dizziness": "dizziness",
            "vertigo": "vertigo",
            "smell_loss": "smell_loss",
            "involuntary_tics": "involuntary_tics",
            "sleep_disorder": "sleep_disorder"
        }
        
        for extraction_key, cls_key in general_map.items(): 
            val = _safe_bool(extracted_data.get(extraction_key))
            setattr(self, cls_key, val)