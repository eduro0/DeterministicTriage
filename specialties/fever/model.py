from ..base import SpecialtyModel
from .icl import FEVER_EXTRACTION_TEMPLATE, FEVER_ICL_EXAMPLES
from core.models import PatientContext
from utils.parsing import _safe_bool, _parse_time_str, _safe_float, _duration_2_days, _temp_2_celcius
from typing import Optional, Any


class FeverModel(SpecialtyModel):
    """Fever-specific clinical model"""
    
    # Quantitative fields
    fever_duration_days: Optional[float] = None
    temperature_celsius: Optional[float] = None

    # Symptom flags
    lethargy: bool = False
    irritability: bool = False
    non_blanching_rash: bool = False
    cold_extremities: bool = False
    pale_skin: bool = False
    weak_pulses: bool = False
    immunosuppressed: bool = False
    recent_tropical_travel_flag: bool = False

    @classmethod
    def get_extraction_template(cls) -> str:
        return FEVER_EXTRACTION_TEMPLATE
    
    @classmethod
    def get_icl_examples(cls) -> list[dict[str,str]]:
        return FEVER_ICL_EXAMPLES
    
    def validate_for_triage(self) -> bool:
        """Check if we have minimum required data, case specific"""
        return (
            self.patient_context.age_months is not None and self.fever_duration_days is not None 
        )
    
    @property
    def has_poor_perfusion(self) -> bool:
        return any([self.cold_extremities, self.pale_skin, self.weak_pulses])

    @property
    def has_sepsis_signs(self) -> bool:
        return any([
            self.lethargy, self.irritability, 
            self.non_blanching_rash, self.has_poor_perfusion
        ])

    @property
    def is_neonate(self) -> bool:
        return self.patient_context.age_months is not None and self.patient_context.age_months <= 2

    def populate_from_extraction(self, extracted_data: dict[str, Any]) -> None:
        """Implementation of abstract method"""
        if not extracted_data:
            return
        
        self.extracted_entities = dict(extracted_data)
        
        # Duration
        if dur_json := extracted_data.get("fever_duration"):
            if dur_json['quantity'] and dur_json['time_unit']:
                self.fever_duration_days = _duration_2_days(dur_json['quantity'], dur_json['time_unit'].lower())
        
        # Temperature
        if temp_json := extracted_data.get("temperature"):
            if temp_json['degrees'] and temp_json['temp_unit']:
                self.temperature_celsius = _temp_2_celcius(temp_json['degrees'], temp_json['temp_unit'].lower())
        
        # Symptom flags
        sym_flags = extracted_data.get("symptoms_presence_flag", {}) or {}
        bool_map = {
            "lethargy": "lethargy",
            "irritability": "irritability",
            "non_blanching_rash": "non_blanching_rash",
            "cold_extremities": "cold_extremities",
            "pale_skin": "pale_skin",
            "weak_pulses": "weak_pulses",
            "immunosuppressed": "immunosuppressed",
        }
        
        for temp_key, raw_val in sym_flags.items():
            val = _safe_bool(raw_val)
            setattr(self, bool_map[temp_key], val)
        
        # Travel flag
        if rt := extracted_data.get("recent_tropical_travel_flag"):
            self.recent_tropical_travel_flag = _safe_bool(rt)