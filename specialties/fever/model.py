from ..base import SpecialtyModel
from utils.parsing import _duration_2_days, _temp_2_celcius
from typing import Optional, Any, Literal
from guidance import system, user, assistant, json as gen_json
from pydantic import BaseModel, Field, ConfigDict


## Still want to implement nested models, but not for now
class FeverDuration(BaseModel):
    quantity: float = Field(
        ge=0, 
        description="The numeric value representing how long the fever has lasted."
    )
    time_unit: Literal["hour", "day", "week", "month"] = Field(
        description="The unit of time associated with the duration quantity."
    )

class Temperature(BaseModel):
    degrees: float = Field(
        ge=30, # 86 ºF
        le=115, # 46 ºC
        description="The recorded body temperature value."
    )
    temp_unit: Literal["celcius", "fahrenheit"] = Field(
        description="The scale used for the temperature measurement."
    )

class FeverModel(SpecialtyModel):
    model_config = ConfigDict(extra="forbid")

    # # Nested Models
    # fever_duration: Optional[FeverDuration] = Field(
    #     default=None, 
    #     description="The total duration of the fever episode."
    # )
    # temperature: Optional[Temperature] = Field(
    #     default=None, 
    #     description="The specific temperature reading if available."
    # )

    fever_duration_quantity: Optional[float] = Field(
        ge=0, 
        description="The numeric value representing how long the fever has lasted."
    )
    
    fever_duration_time_unit: Optional[Literal["hour", "day", "week", "month"]] = Field(
        description="The unit of time associated with the duration quantity."
    )

    fever_temperature_degrees: float = Field(
        ge=30, # 86 ºF
        le=115, # 46 ºC
        description="The recorded body temperature value."
    )

    fever_temperature_unit: Literal["celcius", "fahrenheit"] = Field(
        description="The scale used for the temperature measurement."
    )
    
    lethargy: Optional[bool] = Field(
        default=None, 
        description="True if patient exhibits extreme tiredness or lack of energy."
    )
    irritability: Optional[bool] = Field(
        default=None, 
        description="True if patient (especially a child) is easily annoyed or angered."
    )
    non_blanching_rash: Optional[bool] = Field(
        default=None, 
        description="True if a rash is present that does not fade under pressure (glass test). Distinguish from generic rashes."
    )
    cold_extremities: Optional[bool] = Field(
        default=None, 
        description="True if patient reports abnormal cold in hands and feet despite the presence of fever."
    )
    pale_skin: Optional[bool] = Field(
        default=None, 
        description="True if skin appears unusually light or washed out (pallor)."
    )
    weak_pulses: Optional[bool] = Field(
        default=None, 
        description="True if peripheral pulses are difficult to palpate or thready."
    )
    immunosuppressed: Optional[bool] = Field(
        default=None, 
        description="True if patient has a compromised immune system (e.g., chemotherapy, steroids, HIV)."
    )
    recent_tropical_travel: Optional[bool] = Field(
        default=None, 
        description="True if patient has traveled to tropical regions recently."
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
    
    # @property
    # def fever_duration_days(self) -> Optional[float]:   
    #     if self.fever_duration is None:
    #         return None
    #     return _duration_2_days(
    #         self.fever_duration.quantity, 
    #         self.fever_duration.time_unit
    #     )

    # @property
    # def temperature_celcius(self) -> Optional[float]:
    #     if self.temperature is None:
    #         return None
    #     return _temp_2_celcius(
    #         self.temperature.degrees,
    #         self.temperature.temp_unit
    #     )

    @property
    def fever_duration_days(self) -> Optional[float]:   
        if self.fever_duration_quantity is None or self.fever_duration_time_unit is None:
            return None
        return _duration_2_days(
            self.fever_duration_quantity, 
            self.fever_duration_time_unit
        )
    
    @property
    def temperature_celcius(self) -> Optional[float]:
        if self.fever_temperature_degrees is None or self.fever_temperature_unit is None:
            return None
        return _temp_2_celcius(
            self.fever_temperature_degrees,
            self.fever_temperature_unit
        )
    
    @classmethod
    def run_ie_extractor(cls, reason: str, extractor: Any) -> str:
        reason = reason.strip()
        instruction_text = cls.get_model_instructions()

        with system():
            system_prompt = (
                "You are a doctor structuring fever cases into JSON.\n"
                f"Please follow these definitions for the fields:\n{instruction_text}\n\n"
            )
            extractor += system_prompt
        
        with user():
            user_prompt = (
                "Extract the following fever-related information from the patient's reason for consultation:\n"
                f"Case: {reason}\n"
                "Provide the output strictly in the specified JSON format."
            )
            extractor += user_prompt
        
        with assistant():
             extractor += gen_json(
                name="fever_extraction",
                schema=cls,
            )
        
        return extractor["fever_extraction"]