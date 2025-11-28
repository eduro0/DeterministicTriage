NEURO_EXTRACTION_TEMPLATE = """{
    "seizures": {
        "episodes_quantity": ["single", "multiple"],
        "episodes_duration": {
            "quantity": "number",
            "time_unit": ["second", "minute", "hour"]
        }
    },
    "meningitis_signs":{
        "neck_stiffness": ["True", "False"], 
        "bulging_fontanelle": ["True", "False"], 
        "petechiae": ["True", "False"]
    },
    "headache":{
        "severity": ["mild", "moderate", "severe"]
    },
    "decreased_consciousness": ["True", "False"],
    "diminished_response": ["True", "False"],
    "high_irritability": ["True", "False"],
    "high_somnolence": ["True", "False"],
    "sudden_change": {
        "mental_state": ["True", "False"],
        "difficulty_speaking": ["True", "False"],
        "sensation_loss": ["True", "False"],
        "mobility_loss": ["True", "False"]
    },
    "ataxia": ["True", "False"],
    "gait_disturbance": ["True", "False"],
    "fever": ["True", "False"],
    "seizure_history": ["True", "False"],
    "tingling": ["True", "False"],
    "numbness": ["True", "False"],
    "dizziness": ["True", "False"],
    "vertigo": ["True", "False"],
    "smell_loss": ["True", "False"],
    "involuntary_tics": ["True", "False"],
    "sleep_disorder": ["True", "False"]

}"""

NEURO_ICL_EXAMPLES = []

# FEVER_ICL_EXAMPLES = [
#     {
#         "input": "<text>",
#         "output": """<response json string>"""
#     }
# ]