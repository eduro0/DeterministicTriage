FEVER_EXTRACTION_TEMPLATE = """{
    "fever_duration": {
        "quantity": "number",
        "time_unit": ["hour", "day", "week", "month"]
    },
    "temperature": {
        "degrees": "number",
        "temp_unit": ["celcius", "fahrenheit"]
    },
    "symptoms_presence_flag": {
        "lethargy": ["True", "False"],
        "irritability": ["True", "False"],
        "non_blanching_rash": ["True", "False"],
        "cold_extremities": ["True", "False"],
        "pale_skin": ["True", "False"],
        "weak_pulses": ["True", "False"],
        "immunosuppressed": ["True", "False"]
        },
    "recent_tropical_travel_flag": ["True", "False"]
}"""

FEVER_ICL_EXAMPLES = []

# FEVER_ICL_EXAMPLES = [
#     {
#         "input": "<text>",
#         "output": """<response json string>"""
#     }
# ]