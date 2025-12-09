from core.triage import RBTriageEngine
from guidance.models import Transformers
import json

def main():
    """Example usage of the triage system"""
    models = {
        'phi_4': "/gpfs/projects/bsc14/erodrig/hub/models--microsoft--Phi-4-mini-instruct/snapshots/5a149550068a1eb93398160d8953f5f56c3603e9",
        'bio_mistral_7b': "/gpfs/projects/bsc14/erodrig/hub/models--BioMistral--BioMistral-7B/snapshots/9a11e1ffa817c211cbb52ee1fb312dc6b61b40a5",
    }
    extractor = Transformers(models['phi_4'])
    triage_engine = RBTriageEngine(extractor)
    
    
    # Triage a patient
    results, ie_results = triage_engine.triage_patient(
        age_str="18 months",
        reason_text="He has had fever peaks (up to 39oC) for a month, especially at night, and has abdominal pain, urination discomfort, paleness, and a breath in his heart.",
        sex="Male"
    )
    for spec_result, spec_ie in zip(results, ie_results):
        print(f"Specialty: {spec_result.specialty}")
        print(f"Triage Level: {spec_result.level}")
        print(f"Reason: {spec_result.reason}")
        print(f"Confidence: {spec_result.confidence}")
        print(json.dumps(spec_ie, indent=4))


if __name__ == "__main__":
    main()