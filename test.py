from core.triage import TriageSystem

def main():
    """Example usage of the triage system"""
    
    # Initialize system
    triage_system = TriageSystem()
    
    # Register fever specialty
    from specialties.fever.model import FeverModel
    from specialties.fever.rules import FeverRuler
    
    triage_system.register_specialty('fever', FeverModel, FeverRuler())
    
    # Triage a patient
    results = triage_system.triage_patient(
        age_str="18 months",
        reason_text="Child has had fever for 2 days with lethargy",
        sex="Male"
    )
    for spec_result in results:
        print(f"Specialty: {spec_result.specialty}")
        print(f"Triage Level: {spec_result.level}")
        print(f"Reason: {spec_result.reason}")
        print(f"Confidence: {spec_result.confidence}")


if __name__ == "__main__":
    main()