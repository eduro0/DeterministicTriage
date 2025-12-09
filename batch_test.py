from core.triage import RBTriageEngine
from guidance.models import Transformers
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm
import argparse

trans_name = "/gpfs/projects/bsc14/erodrig/hub/models--Helsinki-NLP--opus-mt-es-en/snapshots/c96e2c5399ebfae4fc43d9669556b9afa74bb69d"
tok = AutoTokenizer.from_pretrained(trans_name)
model = AutoModelForSeq2SeqLM.from_pretrained(trans_name)

def translate(text: str) -> str:
    batch = tok(text, return_tensors="pt")
    out = model.generate(**batch, max_new_tokens=100)
    return tok.decode(out[0], skip_special_tokens=True)

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Triage patient data with optional translation')
    parser.add_argument('--translate', action='store_true', 
                        help='Translate Spanish text to English before triage')
    args = parser.parse_args()
    
    models = {
        'phi_4': "/gpfs/projects/bsc14/erodrig/hub/models--microsoft--Phi-4-mini-instruct/snapshots/5a149550068a1eb93398160d8953f5f56c3603e9",
        'bio_mistral_7b': "/gpfs/projects/bsc14/erodrig/hub/models--BioMistral--BioMistral-7B/snapshots/9a11e1ffa817c211cbb52ee1fb312dc6b61b40a5",
    }
    extractor = Transformers(models['bio_mistral_7b'])
    triage_engine = RBTriageEngine(extractor)
    
    lay_df = pd.read_csv('data/lay_es.csv')
    fev_lay_df = lay_df[lay_df['reason'].apply(lambda x: 'fiebre' in x.lower())]
    
    # Translate if flag is set
    if args.translate:
        print("Translation enabled - translating text to English...")
        fev_lay_df['reason_en'] = [
            translate(text) for text in tqdm(fev_lay_df['reason'], desc="Translating")
        ]
        reason_col = 'reason_en'
        output_file = 'results/fever_lay_es_translated_results.csv'
    else:
        print("Translation disabled - using original Spanish text...")
        reason_col = 'reason'
        output_file = 'results/fever_lay_es_results.csv'
    
    # Run triage
    results = []
    for _, row in tqdm(fev_lay_df.iterrows(), total=len(fev_lay_df), desc="Triage"):
        res = triage_engine.triage_patient(
            age_str=row['age'],
            reason_text=row[reason_col],
            sex=row['gender']
        )
        results.append(res)
    
    fev_lay_df[['result', 'ie_result']] = results
    fev_lay_df.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    main()