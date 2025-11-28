import json, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from typing import Optional
import json
import os

from utils.parsing import _boolify_strings_rec

def get_model_loc(model_size: int):
    snapshot_loc = f"/gpfs/projects/bsc14/erodrig/hub/models--numind--NuExtract-2.0-{model_size}B/snapshots/"
    snapshot_dir = os.listdir(snapshot_loc)[0]
    return snapshot_loc + snapshot_dir

class Extractor:
    def __init__(
            self,
            model_size: int = 2,
            batch_size: int = 1, 
            max_length: int = 10_000, 
            max_new_tokens: int = 4_000
    ):
        model_name = get_model_loc(model_size)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            device_map="auto",                 
            dtype=torch.bfloat16,       
            low_cpu_mem_usage=True,
            trust_remote_code=True
        ).eval()

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
        
        self.batch_size = batch_size
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.pad_token_id=getattr(self.tokenizer, "eos_token_id", None)


    # input preparation: go from messages list, template and icl examples, to a tokenized set of messages
    @staticmethod
    def format_prompt(text: str, icl_context: str) -> list[dict]:
        inf_text = icl_context + f" Context:\n{text}"
        return [
            {
                "role": "system",
                "content": "You are MedNuExtract, an medical information extraction tool created by NuMind." # explore possibilities of changing the system settings
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": inf_text}]
            }
        ]

    def construct_messages(self, text: str, template: str, examples: Optional[list[dict]]=None) -> list[dict]:
        """
        Construct the individual NuExtract message texts, prior to chat template formatting.
        """
        # add few-shot examples if needed
        if examples is not None and len(examples) > 0:
            icl = "# Examples:\n"
            for row in examples:
                example_input = row['input']
                
                icl += f"## Input:\n{example_input}\n## Output:\n{row['output']}\n"
        else:
            icl = ""
            
        try:
            indented_template = json.dumps(json.loads(template), indent=4)
        except json.JSONDecodeError as e:
            raise ValueError(f"Template has wrong format:\n{e}")

        icl_context = f"""# Template:\n{indented_template}\n{icl}"""
        return self.format_prompt(text, icl_context)


    def prepare_inputs(self, messages: list[dict]):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )


    def infer(self, messages: list[dict]) -> str:
        with torch.no_grad():
            inputs = self.prepare_inputs(messages) 
            encodings = self.tokenizer(
                inputs,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=self.max_length
            ).to(self.model.device)

            generated_ids = self.model.generate(
                input_ids=encodings["input_ids"],
                attention_mask=encodings.get("attention_mask", None),
                max_new_tokens=self.max_new_tokens,
                use_cache=False,
                pad_token_id=getattr(self.tokenizer, "eos_token_id", None)
            )

            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(encodings.input_ids, generated_ids)
            ]

            response_list = self.tokenizer.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )
        return response_list[0] # current implementation only considers one extraction at a time
    
    def predict_NuExtract(self, text: str, template: str, examples: Optional[list[dict[str, str]]]=None) -> tuple[Optional[dict], str]:
        """
        Extract structured information from texts using NuExtract model
        
        Args:
            text: a text string to extract from
            template: JSON template defining extraction schema
            
        Returns:
            dictionary with extracted information
        """
        messages = self.construct_messages(text, template, examples)
        raw_response = self.infer(messages)

        try:
            parsed_response = json.loads(raw_response)
        except json.JSONDecodeError:
            print("Extractor response didn't parse correctly")
            return None, raw_response
        
        return _boolify_strings_rec(parsed_response, template), raw_response