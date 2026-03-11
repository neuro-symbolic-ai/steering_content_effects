from transformers import AutoModelForCausalLM, AutoTokenizer
import os
from huggingface_hub import login
def init_language_model(model_name= "meta-llama/Llama-2-7b-hf", token=None, disable_ssl=False, device="cuda"):

    if token:
        login(token=token)  
    else:
        login()

    if disable_ssl:
        os.environ['CURL_CA_BUNDLE'] = ''

    # Load model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",  
        device_map=device    # Automatically loads to GPU if available
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        padding_side='left',
        truncation_side="left")
    
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    tokenizer.pad_token = tokenizer.eos_token
    model.to(device)

    return model, tokenizer
