import os
import gc
import torch
import requests

NODE_IP = os.getenv("NODE_IP", "localhost")
ASSIGNED_GPU = os.getenv("ASSIGNED_GPU_ID", "0")

API_URL = f"http://{NODE_IP}:8080"
TEACHER_LLM_NAME = f"gpt-oss-120b-chat-gpu{ASSIGNED_GPU}"

def clear_vram(model=None):
    if model is not None:
        model.cpu()
        del model
    gc.collect()
    torch.cuda.empty_cache()
    
    offload_teacher_llm()

def offload_teacher_llm():
    response = requests.post(f"{API_URL}/api/models/unload/{TEACHER_LLM_NAME}")
    return response.status_code == 200

def chat(system_prompt, prompt) -> str:
    if API_URL is None:
        raise ValueError("LLM_API_ENDPOINT is not set in the environment variables.")

    headers = {"Content-Type": "application/json"}
    
    if system_prompt and prompt:
        
        payload = {
            "model": TEACHER_LLM_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
        }
    
    elif system_prompt:
        payload = {
            "model": TEACHER_LLM_NAME,
            "messages": [
                {"role": "system", "content": system_prompt}
            ]
        }
    elif prompt:
        payload = {
            "model": TEACHER_LLM_NAME,
            "messages": [
                {"role": "user", "content": prompt}
            ]
        }
    else:
        raise ValueError("At least one of system_prompt or prompt must be provided.")

    response = requests.post(f"{API_URL}/v1/chat/completions", headers=headers, json=payload)
    return response.json()['choices'][0]['message']['content']


def teacher_llm(prompt) -> str:
    return chat(system_prompt="", prompt=prompt)

def get_terminators(tokenizer) -> list:
    terminators = [tokenizer.eos_token_id]

    if "<|eot_id|>" in tokenizer.vocab:
        terminators.append(tokenizer.convert_tokens_to_ids("<|eot_id|>"))
    if "<|im_end|>" in tokenizer.vocab:
        terminators.append(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    if "<end_of_turn>" in tokenizer.vocab:
        terminators.append(tokenizer.convert_tokens_to_ids("<end_of_turn>"))

    return terminators