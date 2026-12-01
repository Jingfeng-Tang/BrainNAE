import os
import sys
import torch
from torch import Tensor
from transformers import AutoTokenizer, AutoModel


found_dir = None
for root, dirs, files in os.walk('/kaggle/input'):
    if 'concept_dataset.py' in files:
        found_dir = root
        break

if found_dir:
    print(f"Dictionary file found at: {found_dir}")
    sys.path.append(found_dir)
    from concept_dataset import aal116_en as concept_bd_dict
else:
    try:
        from concept_dataset import aal116_en as concept_bd_dict

        print("Loaded concept_dataset.py successfully.")
    except ImportError:
        raise ImportError("Could not find concept_dataset.py. Please verify the file path.")



def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def get_detailed_instruct(task_description: str, query: str) -> str:
    
    return f'Instruct: {task_description}\nQuery: {query}'



def generate_and_save_qwen3_embeddings():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_path = '/kaggle/working/qwen3_brain_embeddings.pt'

    print("Preparing to extract and save offline Qwen3 features...")

    model_name = "Qwen/Qwen3-Embedding-8B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    
    model = AutoModel.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )
    model.eval()

    
    cache = {
        'normal': {},
        'abnormal': {}
    }

    region_names = list(concept_bd_dict.keys())
    task_prompt = "Identify whether the described brain region pathology is normal or abnormal."

    print(f"\nEncoding text features for {len(region_names)} brain regions. Please wait...")

    with torch.no_grad():
        for i, key in enumerate(region_names):
            text_pair = concept_bd_dict[key]
            if len(text_pair) != 2:
                continue

            text_normal = get_detailed_instruct(task_prompt, text_pair[0])
            text_abnormal = get_detailed_instruct(task_prompt, text_pair[1])

            
            inputs_n = tokenizer(text_normal, return_tensors='pt', padding=True, truncation=True, max_length=512).to(
                device)
            outputs_n = model(**inputs_n)
            vec_n = last_token_pool(outputs_n.last_hidden_state, inputs_n['attention_mask'])

            
            inputs_a = tokenizer(text_abnormal, return_tensors='pt', padding=True, truncation=True, max_length=512).to(
                device)
            outputs_a = model(**inputs_a)
            vec_a = last_token_pool(outputs_a.last_hidden_state, inputs_a['attention_mask'])

            
            cache['normal'][key] = vec_n.detach().cpu().half()
            cache['abnormal'][key] = vec_a.detach().cpu().half()

            if (i + 1) % 20 == 0:
                print(f"  Processed {i + 1} / {len(region_names)} brain regions...")

    
    torch.save(cache, save_path)
    print("\n" + "=" * 60)
    print("Offline feature cache generated successfully!")
    print(f"Saved to: {save_path}")
    print(f"Feature dimension: {cache['normal'][region_names[0]].shape}")
    print("=" * 60)


if __name__ == '__main__':
    generate_and_save_qwen3_embeddings()
