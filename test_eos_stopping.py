import torch
from transformers import AutoTokenizer
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

def test_eos_stopping():
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained('fredzzp/open-dcoder-0.5B', trust_remote_code=True)
    model = Qwen2ForCausalLM.from_pretrained('fredzzp/open-dcoder-0.5B', torch_dtype=torch.bfloat16, trust_remote_code=True)
    model = model.cuda().eval()
    
    # Test with a shorter prompt that should generate EOS quickly
    prompt = "Hello world!"
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.cuda()
    
    generation_config = MDMGenerationConfig(
        mask_token_id=tokenizer.mask_token_id,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=50,
        steps=64,
        temperature=0.5,
        top_k=50,
        alg='origin',
        num_return_sequences=1,
        return_dict_in_generate=True,
        early_stopping=True
    )
    
    print("Testing with shorter prompt...")
    print("Input:", tokenizer.decode(input_ids[0]))
    
    with torch.no_grad():
        outputs = model.diffusion_generate(
            inputs=input_ids,
            generation_config=generation_config
        )
    
    prompt_len = input_ids.shape[1]
    generated_ids = outputs.sequences[0][prompt_len:]
    generated_tokens = tokenizer.convert_ids_to_tokens(generated_ids)
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    print("Generated tokens:", generated_tokens)
    print("Generated text:", repr(generated_text))
    print("Has EOS in output?", tokenizer.eos_token_id in generated_ids)

if __name__ == "__main__":
    test_eos_stopping()