# Extracted from deepseek-ocr-3b-eval.ipynb
# This file contains all code cells from the notebook, ignoring Markdown.

# %% Cell 1
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# %% Cell 2
# %%capture
import os, re
if "COLAB_" not in "".join(os.environ.keys()):
#     !pip install unsloth
else:
    # Do this only in Colab notebooks! Otherwise use pip install unsloth
    import torch; v = re.match(r"[0-9]{1,}\.[0-9]{1,}", str(torch.__version__)).group(0)
    xformers = "xformers==" + ("0.0.33.post1" if v=="2.9" else "0.0.32.post2" if v=="2.8" else "0.0.29.post3")
#     !pip install --no-deps bitsandbytes accelerate {xformers} peft trl triton cut_cross_entropy unsloth_zoo
#     !pip install sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" hf_transfer
#     !pip install --no-deps unsloth
# !pip install transformers==4.56.2
# !pip install --no-deps trl==0.22.2
# !pip install jiwer scikit-learn
# !pip install einops addict easydict

# %% Cell 3
import os
import time
from huggingface_hub import snapshot_download

os.environ["HF_HUB_DISABLE_XET"] = "1"
from kaggle_secrets import UserSecretsClient
user_secrets = UserSecretsClient()
secret_value_0 = user_secrets.get_secret("HUGGINGFACEHUB_API_TOKEN")

os.environ["HUGGINGFACEHUB_API_TOKEN"] = secret_value_0


def download_model(repo_id, local_dir, retries=5):
    wait = 5
    for i in range(retries):
        try:
            snapshot_download(repo_id, local_dir=local_dir)
            print("Model loaded successfully")
            return
        except Exception as e:
            if "429" in str(e):
                print(f"❗ Rate limited, sleeping {wait}s before retry… (attempt {i+1}/{retries})")
                time.sleep(wait)
                wait *= 2
            else:
                print("❗ Download failed:", e)
                break

download_model("unsloth/DeepSeek-OCR", "deepseek_ocr")

# %% Cell 4
from datasets import Dataset, Features, Image as HFImage, Value
import json
import os
from sklearn.model_selection import train_test_split
from PIL import Image  # Pillow

# Define the root path
root = "/kaggle/input/uit-hwdb-line/data/UIT_HWDB_line"

def load_split_from_folder(root_folder, split_name, max_height=760):
    """
    Loads a specific split folder into a HF Dataset.
    Skips images whose height is bigger than `max_height`.
    """
    data = {"image": [], "label": []}
    target_folder = os.path.join(root_folder, split_name)
    
    if not os.path.exists(target_folder):
        print(f"Folder {target_folder} does not exist.")
        return None

    print(f"Loading data from {split_name} (max height = {max_height})...")
    skipped = 0
    total_found = 0

    # Iterate through class folders (1, 2, etc.)
    for class_dir in os.listdir(target_folder):
        class_dir_full = os.path.join(target_folder, class_dir)
        if not os.path.isdir(class_dir_full):
            continue
        
        label_json_path = os.path.join(class_dir_full, "label.json")
        if not os.path.isfile(label_json_path):
            continue
            
        with open(label_json_path, 'r', encoding='utf-8') as f:
            label_dict = json.load(f)
            
        for img_name, text in label_dict.items():
            img_path = os.path.join(class_dir_full, img_name)
            if not os.path.isfile(img_path):
                continue

            total_found += 1
            try:
                with Image.open(img_path) as im:
                    width, height = im.size  # (width, height)
            except Exception as e:
                # if image cannot be opened, skip it
                print(f"Warning: cannot open image {img_path}: {e}")
                skipped += 1
                continue

            if height > max_height:
                skipped += 1
                continue

            # keep the path (HF Image feature will decode later)
            data["image"].append(img_path)
            data["label"].append(text)

    print(f"Found {total_found} images; skipped {skipped} by size or error; kept {len(data['image'])}.")
    features = Features({
        "image": HFImage(),
        "label": Value("string")
    })
    
    return Dataset.from_dict(data, features=features)


# 2. Load Train Data (Full)
full_train_dataset = load_split_from_folder(root, "train_data", max_height=760)

if full_train_dataset is None:
    raise SystemExit("No dataset loaded; check dataset path.")

# 3. Split Train Data into Train (90%) and Validation (10%)
train_indices, val_indices = train_test_split(
    range(len(full_train_dataset)), 
    test_size=0.1, 
    random_state=42
)

train_dataset = full_train_dataset.select(train_indices)
val_dataset = full_train_dataset.select(val_indices)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")

# %% Cell 5
def load_test_from_folder(root_folder, split_name):
    """
    Loads a specific split folder into a HF Dataset.
    CRITICAL: Stores image PATHS as strings to prevent early PIL conversion.
    """
    data = {"image": [], "label": []}
    target_folder = os.path.join(root_folder, split_name)
    
    if not os.path.exists(target_folder):
        print(f"Folder {target_folder} does not exist.")
        return None

    print(f"Loading data from {split_name}...")
    
    # Iterate through class folders
    for class_dir in os.listdir(target_folder):
        class_dir_full = os.path.join(target_folder, class_dir)
        if not os.path.isdir(class_dir_full):
            continue
        
        label_json_path = os.path.join(class_dir_full, "label.json")
        if not os.path.isfile(label_json_path):
            continue
            
        with open(label_json_path, 'r', encoding='utf-8') as f:
            label_dict = json.load(f)
            
        for img_name, text in label_dict.items():
            img_path = os.path.join(class_dir_full, img_name)
            if os.path.isfile(img_path):
                data["image"].append(img_path)  # Store the path string
                data["label"].append(text)

    # Define features to treat 'image' as a simple string (path)
    features = Features({
        "image": Value("string"), 
        "label": Value("string")
    })
    
    return Dataset.from_dict(data, features=features)

test_dataset = load_test_from_folder(root, "test_data")
print(f"Test samples: {len(test_dataset)}")

# %% Cell 6
# Save an image that will not be used during training for evaluation purposes
train_dataset[1523]['image'].save("your_image.jpg")

# %% Cell 7
train_dataset[1523]['image']

# %% Cell 8
from unsloth import FastVisionModel # FastLanguageModel for LLMs
import torch
from transformers import AutoModel
import os
os.environ["UNSLOTH_WARN_UNINITIALIZED"] = '0'
# 4bit pre quantized models we support for 4x faster downloading + no OOMs.
fourbit_models = [
    "unsloth/Qwen3-VL-8B-Instruct-bnb-4bit", # Qwen 3 vision support
    "unsloth/Qwen3-VL-8B-Thinking-bnb-4bit",
    "unsloth/Qwen3-VL-32B-Instruct-bnb-4bit",
    "unsloth/Qwen3-VL-32B-Thinking-bnb-4bit",
] # More models at https://huggingface.co/unsloth

model, tokenizer = FastVisionModel.from_pretrained(
    "./deepseek_ocr",
    load_in_4bit = True, # Use 4bit to reduce memory use. False for 16bit LoRA.
    auto_model = AutoModel,
    trust_remote_code=True,
    unsloth_force_compile=True,
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for long context
)

# %% Cell 9
# prompt = "<image>\nFree OCR. "
prompt = "<image>\nFree OCR. "
image_file = 'your_image.jpg'
output_path = 'outputs'
# infer(self, tokenizer, prompt='', image_file='', output_path = ' ', base_size = 1024, image_size = 640, crop_mode = True, test_compress = False, save_results = False):

# Tiny: base_size = 512, image_size = 512, crop_mode = False
# Small: base_size = 640, image_size = 640, crop_mode = False
# Base: base_size = 1024, image_size = 1024, crop_mode = False
# Large: base_size = 1280, image_size = 1280, crop_mode = False

# Gundam: base_size = 1024, image_size = 640, crop_mode = True

res = model.infer(tokenizer, 
                  prompt=prompt, 
                  image_file=image_file, 
                  output_path = output_path, 
                  base_size = 1024, 
                  image_size = 1024, 
                  crop_mode=False, 
                  save_results = True, 
                  test_compress = False)

# %% Cell 10
import io
import contextlib
import os
import sys
from jiwer import cer
from tqdm import tqdm

# --- Fix for "Attention mask" warning ---
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --- Context Manager to suppress "BASE: torch.Size" prints ---
@contextlib.contextmanager
def suppress_stdout():
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

def compute_cer_on_dataset(model, tokenizer, dataset, limit=None):
    """
    Computes Character Error Rate.
    Expects dataset['image'] to be a file path string.
    """
    FastVisionModel.for_inference(model) 
    
    predictions = []
    references = []
    
    # If limit is applied, slice the dataset
    eval_data = dataset if limit is None else dataset.select(range(limit))
    
    print("Starting Evaluation...")
    
    # Define the dummy path where results will be saved
    dummy_path = "./inference_dump"
    # Ensure the directory exists
    os.makedirs(dummy_path, exist_ok=True)
    
    # The specific file where the model dumps the result
    result_file_path = os.path.join(dummy_path, "result.mmd")

    for sample in tqdm(eval_data):
        ground_truth = sample['label']
        image_path = sample['image'] # This is a path string
        if image_path == "/kaggle/input/uit-hwdb-line/data/UIT_HWDB_line/test_data/253/24.jpg":
            continue
        print(image_path)
        
        instruction = "<image>\nFree OCR. "
        
        # Ensure previous result file is removed to avoid reading stale data
        if os.path.exists(result_file_path):
            try:
                os.remove(result_file_path)
            except OSError:
                pass

        with suppress_stdout():
            model.infer(
                tokenizer, 
                prompt=instruction, 
                image_file=image_path, # Pass path string here
                base_size=1024, 
                image_size=1024, 
                crop_mode=False, 
                test_compress=False, 
                save_results=True,     # This must be True to generate the file
                output_path=dummy_path 
            )
        
        # --- Logic to read from the file ---
        pred_text = ""
        if os.path.exists(result_file_path):
            try:
                with open(result_file_path, 'r', encoding='utf-8') as f:
                    pred_text = f.read().strip()
            except Exception as e:
                print(f"Error reading result file for {image_path}: {e}")
                pred_text = ""
        else:
            print(f"Warning: No result file generated for image: {image_path}")
            pred_text = ""
        
        # Ensure ground_truth is a valid string
        if ground_truth is None:
            print(f"Warning: Ground truth is None for image: {image_path}")
            ground_truth = ""
        
        predictions.append(pred_text)
        references.append(ground_truth)
    
    # Calculate CER
    if len(references) > 0:
        error_rate = cer(references, predictions)
        print(f"\nCharacter Error Rate (CER): {error_rate:.4f}")
    else:
        print("\nNo data evaluated.")
        error_rate = 1.0
    
    
    return error_rate, predictions, references

# --- Run Baseline Evaluation ---
print(">>> Evaluating Baseline Model...")
baseline_cer, predictions, references = compute_cer_on_dataset(model, 
                                                               tokenizer, 
                                                               test_dataset, 
                                                               limit=None)

# %% Cell 11
# Save Results
import pandas as pd
results_baseline_df = pd.DataFrame({
    "Ground Truth": references,
    "Prediction": predictions
})
results_baseline_df.to_csv("ocr_baseline_results_comparison.csv", index=False)
print(results_baseline_df.head())

# %% Cell 12
train_dataset[1523]["label"]

# %% Cell 13
model = FastVisionModel.get_peft_model(
    model,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],

    r = 16,           # The larger, the higher the accuracy, but might overfit
    lora_alpha = 16,  # Recommended alpha == r at least
    lora_dropout = 0,
    bias = "none",
    random_state = 3407,
    use_rslora = False,  # We support rank stabilized LoRA
    loftq_config = None, # And LoftQ
    # target_modules = "all-linear", # Optional now! Can specify a list if needed
)

# %% Cell 14
instruction = "<image>\nFree OCR. "

def convert_to_conversation(sample):
    conversation = [
        {
            "role": "<|User|>",
            "content": instruction,
            "images": [sample['image']]
        },
        {
            "role": "<|Assistant|>",
            "content": sample["label"]
        },
    ]
    return {"messages": conversation}

# %% Cell 15
formatted_train_dataset = [convert_to_conversation(sample) for sample in train_dataset]
formatted_val_dataset = [convert_to_conversation(sample) for sample in val_dataset]

# %% Cell 16
formatted_train_dataset[0]

# %% Cell 17
from PIL import Image, ImageOps
import math
import torch
import io
import gc
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple
from torch.nn.utils.rnn import pad_sequence

from deepseek_ocr.modeling_deepseekocr import (
    format_messages,
    text_encode,
    BasicImageTransform,
    dynamic_preprocess,
)

@dataclass
class DeepSeekOCRDataCollator:
    tokenizer: Any
    model: Any
    image_size: int = 1024
    base_size: int = 1024
    crop_mode: bool = False
    image_token_id: int = 128815
    train_on_responses_only: bool = True

    def __init__(self, tokenizer, model, image_size=1024, base_size=1024, crop_mode=False, train_on_responses_only=True):
        self.tokenizer = tokenizer
        self.model = model
        self.image_size = image_size
        self.base_size = base_size
        self.crop_mode = crop_mode
        self.image_token_id = 128815
        self.dtype = model.dtype
        self.train_on_responses_only = train_on_responses_only
        self.image_transform = BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
        self.patch_size = 16
        self.downsample_ratio = 4
        self.bos_id = tokenizer.bos_token_id if hasattr(tokenizer, 'bos_token_id') else 0

    def deserialize_image(self, image_data) -> Image.Image:
        if isinstance(image_data, Image.Image):
            return image_data.convert("RGB")
        elif isinstance(image_data, dict) and 'bytes' in image_data:
            return Image.open(io.BytesIO(image_data['bytes'])).convert("RGB")
        else:
            raise ValueError(f"Unsupported image format: {type(image_data)}")

    def process_image(self, image: Image.Image) -> Tuple[List, List, List, List, Tuple[int, int]]:
        images_list, images_crop_list, images_spatial_crop = [], [], []

        if self.crop_mode:
            if image.size[0] <= 640 and image.size[1] <= 640:
                crop_ratio = (1, 1)
                images_crop_raw = []
            else:
                images_crop_raw, crop_ratio = dynamic_preprocess(image, min_num=2, max_num=9, image_size=self.image_size, use_thumbnail=False)

            global_view = ImageOps.pad(image, (self.base_size, self.base_size), color=tuple(int(x * 255) for x in self.image_transform.mean))
            images_list.append(self.image_transform(global_view).to(self.dtype))
            width_crop_num, height_crop_num = crop_ratio
            images_spatial_crop.append([width_crop_num, height_crop_num])

            if width_crop_num > 1 or height_crop_num > 1:
                for crop_img in images_crop_raw:
                    images_crop_list.append(self.image_transform(crop_img).to(self.dtype))

            num_queries = math.ceil((self.image_size // self.patch_size) / self.downsample_ratio)
            num_queries_base = math.ceil((self.base_size // self.patch_size) / self.downsample_ratio)
            tokenized_image = ([self.image_token_id] * num_queries_base + [self.image_token_id]) * num_queries_base + [self.image_token_id]
            
            if width_crop_num > 1 or height_crop_num > 1:
                tokenized_image += ([self.image_token_id] * (num_queries * width_crop_num) + [self.image_token_id]) * (num_queries * height_crop_num)
        else:
            crop_ratio = (1, 1)
            images_spatial_crop.append([1, 1])
            if self.base_size <= 640:
                resized_image = image.resize((self.base_size, self.base_size), Image.LANCZOS)
                images_list.append(self.image_transform(resized_image).to(self.dtype))
            else:
                global_view = ImageOps.pad(image, (self.base_size, self.base_size), color=tuple(int(x * 255) for x in self.image_transform.mean))
                images_list.append(self.image_transform(global_view).to(self.dtype))
            num_queries = math.ceil((self.base_size // self.patch_size) / self.downsample_ratio)
            tokenized_image = ([self.image_token_id] * num_queries + [self.image_token_id]) * num_queries + [self.image_token_id]

        return images_list, images_crop_list, images_spatial_crop, tokenized_image, crop_ratio

    def process_single_sample(self, messages: List[Dict]) -> Dict[str, Any]:
        images = []
        for message in messages:
            if "images" in message and message["images"]:
                for img_data in message["images"]:
                    if img_data is not None:
                        images.append(self.deserialize_image(img_data))

        tokenized_str, images_seq_mask = [self.bos_id], [False]
        images_list, images_crop_list, images_spatial_crop = [], [], []
        prompt_token_count, assistant_started, image_idx = -1, False, 0

        for message in messages:
            role, content = message["role"], message["content"]
            if role == "<|Assistant|>":
                if not assistant_started:
                    prompt_token_count = len(tokenized_str)
                    assistant_started = True
                content = f"{content.strip()} {self.tokenizer.eos_token}"
            
            text_splits = content.split('<image>')
            for i, text_sep in enumerate(text_splits):
                tokenized_sep = text_encode(self.tokenizer, text_sep, bos=False, eos=False)
                tokenized_str.extend(tokenized_sep)
                images_seq_mask.extend([False] * len(tokenized_sep))
                if i < len(text_splits) - 1:
                    image = images[image_idx]
                    img_list, crop_list, spatial_crop, tok_img, _ = self.process_image(image)
                    images_list.extend(img_list)
                    images_crop_list.extend(crop_list)
                    images_spatial_crop.extend(spatial_crop)
                    tokenized_str.extend(tok_img)
                    images_seq_mask.extend([True] * len(tok_img))
                    image_idx += 1

        images_ori = torch.stack(images_list, dim=0)
        images_spatial_crop_tensor = torch.tensor(images_spatial_crop, dtype=torch.long)
        images_crop = torch.stack(images_crop_list, dim=0) if images_crop_list else torch.zeros((1, 3, self.base_size, self.base_size), dtype=self.dtype)

        return {
            "input_ids": torch.tensor(tokenized_str, dtype=torch.long),
            "images_seq_mask": torch.tensor(images_seq_mask, dtype=torch.bool),
            "images_ori": images_ori,
            "images_crop": images_crop,
            "images_spatial_crop": images_spatial_crop_tensor,
            "prompt_token_count": prompt_token_count,
        }

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch_data = [self.process_single_sample(f['messages']) for f in features]
        input_ids = pad_sequence([item['input_ids'] for item in batch_data], batch_first=True, padding_value=self.tokenizer.pad_token_id)
        images_seq_mask = pad_sequence([item['images_seq_mask'] for item in batch_data], batch_first=True, padding_value=False)
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        labels[images_seq_mask] = -100
        
        if self.train_on_responses_only:
            for idx, prompt_count in enumerate([item['prompt_token_count'] for item in batch_data]):
                if prompt_count > 0:
                    labels[idx, :prompt_count] = -100
                    
        return {
            "input_ids": input_ids,
            "attention_mask": (input_ids != self.tokenizer.pad_token_id).long(),
            "labels": labels,
            "images": [(item['images_crop'], item['images_ori']) for item in batch_data],
            "images_seq_mask": images_seq_mask,
            "images_spatial_crop": torch.cat([item['images_spatial_crop'] for item in batch_data], dim=0),
        }

# %% Cell 18
from transformers import Trainer, TrainingArguments
FastVisionModel.for_training(model) # Enable for training!

# Pass the lowered dimensions to the collator
data_collator = DeepSeekOCRDataCollator(
    tokenizer=tokenizer,
    model=model,
    image_size=1024,  # Must match collator default
    base_size=1024,   # Must match collator default
    crop_mode=False
)

trainer = Trainer(
    model = model,
    tokenizer = tokenizer,
    data_collator = data_collator,
    train_dataset=formatted_train_dataset,
    eval_dataset=formatted_val_dataset,
    args = TrainingArguments(
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 8,
        warmup_ratio = 0.1,
        num_train_epochs = 1,
        learning_rate = 1e-3,
        logging_steps = 10,
        optim = "adamw_8bit",
        weight_decay = 0.001,
        lr_scheduler_type = "cosine",
        seed = 3407,
        fp16 = True,
        bf16 = False,
        output_dir = "outputs",
        save_strategy="steps",
        save_steps=90,
        eval_strategy="steps",
        eval_steps=90,
        load_best_model_at_end=True,
        report_to = "none",
        dataloader_num_workers=2,
        remove_unused_columns = False,
        gradient_checkpointing = True,
    ),
)

# %% Cell 19
# @title Show current memory stats
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
print(f"{start_gpu_memory} GB of memory reserved.")

# %% Cell 20
trainer_stats = trainer.train()

# %% Cell 21
# @title Show final memory and time stats
used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
used_percentage = round(used_memory / max_memory * 100, 3)
lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)
print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
print(
    f"{round(trainer_stats.metrics['train_runtime']/60, 2)} minutes used for training."
)
print(f"Peak reserved memory = {used_memory} GB.")
print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
print(f"Peak reserved memory % of max memory = {used_percentage} %.")
print(f"Peak reserved memory for training % of max memory = {lora_percentage} %.")

# %% Cell 22
prompt = "<image>\nFree OCR. "
image_file = 'your_image.jpg'
output_path = 'output'

# Tiny: base_size = 512, image_size = 512, crop_mode = False
# Small: base_size = 640, image_size = 640, crop_mode = False
# Base: base_size = 1024, image_size = 1024, crop_mode = False
# Large: base_size = 1280, image_size = 1280, crop_mode = False

# Gundam: base_size = 1024, image_size = 640, crop_mode = True

res = model.infer(tokenizer, prompt=prompt, image_file=image_file,
    output_path = output_path,
    image_size=1024,
    base_size=1024,
    crop_mode=False,
    save_results = True,
    test_compress = False)

# %% Cell 23
print(">>> Evaluating Fine-tuned Model...")
finetuned_cer, ft_preds, ft_refs = compute_cer_on_dataset(model, tokenizer, test_dataset, limit=None)

print(f"Baseline CER: {baseline_cer if 'baseline_cer' in locals() else 'Not Run'}")
print(f"Finetuned CER: {finetuned_cer:.4f}")

# Save Results
import pandas as pd
results_df = pd.DataFrame({
    "Ground Truth": ft_refs,
    "Prediction": ft_preds
})
results_df.to_csv("ocr_finetuned_results_comparison.csv", index=False)
print(results_df.head())

# %% Cell 24
model.save_pretrained("lora_model")  # Local saving
tokenizer.save_pretrained("lora_model")
# model.push_to_hub("your_name/lora_model", token = "...") # Online saving
# tokenizer.push_to_hub("your_name/lora_model", token = "...") # Online saving

# %% Cell 25
if False:
    from unsloth import FastVisionModel
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name = "lora_model", # YOUR MODEL YOU USED FOR TRAINING
        load_in_4bit = False, # Use 4bit to reduce memory use. False for 16bit LoRA.
        auto_model = AutoModel,
        trust_remote_code=True,
        unsloth_force_compile=True,
        use_gradient_checkpointing = "unsloth", # True or "unsloth" for long context
    )
    FastVisionModel.for_inference(model) # Enable for inference!

prompt = "<image>\nFree OCR. "
image_file = 'your_image.jpg'
output_path = 'your/output/dir'

# Tiny: base_size = 512, image_size = 512, crop_mode = False
# Small: base_size = 640, image_size = 640, crop_mode = False
# Base: base_size = 1024, image_size = 1024, crop_mode = False
# Large: base_size = 1280, image_size = 1280, crop_mode = False

# Gundam: base_size = 1024, image_size = 640, crop_mode = True

res = model.infer(tokenizer, prompt=prompt, image_file=image_file,
    output_path = output_path,
    image_size=1024,
    base_size=1024,
    crop_mode=False,
    save_results = True,
    test_compress = False)

