# 🍔 GustoGo AI - Qwen2 LoRA Fine-tune

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-Hx-yellow?style=for-the-badge)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-green?style=for-the-badge)

> **A specialized AI model for the GustoGo food delivery platform, capable of understanding and answering customer queries in English and Hinglish.**

---

## 📖 Project Overview

This project demonstrates domain-specific fine-tuning of a Large Language Model (LLM) using **LoRA (Low-Rank Adaptation)** to build a customer-support style chatbot for GustoGo.

The chatbot is trained to answer short, factual, instruction-following questions related to GustoGo’s policies such as payments, cancellations, and order handling.

**The focus of this project is practical ML engineering:**
*   ✅ **Stable fine-tuning** on limited GPU resources
*   ✅ **Correct instruction-tuning setup**
*   ✅ **Meaningful evaluation** beyond loss values
*   ✅ **Clear iteration and improvement strategy**

---

## 🧠 Model & Training Strategy

*   **Base Model**: `Qwen/Qwen2-1.5B`
*   **Fine-tuning Method**: LoRA (PEFT)
*   **Training Type**: Supervised Fine-Tuning (SFT)
*   **Task**: Instruction-following domain Q&A
*   **Hardware**: Single GPU (≈ 6 GB VRAM)
*   **Precision**: FP32 (chosen for stability on Windows)

### Why Qwen2-1.5B?
*   Strong language stability compared to smaller models.
*   Performs well with small-to-medium domain datasets.
*   Suitable for LoRA fine-tuning on consumer GPUs.

### Important Training Detail
**Loss is computed only on the response tokens**, not on the prompt. This prevents prompt memorization and repetition issues.

---

## 📊 Dataset

*   **Size**: ~1,400 samples
*   **Format**: JSON
*   **Fields**: `instruction`, `input`, `output`

### Prompt Format Used
```text
### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}
```

---

## ⚙️ Fine-Tuning Configuration

| Component | Value |
| :--- | :--- |
| **LoRA Rank (r)** | 8 |
| **LoRA Alpha** | 16 |
| **Target Modules** | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| **Epochs** | 2 |
| **Learning Rate** | 1e-4 |
| **Batch Size** | 1 |
| **Gradient Accumulation** | 8 |
| **Optimizer** | AdamW |

*Note: Only ~0.2% of parameters are trainable.*

---

## 📈 Evaluation Methodology

Instead of relying on generic NLP metrics (BLEU, ROUGE), the model is evaluated using domain-relevant metrics:

1.  **Answer Accuracy**: Whether the response contains required factual keywords.
2.  **Hallucination Rate**: Whether unsupported facts are introduced.
3.  **Instruction Adherence**: Conciseness and relevance to the question.
4.  **Average Response Length**: Monitoring verbosity.

---

## 📊 Iteration 1 Results

| Metric | Value |
| :--- | :--- |
| **Answer Accuracy** | 33.33% |
| **Hallucination Rate** | 33.33% |
| **Avg Answer Length** | ~12 words |

### Interpretation
*   Language fluency and instruction-following are strong.
*   Errors are systematic, not random.
*   **Primary bottleneck is data ambiguity**, not model instability.
*   This iteration establishes a stable fine-tuning pipeline and a clear path for improvement.

---

## 📚 Key Learnings

*   **Strong base models** matter more than aggressive hyperparameter tuning.
*   **Small domain datasets** require explicit negative examples.
*   **Evaluation metrics** help diagnose data quality issues, not just model performance.
*   After pipeline stability, **data refinement yields the biggest gains**.

---

## 🚀 Improvement Roadmap

Planned next steps to improve accuracy:

1.  **Add 15–30 canonical “gold” examples** for:
    *   Payment methods
    *   Cash on delivery (explicit NO)
    *   Cancellation policies
2.  **Normalize Yes/No answers** with explicit constraints.
3.  **Re-train** using the same configuration.
4.  **Re-evaluate** using the same metrics for comparison.

**Expected Outcome:**
*   Accuracy: **65–80%**
*   Hallucination Rate: **<15%**

---

## 📂 Repository Structure

```graphql
📦 GustoGo-AI
 ┣ 📂 gustogo-qwen2-lora-v1  # 🧠 The Fine-tuned LoRA Adapter
 ┃ ┣ 📜 adapter_config.json
 ┃ ┣ 📜 adapter_model.safetensors
 ┃ ┣ 📜 tokenizer.json
 ┃ ┗ 📜 ...
 ┣ 📜 gustogodata.json       # 📊 Training Dataset (Instruction format)
 ┣ 📜 gustogo1.ipynb         # 📓 Training/Inference Notebook
 ┗ 📜 readme.md              # 📄 Project Documentation
```

---

## 🛠️ Installation

1.  **Clone the repository**
    ```bash
    git clone https://github.com/yourusername/gustogo-ai.git
    cd gustogo-ai
    ```

2.  **Install dependencies**
    Ensure you have Python installed, then run:
    ```bash
    pip install torch transformers peft accelerate
    ```

---

## 💡 Usage

Here is how to load the model and run inference using Python:

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# 1. Load Base Model
base_model_id = "Qwen/Qwen2-1.5B"
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id, 
    torch_dtype=torch.float16, 
    device_map="auto"
)

# 2. Load the Fine-tuned Adapter
adapter_path = "./gustogo-qwen2-lora-v1"
model = PeftModel.from_pretrained(base_model, adapter_path)
tokenizer = AutoTokenizer.from_pretrained(adapter_path)

# 3. Run Inference
query = "Mera refund kab tak aayega?"
messages = [
    {"role": "system", "content": "You are a helpful support assistant for GustoGo."},
    {"role": "user", "content": query}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)

generated_ids = model.generate(
    **inputs,
    max_new_tokens=128
)

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(response)
```

---

## 🤝 Contribution

Contributions are welcome! If you'd like to improve the dataset or the model:
1.  Fork the repo.
2.  Create a feature branch (`git checkout -b feature/AmazingFeature`).
3.  Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4.  Push to the branch (`git push origin feature/AmazingFeature`).
5.  Open a Pull Request.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

---

<p align="center">
  Built with ❤️ for <b>GustoGo</b>
</p>