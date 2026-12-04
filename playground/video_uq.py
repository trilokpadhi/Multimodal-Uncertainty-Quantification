# """
# video_uq_pipeline.py

# Uncertainty‑quantification pipeline for video QA using grounding.

# Baseline model  : LLaVA‑NeXT‑Video (llava‑hf/LLaVA‑NeXT‑Video‑7B‑hf)
# Grounding models: Llama‑3.2‑Vision + Qwen2.5‑VL

# The script mirrors the image‑based pipeline you built earlier:
#     1. Generate k answers with the base video‑LLM.
#     2. Compute self‑consistency baselines (predictive entropy, lexical similarity,
#        semantic entropy).
#     3. Ask two vision‑language grounding models whether each answer is correct
#        given the video.
#     4. Combine baseline confidence × grounding confidence (temperature‑scaled).

# Install deps (CUDA env):
#     pip install "torch>=2.2" torchvision --index-url https://download.pytorch.org/whl/cu121
#     pip install transformers accelerate bitsandbytes peft sentencepiece
#     pip install opencv-python rouge-score scikit-learn pillow

# Example:
#     python video_uq_pipeline.py --video sample.mp4 \
#         --question "What game is the kid playing?" --k 20 --T 1.3 --C 0.05

# Outputs final confidence in [0,1].
# """

# import argparse
# import math
# from itertools import combinations
# from typing import List, Tuple

# import cv2
# import numpy as np
# import torch
# from rouge_score import rouge_scorer
# from sklearn.metrics import pairwise_distances
# from transformers import (
#     AutoModelForCausalLM,
#     AutoProcessor,
#     AutoTokenizer,
#     pipeline,
#     LlavaNextVideoProcessor,
#     LlavaNextVideoForConditionalGeneration
# )

# # ───────────────────────── Video helpers ────────────────────────── #

# def sample_frames(video_path: str, num_frames: int = 32) -> List[np.ndarray]:
#     """Uniformly sample *num_frames* RGB frames from *video_path*."""
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise FileNotFoundError(video_path)
#     total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     idx = np.linspace(0, total - 1, num_frames, dtype=int)
#     frames = []
#     for i in idx:
#         cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
#         ret, frame = cap.read()
#         if not ret:
#             break
#         frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         frames.append(frame)
#     cap.release()
#     if len(frames) == 0:
#         raise RuntimeError("No frames decoded — check video file or codec support.")
#     return frames

# # ─────────────────────── Generation model (baseline) ────────────── #

# class VideoLLM:
#     """Wrapper around LLaVA‑NeXT‑Video for k‑sample inference."""

#     def __init__(
#         self,
#         model_name: str = "llava-hf/LLaVA-NeXT-Video-7B-hf",
#         device: str = "cuda",
#         temperature: float = 0.5,
#         top_p: float = 1.0,
#     ):
#         self.device = device
#         # self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True) 
#         self.processor = LlavaNextVideoProcessor.from_pretrained("llava-hf/LLaVA-NeXT-Video-7B-hf")

#         # self.model = AutoModelForCausalLM.from_pretrained(
#         #     model_name,
#         #     torch_dtype=torch.float16,
#         #     device_map="auto",
#         #     trust_remote_code=True,
#         # )
#         self.model = LlavaNextVideoForConditionalGeneration.from_pretrained("llava-hf/LLaVA-NeXT-Video-7B-hf", torch_dtype=torch.float16, device_map="auto")

#         self.temperature = temperature
#         self.top_p = top_p

#     @torch.no_grad()
#     def generate(
#         self, video_path, question: str, k: int = 20
#     ) -> Tuple[List[str], np.ndarray]:
#         # inputs = self.processor(images=frames, text=question, return_tensors="pt").to(
#         #     self.device
#         # )
#         conversation = [
#             {

#                 "role": "user",
#                 "content": [
#                     {"type": "text", "text": question},
#                     {"type": "video", "path": video_path},
#                     ],
#             },
#         ]

#         inputs = self.processor.apply_chat_template(conversation, num_frames=8, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")

#         answers, logps = [], []
#         for _ in range(k):
#             out = self.model.generate(
#                 **inputs,
#                 max_new_tokens=64,
#                 temperature=self.temperature,
#                 top_p=self.top_p,
#                 do_sample=True,
#                 output_scores=True,
#                 return_dict_in_generate=True,
#             )
#             seq = out.sequences[0]
#             ans = self.processor.decode(seq, skip_special_tokens=True).split("</s>")[-1].strip() # is this correct? or we should do this? processor.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True) Ans: Yes, the decode method is correct, but you can also use batch_decode for multiple sequences if needed.`
#             answers.append(ans)
#             # log‑probability for predictive‑entropy baseline
#             scores = torch.stack(out.scores, dim=1)  # [len, vocab]
#             toks = seq[inputs["input_ids"].shape[1] :]
#             lp = (
#                 torch.log_softmax(scores, dim=-1)
#                 .gather(-1, toks.unsqueeze(-1))
#                 .sum()
#                 .item()
#             )
#             logps.append(lp)
        
#         return answers, np.asarray(logps)

# # ─────────────────────── Baseline self‑consistency metrics ───────── #

# def predictive_entropy(logps: np.ndarray) -> float:
#     p = np.exp(logps - logps.max())
#     p /= p.sum()
#     ent = -np.sum(p * np.log(p + 1e-9))
#     return 1.0 - ent / math.log(len(logps))


# def lexical_similarity(resps: List[str]) -> float:
#     scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
#     sims = [
#         scorer.score(a, b)["rougeL"].fmeasure for a, b in combinations(resps, 2)
#     ]
#     return float(np.mean(sims)) if sims else 0.0


# def semantic_entropy(resps: List[str], thresh: float = 0.85) -> float:
#     embedder = pipeline(
#         "feature-extraction",
#         model="sentence-transformers/all-MiniLM-L6-v2",
#         device=0,
#     )
#     embs = np.stack([np.mean(embedder(r)[0], 0) for r in resps])
#     d = pairwise_distances(embs, metric="cosine")
#     clusters = []
#     for i in range(len(resps)):
#         placed = False
#         for c in clusters:
#             if np.mean([d[i, j] for j in c]) < (1 - thresh):
#                 c.append(i)
#                 placed = True
#                 break
#         if not placed:
#             clusters.append([i])
#     sizes = np.array([len(c) for c in clusters])
#     probs = sizes / sizes.sum()
#     ent = -np.sum(probs * np.log(probs + 1e-9))
#     return 1.0 - ent / math.log(len(resps))

# # ─────────────────────── Grounding models ────────────────────────── #

# class GroundingModel:
#     def __init__(self, model_name: str, device: str = "cuda"):
#         self.device = device
#         self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
#         self.model = AutoModelForCausalLM.from_pretrained(
#             model_name,
#             torch_dtype=torch.float16,
#             device_map="auto",
#             trust_remote_code=True,
#         )
#         self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

#     @torch.no_grad()
#     def score(self, frames: List[np.ndarray], statement: str) -> float:
#         prompt = (
#             f"<video>{statement}\n\nIs the previous statement correct according to the video? "
#             "Answer 'yes' or 'no'."
#         )
#         ins = self.processor(images=frames, text=prompt, return_tensors="pt").to(self.device)
#         out = self.model.generate(**ins, max_new_tokens=2, temperature=0.0)
#         txt = self.processor.decode(out[0], skip_special_tokens=True).lower()
#         return 1.0 if "yes" in txt else 0.0

# # ────────────────────────── Combination ──────────────────────────── #

# def combine_conf(base: float, gms: List[float], T: float = 1.0, C: float = 0.0) -> float:
#     gm = float(np.mean(gms))
#     return float(np.clip(base * (gm ** (1 / T)) + C, 0.0, 1.0))

# # ───────────────────────── End‑to‑end API ────────────────────────── #

# def video_uq(
#     video_path: str,
#     question: str,
#     k: int = 20,
#     baseline: str = "semantic_entropy",
#     T: float = 1.0,
#     C: float = 0.0,
#     device: str = "cuda",
# ) -> float:
#     frames = sample_frames(video_path, 32)
#     vllm = VideoLLM(device=device)
#     answers, logps = vllm.generate(video_path, question, k=k)

#     base_conf = {
#         "predictive_entropy": predictive_entropy(logps),
#         "lexical_similarity": lexical_similarity(answers),
#         "semantic_entropy": semantic_entropy(answers),
#     }[baseline]

#     # gm_llama = GroundingModel("meta-llama/Llama-3.2-11B-Vision", device=device)
#     gm_qwen = GroundingModel("QwenLM/Qwen2.5-VL", device=device)

#     g_conf = [
#         # np.mean([gm_llama.score(frames, a) for a in answers]),
#         np.mean([gm_qwen.score(frames, a) for a in answers]),
#     ]

#     return combine_conf(base_conf, g_conf, T=T, C=C)

# # ──────────────────────────── CLI ────────────────────────────────── #

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser("Video‑level UQ with grounding")
#     parser.add_argument("--video", required=True)
#     parser.add_argument("--question", required=True)
#     parser.add_argument("--k", type=int, default=20)
#     parser.add_argument("--baseline", choices=["predictive_entropy", "lexical_similarity", "semantic_entropy"], default="semantic_entropy")
#     parser.add_argument("--T", type=float, default=1.0)
#     parser.add_argument("--C", type=float, default=0.0)
#     parser.add_argument("--device", default="cuda")
#     args = parser.parse_args()

#     conf = video_uq(
#         args.video,
#         args.question,
#         k=args.k,
#         baseline=args.baseline,
#         T=args.T,
#         C=args.C,
#         device=args.device,
#     )
#     print(f"Final confidence: {conf:.4f}")

# from huggingface_hub import hf_hub_download
# import torch
# from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor

# # Load the model in half-precision
# model = LlavaNextVideoForConditionalGeneration.from_pretrained("llava-hf/LLaVA-NeXT-Video-7B-hf", torch_dtype=torch.float16 if torch.cuda.is_bf16_supported() == False else torch.bfloat16, device_map="auto", trust_remote_code=True, load_in_8bit=True)
# # model = model.to("cuda:3")  # Move the model to GPU, how to specify GPU 3, 
# processor = LlavaNextVideoProcessor.from_pretrained("llava-hf/LLaVA-NeXT-Video-7B-hf")

# # Load the video as an np.array, sampling uniformly 8 frames (can sample more for longer videos)
# # video_path = hf_hub_download(repo_id="raushan-testing-hf/videos-test", filename="sample_demo_1.mp4", repo_type="dataset")
# # video_path = "/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/playground/video-dataset/file_example_MP4_480_1_5MG.mp4"
# video_path = '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/playground/video-dataset/datasets-lanemark-segmentation_a06b9b1-ezgif.com-crop.gif'

# conversation = [
#     {

#         "role": "user",
#         "content": [
#             {"type": "text", "text": "Write a short description of the video."},
#             {"type": "video", "path": video_path},
#             ],
#     },
# ]

# inputs = processor.apply_chat_template(conversation, num_frames=8, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
# inputs = {k: v.to(model.device) for k, v in inputs.items()}  # Move inputs to GPU
# out = model.generate(**inputs, max_new_tokens=60)
# output = processor.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
# print(output[0])

import av
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import VideoLlavaProcessor, VideoLlavaForConditionalGeneration

model_name = "LanguageBind/Video-LLaVA-7B-hf"
processor = VideoLlavaProcessor.from_pretrained(model_name)
model = VideoLlavaForConditionalGeneration.from_pretrained(
    model_name, 
    device_map="auto",
    attn_implementation=None,
)

def read_video_pyav(container, indices):
    frames = []
    container.seek(0)
    start_index = indices[0]
    end_index = indices[-1]
    for i, frame in enumerate(container.decode(video=0)):
        if i > end_index:
            break
        if i >= start_index and i in indices:
            frames.append(frame)
    return np.stack([x.to_ndarray(format="rgb24") for x in frames])


# video_path = hf_hub_download(repo_id="raushan-testing-hf/videos-test", filename="sample_demo_1.mp4", repo_type="dataset")
video_path = '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/playground/video-dataset/datasets-lanemark-segmentation_a06b9b1-ezgif.com-crop.gif'
container = av.open(video_path)
total_frames = container.streams.video[0].frames
indices = np.arange(0, total_frames, total_frames / 8).astype(int)
videos = read_video_pyav(container, indices)

inputs = processor(videos=videos, text="USER: <video>\nWhat do you see here? ASSISTANT:", return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    num_beams=5,
    max_new_tokens=40,
    min_length=1,
    length_penalty=-1,
    return_dict_in_generate=True,
    output_scores=True,
)

output_text = processor.batch_decode(outputs.sequences, skip_special_tokens=True)
print(output_text)
output_scores = torch.exp(outputs.sequences_scores).tolist()
