task_to_image_path = {
    "aokvqa": "./data/aokvqa/images",
    "gqa": "./data/gqa/images",
    "textvqa": "./data/textvqa/images",
    "docvqa": "./data/docvqa/images",
    "pope": "./data/pope/images",
    "vstar": "./data/vstar/images",
    "vqav2": "./data/vqav2/images",
    "hrbench4k": "/data2/hejin/hr-bench/images_4k",
    "hrbench8k": "/data2/hejin/hr-bench/images_8k",
}

task_to_question_path = {
    "aokvqa": "./data/aokvqa/data.json",
    "gqa": "./data/gqa/data.json",
    "textvqa": "./data/textvqa/data.json",
    "docvqa": "./data/docvqa/data.json",
    "pope": "./data/pope/data.json",
    "vstar": "./data/vstar/data.json",
    "vqav2": "./data/vqav2/data.json",
    "hrbench4k": "./data/hrbench4k/data.json",
    "hrbench8k": "./data/hrbench8k/data.json",
}

model_to_fullname = {
    "llava": "llava-hf/llava-1.5-7b-hf",
    "blip": "Salesforce/instructblip-vicuna-7b",
    "qwen2_5": "Qwen/Qwen2.5-VL-3B-Instruct",
    "llava_ov": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    "qwen2_vl": "Qwen/Qwen2-VL-7B-Instruct",
    "qwen2_5_vl": "Qwen/Qwen2.5-VL-7B-Instruct",
    "internvl3_5": "OpenGVLab/InternVL3_5-8B-HF",
}