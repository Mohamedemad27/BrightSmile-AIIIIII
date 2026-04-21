import os
import threading
from typing import Dict, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch
from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLInpaintPipeline
from huggingface_hub import hf_hub_download
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

INPAINT_SIZE = (1024, 1024)
MAX_IMAGE_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "1600"))
MODELS_DIR = os.getenv("MODELS_DIR", "/app/models")
HF_CACHE_DIR = os.getenv("HF_HOME", "/data/.huggingface")
HF_TOKEN = os.getenv("HF_TOKEN")
LOCAL_FILES_ONLY = os.getenv("LOCAL_FILES_ONLY", "0") == "1"

WHITEN_MODEL_REPO = os.getenv("WHITEN_MODEL_REPO", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1")
WHITEN_MODEL_SOURCE = os.getenv("WHITEN_MODEL_SOURCE", "hub")
WHITEN_LOCAL_DIR = os.getenv("WHITEN_LOCAL_DIR", os.path.join(MODELS_DIR, "whitening"))

REGEN_INPAINT_MODEL_REPO = os.getenv("REGEN_INPAINT_MODEL_REPO", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1")
REGEN_INPAINT_MODEL_SOURCE = os.getenv("REGEN_INPAINT_MODEL_SOURCE", "hub")
REGEN_INPAINT_LOCAL_DIR = os.getenv("REGEN_INPAINT_LOCAL_DIR", os.path.join(MODELS_DIR, "regeneration_inpaint"))

REGEN_REFINER_MODEL_REPO = os.getenv("REGEN_REFINER_MODEL_REPO", "SG161222/RealVisXL_V4.0")
REGEN_REFINER_MODEL_SOURCE = os.getenv("REGEN_REFINER_MODEL_SOURCE", "hub")
REGEN_REFINER_LOCAL_DIR = os.getenv("REGEN_REFINER_LOCAL_DIR", os.path.join(MODELS_DIR, "regeneration_refiner"))

WHITEN_PROMPT = os.getenv(
    "WHITEN_PROMPT",
    "natural healthy white teeth, realistic enamel texture, detailed dental photo, clean smile",
)
WHITEN_NEG_PROMPT = os.getenv(
    "WHITEN_NEG_PROMPT",
    "blur, distorted teeth, fake plastic texture, extra teeth, artifacts, cartoon",
)

REGEN_PROMPT = os.getenv(
    "REGEN_PROMPT",
    "restore fractured or missing teeth naturally, realistic dental anatomy, photorealistic smile",
)
REGEN_NEG_PROMPT = os.getenv(
    "REGEN_NEG_PROMPT",
    "deformed jaw, extra teeth, unrealistic gums, blur, artifacts, cartoon",
)

WHITEN_STEPS = int(os.getenv("WHITEN_STEPS", "28"))
WHITEN_GUIDANCE = float(os.getenv("WHITEN_GUIDANCE", "7.0"))
WHITEN_STRENGTH = float(os.getenv("WHITEN_STRENGTH", "0.40"))

REGEN_PASS1_STEPS = int(os.getenv("REGEN_PASS1_STEPS", "30"))
REGEN_PASS1_GUIDANCE = float(os.getenv("REGEN_PASS1_GUIDANCE", "8.0"))
REGEN_PASS1_STRENGTH = float(os.getenv("REGEN_PASS1_STRENGTH", "0.75"))

REGEN_PASS2_STEPS = int(os.getenv("REGEN_PASS2_STEPS", "22"))
REGEN_PASS2_GUIDANCE = float(os.getenv("REGEN_PASS2_GUIDANCE", "6.8"))
REGEN_PASS2_STRENGTH = float(os.getenv("REGEN_PASS2_STRENGTH", "0.30"))

_STATE: Dict[str, object] = {
    "initialized": False,
    "whiten_pipe": None,
    "regen_inpaint_pipe": None,
    "regen_refiner_pipe": None,
}
_INIT_LOCK = threading.Lock()


def _resolve_model_location(source: str, local_dir: str, repo_id: str) -> str:
    source_norm = source.strip().lower()
    if source_norm == "local":
        if not os.path.isdir(local_dir):
            raise FileNotFoundError(f"Local model directory not found: {local_dir}")
        return local_dir
    if "/" not in repo_id:
        raise ValueError(f"Invalid Hugging Face repo id: {repo_id}")
    return repo_id


def _prime_hf_cache(repo_id: str) -> None:
    if LOCAL_FILES_ONLY:
        return
    hf_hub_download(
        repo_id=repo_id,
        filename="model_index.json",
        cache_dir=HF_CACHE_DIR,
        token=HF_TOKEN,
    )


def _configure_pipe(pipe) -> None:
    if DEVICE == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
        if os.getenv("ENABLE_MODEL_CPU_OFFLOAD", "0") == "1":
            pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing()
    try:
        pipe.enable_vae_tiling()
    except Exception:
        pass


def initialize_models() -> None:
    if _STATE["initialized"]:
        return
    with _INIT_LOCK:
        if _STATE["initialized"]:
            return

        whiten_src = _resolve_model_location(WHITEN_MODEL_SOURCE, WHITEN_LOCAL_DIR, WHITEN_MODEL_REPO)
        regen_inpaint_src = _resolve_model_location(
            REGEN_INPAINT_MODEL_SOURCE, REGEN_INPAINT_LOCAL_DIR, REGEN_INPAINT_MODEL_REPO
        )
        regen_refiner_src = _resolve_model_location(
            REGEN_REFINER_MODEL_SOURCE, REGEN_REFINER_LOCAL_DIR, REGEN_REFINER_MODEL_REPO
        )

        for src in (whiten_src, regen_inpaint_src, regen_refiner_src):
            if "/" in src and not os.path.isdir(src):
                _prime_hf_cache(src)

        whiten_pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            whiten_src,
            torch_dtype=DTYPE,
            use_safetensors=True,
            variant="fp16" if DTYPE == torch.float16 else None,
            cache_dir=HF_CACHE_DIR,
            token=HF_TOKEN,
            local_files_only=LOCAL_FILES_ONLY,
        ).to(DEVICE)

        regen_inpaint_pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            regen_inpaint_src,
            torch_dtype=DTYPE,
            use_safetensors=True,
            variant="fp16" if DTYPE == torch.float16 else None,
            cache_dir=HF_CACHE_DIR,
            token=HF_TOKEN,
            local_files_only=LOCAL_FILES_ONLY,
        ).to(DEVICE)

        regen_refiner_pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            regen_refiner_src,
            torch_dtype=DTYPE,
            use_safetensors=True,
            variant="fp16" if DTYPE == torch.float16 else None,
            cache_dir=HF_CACHE_DIR,
            token=HF_TOKEN,
            local_files_only=LOCAL_FILES_ONLY,
        ).to(DEVICE)

        for pipe in (whiten_pipe, regen_inpaint_pipe, regen_refiner_pipe):
            _configure_pipe(pipe)

        _STATE["whiten_pipe"] = whiten_pipe
        _STATE["regen_inpaint_pipe"] = regen_inpaint_pipe
        _STATE["regen_refiner_pipe"] = regen_refiner_pipe
        _STATE["initialized"] = True


def _maybe_resize_input(image_bgr: np.ndarray) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    max_side = max(h, w)
    if max_side <= MAX_IMAGE_SIDE:
        return image_bgr
    scale = MAX_IMAGE_SIDE / float(max_side)
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    return cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def _extract_mouth_context(image_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray]:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Invalid image input")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]

    mp_fm = mp.solutions.face_mesh
    lips_idx = sorted({idx for pair in mp_fm.FACEMESH_LIPS for idx in pair})

    with mp_fm.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as fm:
        fm_result = fm.process(image_rgb)

    if not fm_result.multi_face_landmarks:
        raise ValueError("No face landmarks detected")

    lm = fm_result.multi_face_landmarks[0].landmark
    xs = np.array([lm[i].x * w for i in lips_idx], dtype=np.float32)
    ys = np.array([lm[i].y * h for i in lips_idx], dtype=np.float32)

    x1 = int(max(0, np.floor(xs.min() - 0.08 * (xs.max() - xs.min()))))
    y1 = int(max(0, np.floor(ys.min() - 0.12 * (ys.max() - ys.min()))))
    x2 = int(min(w, np.ceil(xs.max() + 0.08 * (xs.max() - xs.min()))))
    y2 = int(min(h, np.ceil(ys.max() + 0.12 * (ys.max() - ys.min()))))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid mouth crop")

    lip_poly = np.stack([xs.astype(np.int32), ys.astype(np.int32)], axis=1)
    lip_mask_full = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(lip_mask_full, [lip_poly], 255)

    mouth_rgb = image_rgb[y1:y2, x1:x2]
    lip_mask_crop = lip_mask_full[y1:y2, x1:x2]
    return mouth_rgb, (x1, y1, x2, y2), lip_mask_crop


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = 1 + int(np.argmax(areas))
    out = np.zeros_like(mask)
    out[labels == largest] = 255
    return out


def _build_teeth_mask(mouth_rgb: np.ndarray, lip_mask: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(mouth_rgb, cv2.COLOR_RGB2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    raw = np.where((v > 65) & (s < 120) & (lip_mask > 0), 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    cleaned = _largest_component(cleaned)

    if int(cleaned.sum()) < int(0.005 * cleaned.size * 255):
        fallback = cv2.erode(lip_mask, np.ones((9, 9), dtype=np.uint8), iterations=1)
        return fallback

    return cleaned


def _prepare_mask(mask: np.ndarray, target_size: Tuple[int, int], dilate_px: int, blur_px: int) -> Image.Image:
    m = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
    _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        m = cv2.dilate(m, k)
    if blur_px > 0:
        k = blur_px * 2 + 1
        m = cv2.GaussianBlur(m, (k, k), 0)
    return Image.fromarray(m)


def _lab_whiten(image_rgb: np.ndarray, mask: np.ndarray, l_boost: float, b_reduce: float, a_reduce: float) -> np.ndarray:
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    m = (mask > 127)
    if not np.any(m):
        return image_rgb

    l = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    l[m] = np.clip(l[m] + l_boost * 2.55, 0, 255)
    a[m] = np.clip(128 + (a[m] - 128) * (1.0 - a_reduce), 0, 255)
    b[m] = np.clip(128 + (b[m] - 128) * (1.0 - b_reduce), 0, 255)

    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _restore_texture(original_rgb: np.ndarray, result_rgb: np.ndarray, mask: np.ndarray, mix: float = 0.22) -> np.ndarray:
    if original_rgb.shape != result_rgb.shape:
        result_rgb = cv2.resize(result_rgb, (original_rgb.shape[1], original_rgb.shape[0]))

    o = original_rgb.astype(np.float32)
    r = result_rgb.astype(np.float32)
    mf = (mask.astype(np.float32) / 255.0)[:, :, None]
    blur = cv2.GaussianBlur(o, (0, 0), 1.0)
    high = o - blur
    fused = np.clip(r + high * mix * mf, 0, 255)
    return fused.astype(np.uint8)


def _clone_back(full_bgr: np.ndarray, processed_mouth_rgb: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    target_w = max(1, x2 - x1)
    target_h = max(1, y2 - y1)
    mouth_rgb = cv2.resize(processed_mouth_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    src_bgr = cv2.cvtColor(mouth_rgb, cv2.COLOR_RGB2BGR)
    dst_bgr = full_bgr.copy()

    mask = np.full((target_h, target_w), 255, dtype=np.uint8)
    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    return cv2.seamlessClone(src_bgr, dst_bgr, mask, center, cv2.NORMAL_CLONE)


def predict_whitening(image_bgr: np.ndarray) -> np.ndarray:
    initialize_models()
    image_bgr = _maybe_resize_input(image_bgr)

    mouth_rgb, box, lip_mask = _extract_mouth_context(image_bgr)
    teeth_mask = _build_teeth_mask(mouth_rgb, lip_mask)

    base_rgb = _lab_whiten(mouth_rgb, teeth_mask, l_boost=7.0, b_reduce=0.55, a_reduce=0.10)
    image_pil = Image.fromarray(cv2.resize(base_rgb, INPAINT_SIZE, interpolation=cv2.INTER_LANCZOS4))
    mask_pil = _prepare_mask(teeth_mask, INPAINT_SIZE, dilate_px=4, blur_px=14)

    pipe = _STATE["whiten_pipe"]
    output = pipe(
        prompt=WHITEN_PROMPT,
        negative_prompt=WHITEN_NEG_PROMPT,
        image=image_pil,
        mask_image=mask_pil,
        strength=WHITEN_STRENGTH,
        guidance_scale=WHITEN_GUIDANCE,
        num_inference_steps=WHITEN_STEPS,
    ).images[0]

    out_rgb = np.array(output.convert("RGB"))
    out_rgb = cv2.resize(out_rgb, (mouth_rgb.shape[1], mouth_rgb.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    out_rgb = _restore_texture(mouth_rgb, out_rgb, teeth_mask, mix=0.20)

    return _clone_back(image_bgr, out_rgb, box)


def predict_regeneration(image_bgr: np.ndarray) -> np.ndarray:
    initialize_models()
    image_bgr = _maybe_resize_input(image_bgr)

    mouth_rgb, box, lip_mask = _extract_mouth_context(image_bgr)
    teeth_mask = _build_teeth_mask(mouth_rgb, lip_mask)

    image_pil = Image.fromarray(cv2.resize(mouth_rgb, INPAINT_SIZE, interpolation=cv2.INTER_LANCZOS4))
    mask_pil = _prepare_mask(teeth_mask, INPAINT_SIZE, dilate_px=6, blur_px=14)

    regen_inpaint_pipe = _STATE["regen_inpaint_pipe"]
    pass1 = regen_inpaint_pipe(
        prompt=REGEN_PROMPT,
        negative_prompt=REGEN_NEG_PROMPT,
        image=image_pil,
        mask_image=mask_pil,
        strength=REGEN_PASS1_STRENGTH,
        guidance_scale=REGEN_PASS1_GUIDANCE,
        num_inference_steps=REGEN_PASS1_STEPS,
    ).images[0]

    regen_refiner_pipe = _STATE["regen_refiner_pipe"]
    pass2 = regen_refiner_pipe(
        prompt=REGEN_PROMPT,
        negative_prompt=REGEN_NEG_PROMPT,
        image=pass1,
        strength=REGEN_PASS2_STRENGTH,
        guidance_scale=REGEN_PASS2_GUIDANCE,
        num_inference_steps=REGEN_PASS2_STEPS,
    ).images[0]

    out_rgb = np.array(pass2.convert("RGB"))
    out_rgb = cv2.resize(out_rgb, (mouth_rgb.shape[1], mouth_rgb.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    out_rgb = _restore_texture(mouth_rgb, out_rgb, teeth_mask, mix=0.25)

    return _clone_back(image_bgr, out_rgb, box)
