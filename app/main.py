from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

from app.model import initialize_models, predict_regeneration, predict_whitening


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_models()
    yield


app = FastAPI(title="Bright Smile AI API", lifespan=lifespan)


def _decode_upload_image(data: bytes) -> np.ndarray:
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image data")
    return image


def _encode_png(image_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode output image")
    return encoded.tobytes()


@app.post("/whitening", response_class=Response)
async def whitening(file: UploadFile = File(...)) -> Response:
    input_bytes = await file.read()
    image_bgr = _decode_upload_image(input_bytes)
    try:
        result_bgr = predict_whitening(image_bgr)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Whitening inference failed: {exc}") from exc
    return Response(content=_encode_png(result_bgr), media_type="image/png")


@app.post("/regeneration", response_class=Response)
async def regeneration(file: UploadFile = File(...)) -> Response:
    input_bytes = await file.read()
    image_bgr = _decode_upload_image(input_bytes)
    try:
        result_bgr = predict_regeneration(image_bgr)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Regeneration inference failed: {exc}") from exc
    return Response(content=_encode_png(result_bgr), media_type="image/png")
