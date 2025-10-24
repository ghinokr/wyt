import asyncio
import logging
import numpy as np
import parselmouth
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.templating import Jinja2Templates
from scipy.io.wavfile import read as read_wav
import io

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()
templates = Jinja2Templates(directory="templates")

async def formant_analysis_endpoint(websocket: WebSocket, max_formant: int):
    await websocket.accept()
    logger.info(f"WebSocket connection established for formant analysis with max_formant={max_formant} Hz.")
    
    try:
        while True:
            data = await websocket.receive_bytes()
            try:
                wav_file = io.BytesIO(data)
                sampling_rate, audio_data = read_wav(wav_file)

                if audio_data.dtype != np.float64:
                    max_val = np.iinfo(audio_data.dtype).max if np.issubdtype(audio_data.dtype, np.integer) else 1.0
                    audio_data = audio_data.astype(np.float64) / max_val

                sound = parselmouth.Sound(audio_data.flatten(), sampling_rate)
                
                pitch = sound.to_pitch()
                formant = sound.to_formant_burg(max_number_of_formants=5, maximum_formant=max_formant, window_length=0.025, pre_emphasis_from=50)
                
                sound_center_time = sound.get_total_duration() / 2.0
                pitch_value_at_center = pitch.get_value_at_time(sound_center_time)

                f1_server, f2_server = 0, 0
                if not np.isnan(pitch_value_at_center):
                    f1_server = formant.get_value_at_time(1, sound_center_time)
                    f2_server = formant.get_value_at_time(2, sound_center_time)

                result = {
                    "f1_server": f1_server if f1_server and not np.isnan(f1_server) else 0,
                    "f2_server": f2_server if f2_server and not np.isnan(f2_server) else 0,
                }
                
                await websocket.send_json(result)

            except Exception as e:
                logger.warning(f"Could not process audio chunk: {e}")
                await websocket.send_json({"f1_server": 0, "f2_server": 0})

    except WebSocketDisconnect:
        logger.info(f"WebSocket connection for max_formant={max_formant} Hz closed.")
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}")

@app.get("/")
async def get(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.websocket("/ws/성인 남자")
async def websocket_endpoint_male(websocket: WebSocket):
    await formant_analysis_endpoint(websocket, max_formant=5000)

@app.websocket("/ws/성인 여자")
async def websocket_endpoint_female(websocket: WebSocket):
    await formant_analysis_endpoint(websocket, max_formant=5500)

@app.websocket("/ws/어린이")
async def websocket_endpoint_child(websocket: WebSocket):
    await formant_analysis_endpoint(websocket, max_formant=6000)
