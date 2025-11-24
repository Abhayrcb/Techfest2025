# save as eyeglass_gemini_gps_final.py
# pip installs: opencv-python requests edge-tts sounddevice numpy playsound langdetect pillow gpsd-client

import os
import time
import subprocess 
import cv2 
import base64
import json
import queue
import threading
import requests
import numpy as np
from collections import deque
from langdetect import detect, DetectorFactory
import tempfile 
import gpsd
import asyncio
from edge_tts import Communicate
from playsound import playsound
import sounddevice as sd

DetectorFactory.seed = 0

# ---------------- CONFIG ----------------
API_KEY = "Your_api_for_gemini 2.0 flash"




if API_KEY != "api key for checking":
    print("WARNING: Please replace 'YOUR_ACTUAL_GEMINI_API_KEY_HERE' with your real API key.")

MODEL = "gemini-2.5-flash"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1/models/{MODEL}:generateContent?key={API_KEY}"

USER_LANG_CODE = "hi" 
FRAME_MAX_WIDTH = 640
FRAME_INTERVAL_MIN = 1.0
SPEECH_RMS_THRESHOLD = 0.02
SPEECH_MIN_LEN = 0.4
SILENCE_AFTER_SPEECH = 0.6
TTS_VOICE = "hi-IN-SwaraNeural"
RPICAM_TIMEOUT = 1.5

# ---------------- globals ----------------
last_analyze_time = 0.0
mic_listening = True
vad_lock = threading.Lock()
tts_lock = threading.Lock()
# NEW: Unique ID for the current TTS request. Used to cancel older requests.
current_tts_task_id = 0 


# ---------------- GPS Helper,it deals with only longitude and latitude ----------------
def get_current_gps_location():
    """GPSD से वर्तमान latitude और longitude प्राप्त करता है।"""


    # using the try catch because sometimes it returs a unexpected error
    try:
        # 1. GPSD से कनेक्ट करें (डिफ़ॉल्ट रूप से localhost:2947 पर)
        # Note: सुनिश्चित करें कि gpsd सर्विस आपके Pi पर चल रही है और GPS मॉड्यूल जुड़ा हुआ है।
        gpsd.connect()
        
        # 2. GPS फिक्स डेटा प्राप्त करें
        packet = gpsd.get_current()
        
        if packet.mode >= 2:  # mode 2: 2D fix, mode 3: 3D fix
            lat = packet.lat
            lon = packet.lon
            print(f"GPS Fix: Lat={lat}, Lon={lon}")
            return lat, lon
        else:
            print("GPS: Waiting for a valid 2D/3D fix...")
            return None, None
            
    except Exception as e:
        print(f"GPS Error (Is gpsd running?): {e}")
        return None, None

# ---------------- helper: Capture single frame (unchanged) ----------------
def capture_single_rpicam_frame(output_path):
    command = [
        "rpicam-still",
        "-t", "1",
        "-o", output_path,
        "--width", "1280",
        "--height", "960",
        "--nopreview"  
    ]
    
    try:
        print(f"Executing: {' '.join(command)}")
        subprocess.run(command, check=True, timeout=RPICAM_TIMEOUT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Frame captured successfully to {output_path}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error capturing frame (rpicam-still failed): {e.stderr.decode()}")
        return False
    except subprocess.TimeoutExpired:
        print(f"Error capturing frame (rpicam-still timed out after {RPICAM_TIMEOUT}s).")
        return False
    except FileNotFoundError:
        print("Error: rpicam-still command not found. Is your libcamera software installed?")
        return False

# ---------------- helper: encode frame (unchanged) ----------------
# base64 is basically image ko binary string me convert karta hai because https only text ko send and receive karta hai
def encode_frame_to_base64_from_path(file_path, max_width=FRAME_MAX_WIDTH):
    frame = cv2.imread(file_path)  
    if frame is None:
        print(f"Error: Could not read image from {file_path}")
        return None
        
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (int(w*scale), int(h*scale)))
        
    ret, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
    if not ret:
        return None
        
    return base64.b64encode(buf.tobytes()).decode('utf-8')

# ---------------- Gemini: smart PROMPT_TEMPLATE ----------------
# ......prompt ko apne hisab se banaya ja sakta hai..............

SMART_PROMPT_TEMPLATE = """
Aapka sahayak ka naam **Avi** hai.
Avi ek drishtheen (blind) user ke liye intelligent assistant hai. Aapko user ki **intent (इरादे)** ko pehchaan kar teen categories mein se ek ke anusaar **sahi jawab** dena hai.

**User Query/Intent Categories:**
1.  **LOCATION:** User ne apna current location (Hindi/English me) pucha ho(e.g., me kaha hu,mera current location kya hai).
2.  **NAVIGATION:** User ne kisi destination tak jaane ka rasta/roadmap pucha ho (e.g., 'mujhe Durgapur College jaana hai').
3.  **VISUAL AID:** User ne sirf saamne ke object detection, obstacles, ya sidhe raste ke baare mein pucha ho (e.g., 'mene apne dost se pucha mujhe batate raho mere dost ne real time pe image dekha nad then bataya ki seedhe 2m dur ek rasta ya door nazar aa rha hai and amne samne kya hai wo bhi batana hai and ek warning dena ha left side me kya hai right side me kya hai').

**Provided Data:**
- **GPS Coordinates (Latitude, Longitude):** {gps_data}
- **User's Spoken Query:** {user_query}

**Output Rules (Very Important):**
- Sirf valid JSON return karo.
- JSON ke bahar koi text, explanation, markdown (` ``` `), ya comment mat do.

**Valid JSON Structure:**
{{
 "intent": "LOCATION" / "NAVIGATION" / "VISUAL_AID",
"answer_to_user": <string|null>, // Hindi, max 30 words.
"visual_guidance": {{
"direction": "forward" / "left" / "right" / "stop" / "turn-around" / "unknown",
 "safe_side": "left" / "right" / "center" / "unknown", // Naya: Aage badhne ke liye sabse surakshit disha,
 "comment": <string> // Hindi, max 30 words (Only for VISUAL_AID intent),
}},
"obstacles": [
 // Only for VISUAL_AID intent
{{
"label": <string>, // Object ka naam
"relative_position": "left" / "center" / "right",
"estimated_distance_m": <float>, // Naya: Meters mein anumaanit doori
"threat": "low" / "medium" / "high"}}]
}}

 **Response Logic based on your specific requirements:**
- **Intent LOCATION:** `answer_to_user` में **sirf** user ka address (Hindi me) GPS ke longitute and latiture ke aadhar par batao. `visual_guidance` aur `obstacles` ko `null`/empty chhod do.
- **Intent NAVIGATION:** `answer_to_user` mein **sirf** current location aur destination ke beech ka chhota sa rasta/roadmap batao. GPS data ka upyog karo.
- **Intent VISUAL_AID:**
     - **Objects/Doors/Roads:** Image mein detect hue sabhi objects (doors, roads shamil) ko `obstacles` array mein **distance (door kitne meter tak hai)** aur **side (left/right)** ke saath bharo.
     - **Safe Side:** `visual_guidance.safe_side` mein aage badhne ke liye sabse **surakshit disha** batao.
     - **Road Alert:** Agar user kisi gali se nikal raha hai aur **samne koi road** detect hoti hai, to `answer_to_user` mein **savdhan (cautious)** karne wala vakya shamil karo.
     - **Final Answer:** `answer_to_user` aur `visual_guidance.comment` ko image ke analysis ke basis par natural Hindi sentence se bharo (max 30 words).
     - Agar user ne 'Avi rasta batao' bola hai to VISUAL_AID intent hi chuno aur upar ke niyam lagao.

Ab image aur data ka analysis karke sirf JSON format me jawab do.
"""


def build_smart_prompt(user_lang_code, user_query, lat, lon):
    gps_data = f"Lat: {lat}, Lon: {lon}" if lat is not None and lon is not None else "GPS data is unavailable."
    
    return SMART_PROMPT_TEMPLATE.format(
        gps_data=gps_data, 
        user_query=user_query
    )

def send_image_to_gemini(base64_image, user_query, lat, lon):
    if API_KEY == "YOUR_ACTUAL_GEMINI_API_KEY_HERE" or not API_KEY:
        print("Gemini API key missing. Set the API_KEY variable.")
        return None
        
    # GPS data और User Query के साथ प्रॉम्प्ट बनाएँ
    prompt = build_smart_prompt(USER_LANG_CODE, user_query, lat, lon)
    
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": base64_image
                        }
                    }
                ]
            }
        ],
       "generationConfig": {
     "temperature": 0.0,
     "candidateCount": 1
   }
    }

    headers = {"Content-Type": "application/json"}
    
    try:
        start = time.time()
        # TIME OUT INCREASED TO 60 SECONDS
        resp = requests.post(GEMINI_URL, headers=headers, json=payload, timeout=60)
        resp.raise_for_status() 
        data = resp.json()
        end = time.time()
        print(f"Gemini response received in {(end - start)*1000} ms.")
        
        if "candidates" in data and data["candidates"]:
            return data["candidates"][0]["content"]["parts"][0].get("text")
        else:
            print("Gemini returned unexpected structure or was blocked:", data)
            return None
    except requests.exceptions.HTTPError as e:
        print(f"Gemini HTTP Error (Check API Key/URL): {e}")
        return None
    except Exception as e:
        print("Error while calling Gemini:", e)
        return None

# ---------------- Parse Gemini JSON-like response (unchanged) ----------------
def parse_gemini_json_response(json_string):
    if not isinstance(json_string, str):
        return None
    s = json_string.strip()
    # Remove leading/trailing markdown if present (e.g., ```json ... ```)
    if s.startswith("```"):
        s = s.lstrip("` \n").lstrip("json")
        if s.endswith("```"):
            s = s.rstrip("` \n")
            
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1:
        return None
    js = s[start:end+1]
    try:
        return json.loads(js)
    except json.JSONDecodeError:
        try:
            # Attempt to fix single quotes
            alt = js.replace("'", '"')
            return json.loads(alt)
        except Exception:
            return None

# ---------------- Make natural Hindi sentence (modified for new structure) ----------------
DIRECTION_INSTR = {
    "forward": "सीधे आगे बढ़िए",
    "left": "बाएँ मुड़िए",
    "right": "दाएँ मुड़िए",
    "stop": "रुकिए",
    "turn-around": "मुड़ कर वापस जाइये",
    "unknown": "साफ़ दिशा नहीं दिख रही"
}

def make_natural_hindi(parsed):
    if not parsed or not isinstance(parsed, dict):
        return "मुझे सही जानकारी नहीं मिली, कृपया दोबारा कहें।"
    
    # 1. Answer to User (Priority for Location/Navigation)
    answer = parsed.get("answer_to_user")
    if answer:
        return answer

    # 2. Visual Aid (Fallback)
    intent = parsed.get("intent", "VISUAL_AID")
    if intent == "VISUAL_AID":
        guidance = parsed.get("visual_guidance", {})
        obstacles = parsed.get("obstacles", [])
        direction = guidance.get("direction", "unknown")
        comment = guidance.get("comment", "")

        # Build obstacle phrase
        obs_phrases = []
        for o in obstacles:
            label = o.get("label", "")
            pos = o.get("relative_position", "")
            if label:
                obs_phrases.append(f"{pos} में {label}".strip())

        obs_text = ""
        if obs_phrases:
            obs_text = " . ".join(obs_phrases)
            obs_text = f"ध्यान दें: {obs_text}।"

        dir_instr = DIRECTION_INSTR.get(direction, DIRECTION_INSTR["unknown"])
        
        if comment:
            final = f"{comment.strip()}. {dir_instr}।"
        elif obs_text:
            final = f"{obs_text} {dir_instr}।"
        else:
            final = f"{dir_instr}।"

        final = " ".join(final.split())
        return final
        
    return "मुझे परिणाम ठीक से नहीं मिला। कृपया दोबारा बोलें।"

# ---------------- Edge TTS (async) (MODIFIED FOR RACE CONDITION) ----------------
# using synchronization to handle race condition
async def _edge_tts_save(text, voice, out_path):
    communicate = Communicate(text, voice=voice)
    await communicate.save(out_path)


# it converts text to a natural hindi speech 
def speak_natural(text):
    global mic_listening, current_tts_task_id
    
    # NEW: Generate a unique ID for this specific TTS request
    with tts_lock:
        current_tts_task_id += 1
        task_id = current_tts_task_id

    with vad_lock:
        mic_listening = False

    print(f"TTS -> (ID:{task_id}) {text}")
    temp_file = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    out_mp3 = temp_file.name
    temp_file.close()

    def _run_tts():
        global mic_listening, current_tts_task_id
        
        # Check if this task is already outdated before starting the expensive operation
        if task_id < current_tts_task_id:
            print(f"[TTS CANCELED] Task ID {task_id} is outdated. Skipping.")
            return

        print(f"[TTS QUEUE] Waiting to speak (ID:{task_id}): {text[:30]}...")
        
        with tts_lock:
            # Re-check after acquiring the lock
            if task_id < current_tts_task_id:
                print(f"[TTS CANCELED] Task ID {task_id} is outdated after lock. Skipping.")
                return
            
            print(f"[TTS START] Speaking (ID:{task_id}): {text[:30]}...")
            
            try:
                # TTS synthesis
                asyncio.run(_edge_tts_save(text, TTS_VOICE, out_mp3))
                
                # Check one last time before playing the sound!
                if task_id < current_tts_task_id:
                    print(f"[TTS CANCELED] Task ID {task_id} outdated right before playback. Skipping.")
                    return
                    
                # Playback
                time.sleep(0.1)
                playsound(out_mp3)
                
            except Exception as e:
                print(f"TTS error (ID:{task_id}):", e)
            finally:
                if os.path.exists(out_mp3):
                    os.remove(out_mp3)
                
                # Only the latest successful or finished task re-enables the mic
                if task_id == current_tts_task_id:
                    time.sleep(0.25)
                    with vad_lock:
                        mic_listening = True
                        
                    print(f"[TTS END] Finished speaking (ID:{task_id}). Mic re-enabled.")
                else:
                    print(f"[TTS END] Task ID {task_id} finished, but {current_tts_task_id} is newer. Mic remains disabled.")

    thr = threading.Thread(target=_run_tts, daemon=True)
    thr.start()


# ---------------- Simple RMS-based VAD (unchanged) ----------------
RMS_SLIDING_WINDOW = 0.5 
SAMPLE_RATE = 16000
CHUNK = 1024

vad_audio_buffer = deque()
vad_timestamps = deque()

def audio_callback(indata, frames, time_info, status):
    if status:
        pass
    arr = indata[:, 0] if indata.ndim > 1 else indata
    vad_audio_buffer.append(arr.copy())
    vad_timestamps.append(time.time())
    
    total_samples = sum([len(x) for x in vad_audio_buffer])
    max_samples = int(RMS_SLIDING_WINDOW * SAMPLE_RATE)
    while total_samples > max_samples and vad_audio_buffer:
        popped = vad_audio_buffer.popleft()
        total_samples -= len(popped)

def compute_rms():
    if not vad_audio_buffer:
        return 0.0
    concat = np.concatenate(list(vad_audio_buffer))
    return float(np.sqrt(np.mean(concat**2)))


# ---------------- Main loop: RPi Cam + VAD ----------------
def main():
    global last_analyze_time, mic_listening

    if API_KEY == "YOUR_ACTUAL_GEMINI_API_KEY_HERE":
        print("Gemini API key is missing. Please set the API_KEY variable.")
        return

    print("Starting mic VAD. System waiting for your voice prompt.")

    try:
        stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=SAMPLE_RATE, blocksize=CHUNK)
        stream.start()
    except Exception as e:
        print("Cannot start microphone input (sounddevice error):", e)
        return

    speak_natural("सिस्टम शुरू हो गया है। जीपीएस डेटा प्राप्त हो रहा है।")

    temp_img_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False).name
    
    speaking = False
    speech_start_time = None
    last_above_time = None
    
    # User's last spoken query storage (Placeholder for ASR output)
    current_user_query = "मुझे आगे का रास्ता बताओ।" # Default query

    try:
        while True:
            rms = compute_rms()
            now = time.time()
            with vad_lock:
                active_listening = mic_listening

            if active_listening:
                if not speaking:
                    if rms > SPEECH_RMS_THRESHOLD:
                        speaking = True
                        speech_start_time = now
                        last_above_time = now
                        print("Voice detected -> START")
                else:
                    if rms > SPEECH_RMS_THRESHOLD:
                        last_above_time = now
                    if (now - last_above_time) > SILENCE_AFTER_SPEECH and (now - speech_start_time) >= SPEECH_MIN_LEN:
                        speaking = False
                        print("Voice detected -> END. Initiating analysis.")
                        
                        # --- CAPTURE AND ANALYSIS TRIGGER ---
                        # ASR output would update current_user_query here.
                        
                        if now - last_analyze_time < FRAME_INTERVAL_MIN:
                            print("Skipping analysis (throttled).")
                        else:
                            last_analyze_time = now
                            # Run capture and analysis in background
                            threading.Thread(target=analyze_frame_and_speak, args=(temp_img_file, current_user_query,), daemon=True).start()

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        try:
            stream.stop()
            stream.close()
        except:
            pass
        if os.path.exists(temp_img_file):
            os.remove(temp_img_file)

# ---------------- analyze_frame_and_speak ----------------
def analyze_frame_and_speak(temp_img_file, user_query):
    try:
        # 1. GPS डेटा प्राप्त करें
        lat, lon = get_current_gps_location()
        
        # 2. RPi Cam से सिंगल इमेज कैप्चर करें
        capture_success = capture_single_rpicam_frame(temp_img_file)
        if not capture_success:
            speak_natural("कैमरा से चित्र लेने में विफलता हुई।")
            return

        # 3. बेस64 में एनकोड करें
        b64 = encode_frame_to_base64_from_path(temp_img_file)
        if not b64:
            print("Failed to encode frame.")
            speak_natural("मुझे चित्र नहीं मिला। कृपया दोबारा कहें।")
            return

        print(f"--- Sending frame (Query: '{user_query}') to {MODEL} ({time.ctime()}) ---")
        
        # 4. Gemini को भेजें (GPS और Query के साथ)
        raw = send_image_to_gemini(b64, user_query, lat, lon)
        if not raw:
            speak_natural("नेटवर्क या सर्वर में समस्या हुई, कृपया दोबारा कहें।")
            return

        # 5. Parse करें और बोलें
        parsed = parse_gemini_json_response(raw)
        if not parsed:
            print("Parsing failed; raw model text:", raw[:200])
            fallback = "मुझे परिणाम ठीक से नहीं मिला। कृपया दोबारा बोलें।"
            speak_natural(fallback)
            return

        final_hindi = make_natural_hindi(parsed)
        speak_natural(final_hindi)

    except Exception as e:
        print("Error in analyze_frame_and_speak:", e)
        speak_natural("कृपया कुछ देर बाद पुनः प्रयास करें।")
    finally:
          pass 

if __name__ == "__main__":
    main()
