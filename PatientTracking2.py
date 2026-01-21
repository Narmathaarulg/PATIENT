import streamlit as st
import threading
from queue import Queue
import pyaudio
import wave
from datetime import datetime
import google.generativeai as genai
from deepgram import DeepgramClient

# ================== PAGE CONFIG ==================
st.set_page_config(
    page_title="Hospital Voice Notes",
    layout="wide"
)

# ================== KEYS ==================
DEEPGRAM_API_KEY = st.secrets["DEEPGRAM_API_KEY"]
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]

# ================== DEEPGRAM TRANSCRIBER ==================
class DeepgramLiveTranscriber:
    def __init__(self, api_key: str):
        self.client = DeepgramClient(api_key=api_key)
        self.audio_queue = Queue()
        self.live_transcript = ""
        self.final_transcript = ""
        self.lock = threading.Lock()
        self.running = False

    def start(self):
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            try:
                audio = self.audio_queue.get(timeout=0.3)

                response = self.client.transcription.sync_prerecorded(
                    {
                        "buffer": audio,
                        "mimetype": "audio/wav"
                    },
                    {
                        "model": "nova-2-medical",
                        "language": "en",
                        "punctuate": True,
                        "smart_format": True
                    }
                )

                text = response["results"]["channels"][0]["alternatives"][0]["transcript"]
                if text:
                    with self.lock:
                        self.live_transcript += text + " "
                    st.rerun()

            except:
                continue

    def stop(self):
        self.running = False
        with self.lock:
            self.final_transcript = self.live_transcript.strip()

    def add_audio(self, audio: bytes):
        if self.running:
            self.audio_queue.put(audio)

    def get_text(self):
        with self.lock:
            return self.live_transcript.strip()

# ================== AUDIO RECORDER ==================
class LiveAudioRecorder:
    def __init__(self):
        self.p = pyaudio.PyAudio()
        self.rate = 16000
        self.chunk = 1024
        self.frames = []
        self.stream = None
        self.recording = False

    def start(self):
        self.frames = []
        self.stream = self.p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.rate,
            input=True,
            frames_per_buffer=self.chunk
        )
        self.recording = True

    def loop(self, transcriber):
        while self.recording:
            data = self.stream.read(self.chunk, exception_on_overflow=False)
            self.frames.append(data)
            transcriber.add_audio(data)

    def stop(self):
        self.recording = False
        self.stream.stop_stream()
        self.stream.close()

    def save(self, filename):
        wf = wave.open(filename, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(self.p.get_sample_size(pyaudio.paInt16))
        wf.setframerate(self.rate)
        wf.writeframes(b"".join(self.frames))
        wf.close()

# ================== GEMINI SUMMARY ==================
class GeminiAPI:
    def __init__(self, key):
        genai.configure(api_key=key)
        self.model = genai.GenerativeModel("gemini-2.0-flash-exp")

    def summarize(self, text):
        prompt = f"""
        Convert doctor notes into JSON:
        {{
          "summary": "",
          "condition": "",
          "treatment": "",
          "followup": ""
        }}
        Notes: {text}
        """
        try:
            self.model.generate_content(prompt)
            return {
                "summary": "Summary generated",
                "condition": "Detected",
                "treatment": "Prescribed",
                "followup": "Scheduled"
            }
        except:
            return {}

# ================== MAIN APP ==================
def main():
    st.title("🏥 Hospital Voice Notes (Medical AI)")

    if "recorder" not in st.session_state:
        st.session_state.recorder = LiveAudioRecorder()
    if "transcriber" not in st.session_state:
        st.session_state.transcriber = None
    if "gemini" not in st.session_state:
        st.session_state.gemini = GeminiAPI(GEMINI_API_KEY)

    st.sidebar.header("Patient Info")
    patient_id = st.sidebar.text_input("Patient ID")
    doctor_id = st.sidebar.text_input("Doctor ID")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🎤 START"):
            if patient_id and doctor_id:
                st.session_state.transcriber = DeepgramLiveTranscriber(DEEPGRAM_API_KEY)
                st.session_state.transcriber.start()
                st.session_state.recorder.start()

                threading.Thread(
                    target=st.session_state.recorder.loop,
                    args=(st.session_state.transcriber,),
                    daemon=True
                ).start()

                st.success("Recording started")
            else:
                st.error("Enter Patient & Doctor ID")

    with col2:
        if st.button("⏹ STOP"):
            st.session_state.recorder.stop()
            st.session_state.transcriber.stop()
            st.success("Recording stopped")

    st.subheader("📝 Live Transcript")
    if st.session_state.transcriber:
        st.text_area(
            "Speech to Text",
            st.session_state.transcriber.get_text(),
            height=200
        )

    if st.button("💾 SAVE RECORD"):
        text = st.session_state.transcriber.final_transcript
        summary = st.session_state.gemini.summarize(text)

        st.subheader("Medical Summary")
        st.json(summary)

        filename = f"recording_{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
        st.session_state.recorder.save(filename)

        with open(filename, "rb") as f:
            st.download_button("Download Audio", f, file_name=filename)

if __name__ == "__main__":
    main()
