import pyttsx3
import threading
import queue

class SpeechEngine:
    """
    Asynchronous Text-to-Speech engine wrapper using pyttsx3.
    Runs in a background thread to prevent blocking the main OpenCV webcam loop.
    """
    def __init__(self, rate=150, volume=0.9):
        self.rate = rate
        self.volume = volume
        self.speech_queue = queue.Queue()
        self.thread = threading.Thread(target=self._speech_worker, daemon=True)
        self.thread.start()

    def _speech_worker(self):
        # Initialize pyttsx3 inside the worker thread.
        # This is critical on Windows to avoid COM threading model mismatches.
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', self.rate)
            engine.setProperty('volume', self.volume)
        except Exception as e:
            print(f"Failed to initialize pyttsx3 engine in background thread: {e}")
            return

        while True:
            text = self.speech_queue.get()
            if text is None:
                # Sentinel to terminate thread
                self.speech_queue.task_done()
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print(f"Error during TTS synthesis: {e}")
            finally:
                self.speech_queue.task_done()

    def speak(self, text):
        """
        Enqueues text to be spoken. Non-blocking call.
        """
        if text and text.strip():
            print(f"[TTS Queue] Enqueuing speech: '{text}'")
            self.speech_queue.put(text)

    def close(self):
        """
        Cleanly stops the background speaker thread.
        """
        self.speech_queue.put(None)
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
            print("[TTS Engine] Speech thread stopped.")

if __name__ == "__main__":
    # Quick standalone test
    print("Testing SpeechEngine...")
    engine = SpeechEngine()
    engine.speak("Hello, Sign Language Converter initialized.")
    engine.speak("Testing queue concurrency.")
    # Wait for the speaking to finish
    engine.speech_queue.join()
    engine.close()
    print("Test complete.")
