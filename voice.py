# voice.py
import queue
import threading
import pyttsx3

_speech_queue = queue.Queue()


def _tts_worker():
  """Runs continuously in a single background thread.

  Owns the pyttsx3 engine instance to avoid concurrency issues.
  """
  engine = pyttsx3.init()
  engine.setProperty('rate', 150)

  while True:
    text = _speech_queue.get()
    if text is None:  # Shutdown signal
      _speech_queue.task_done()
      break
    engine.say(text)
    engine.runAndWait()
    _speech_queue.task_done()


# Start the persistent background thread on module import
_worker_thread = threading.Thread(target=_tts_worker, daemon=True)
_worker_thread.start()


def speak(text: str):
  """Queues speech text asynchronously without blocking the main program loop."""
  _speech_queue.put(text)