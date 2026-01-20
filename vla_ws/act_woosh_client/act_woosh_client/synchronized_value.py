"""Thread-safe value container for sharing data between threads."""

import threading
from typing import TypeVar, Generic

T = TypeVar('T')


class SynchronizedValue(Generic[T]):
    """Thread-safe wrapper for a value that can be accessed from multiple threads."""
    
    def __init__(self, value: T):
        self._value = value
        self._lock = threading.Lock()
    
    def __enter__(self) -> T:
        self._lock.acquire()
        return self._value
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self._lock.release()
        return False
    
    def get(self) -> T:
        """Get the current value (thread-safe)."""
        with self._lock:
            return self._value
    
    def set(self, value: T):
        """Set a new value (thread-safe)."""
        with self._lock:
            self._value = value
