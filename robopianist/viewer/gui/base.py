                                        
                                         
 
                                                                 
                                                                  
                                         
 
                                               
 
                                                                     
                                                                   
                                                                           
                                                                     
                                
                                                                              
"""Utilities and base classes used exclusively in the gui package."""

import abc
import threading
import time

from robopianist.viewer import user_input

_DOUBLE_CLICK_INTERVAL = 0.25           


class InputEventsProcessor(metaclass=abc.ABCMeta):
    """Thread safe input events processor."""

    def __init__(self):
        """Instance initializer."""
        self._lock = threading.RLock()
        self._events = []

    def add_event(self, receivers, *args):
        """Adds a new event to the processing queue."""
        if not all(callable(receiver) for receiver in receivers):
            raise TypeError("Receivers are expected to be callables.")

        def event():
            for receiver in list(receivers):
                receiver(*args)

        with self._lock:
            self._events.append(event)

    def process_events(self):
        """Invokes each of the events in the queue.

        Thread safe for queue access but not during event invocations.

        This method must be called regularly on the main thread.
        """
        with self._lock:
                                                                                    
                       
            events_to_process = self._events
            self._events = []

                                                                                 
        for event in events_to_process:
            event()


class DoubleClickDetector:
    """Detects double click events."""

    def __init__(self):
        self._double_clicks = {}

    def process(self, button, action):
        """Attempts to identify a mouse button click as a double click event."""
        if action != user_input.PRESS:
            return False

        curr_time = time.time()
        timestamp = self._double_clicks.get(button, None)
        if timestamp is None:
                                           
            self._double_clicks[button] = curr_time
            return False
        else:
            time_elapsed = curr_time - timestamp
            if time_elapsed < _DOUBLE_CLICK_INTERVAL:
                                          
                self._double_clicks[button] = None
                return True
            else:
                                                                                      
                        
                self._double_clicks[button] = curr_time
                return False
