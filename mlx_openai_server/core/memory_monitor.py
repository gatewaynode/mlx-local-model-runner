"""
Memory monitoring for the MLX OpenAI API Server.

This module provides real-time memory usage tracking and monitoring
for loaded models and system resources.
"""

import logging
import psutil
import threading
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from collections import defaultdict, deque

from ..models.usage_models import MemoryUsage

logger = logging.getLogger(__name__)


class MemoryMonitor:
    """
    Monitors memory usage for models and system resources.
    
    This class provides real-time memory tracking and maintains
    historical memory usage data for analysis and optimization.
    """
    
    def __init__(self, max_history_size: int = 1000, update_interval: float = 5.0):
        """
        Initialize the memory monitor.
        
        Args:
            max_history_size: Maximum number of memory records to keep in history
            update_interval: Interval in seconds between automatic memory checks
        """
        self.max_history_size = max_history_size
        self.update_interval = update_interval
        self._lock = threading.Lock()
        
        # Memory tracking
        self._model_memory: Dict[str, float] = {}
        self._memory_history: deque = deque(maxlen=max_history_size)
        self._peak_memory: Dict[str, float] = {}
        
        # System memory tracking
        self._system_memory_history: deque = deque(maxlen=max_history_size)
        self._last_system_check: Optional[datetime] = None
        
        # Monitoring state
        self._monitoring_active = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitoring = threading.Event()
    
    def start_monitoring(self) -> None:
        """Start automatic memory monitoring."""
        if self._monitoring_active:
            logger.warning("Memory monitoring is already active")
            return
        
        self._monitoring_active = True
        self._stop_monitoring.clear()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        
        logger.info("Started automatic memory monitoring")
    
    def stop_monitoring(self) -> None:
        """Stop automatic memory monitoring."""
        if not self._monitoring_active:
            return
        
        self._monitoring_active = False
        self._stop_monitoring.set()
        
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=5.0)
        
        logger.info("Stopped automatic memory monitoring")
    
    def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        while not self._stop_monitoring.wait(self.update_interval):
            try:
                self._check_system_memory()
                self._check_model_memory()
            except Exception as e:
                logger.error(f"Error in memory monitoring loop: {e}")
    
    def _check_system_memory(self) -> None:
        """Check and record system memory usage."""
        try:
            memory = psutil.virtual_memory()
            timestamp = datetime.now()
            
            with self._lock:
                self._system_memory_history.append({
                    "timestamp": timestamp,
                    "total_mb": memory.total / (1024 * 1024),
                    "available_mb": memory.available / (1024 * 1024),
                    "used_mb": memory.used / (1024 * 1024),
                    "percent": memory.percent
                })
                self._last_system_check = timestamp
            
        except Exception as e:
            logger.error(f"Error checking system memory: {e}")
    
    def _check_model_memory(self) -> None:
        """Check and record model memory usage."""
        with self._lock:
            for model_name, memory_mb in self._model_memory.items():
                self._record_memory_usage(model_name, memory_mb)
    
    def track_model_memory(self, model_name: str, memory_usage_mb: float) -> None:
        """
        Track memory usage for a specific model.
        
        Args:
            model_name: Name of the model
            memory_usage_mb: Memory usage in MB
        """
        with self._lock:
            self._model_memory[model_name] = memory_usage_mb
            
            # Update peak memory
            if model_name not in self._peak_memory or memory_usage_mb > self._peak_memory[model_name]:
                self._peak_memory[model_name] = memory_usage_mb
            
            # Record in history
            self._record_memory_usage(model_name, memory_usage_mb)
            
            logger.debug(f"Tracked memory for {model_name}: {memory_usage_mb:.2f} MB")
    
    def untrack_model_memory(self, model_name: str) -> None:
        """
        Stop tracking memory for a specific model.
        
        Args:
            model_name: Name of the model
        """
        with self._lock:
            if model_name in self._model_memory:
                # Record final memory usage (0 MB)
                self._record_memory_usage(model_name, 0.0)
                del self._model_memory[model_name]
                
                logger.debug(f"Stopped tracking memory for {model_name}")
    
    def _record_memory_usage(self, model_name: str, memory_mb: float) -> None:
        """Record memory usage in history."""
        memory_record = MemoryUsage(
            model_name=model_name,
            memory_mb=memory_mb,
            timestamp=datetime.now()
        )
        
        self._memory_history.append(memory_record)
    
    def get_model_memory(self, model_name: Optional[str] = None) -> Dict:
        """
        Get current memory usage for models.
        
        Args:
            model_name: Specific model name, or None for all models
            
        Returns:
            Dictionary containing memory usage information
        """
        with self._lock:
            if model_name:
                if model_name in self._model_memory:
                    return {
                        "model_name": model_name,
                        "current_memory_mb": self._model_memory[model_name],
                        "peak_memory_mb": self._peak_memory.get(model_name, 0.0)
                    }
                else:
                    return {}
            else:
                return {
                    model_name: {
                        "current_memory_mb": memory_mb,
                        "peak_memory_mb": self._peak_memory.get(model_name, 0.0)
                    }
                    for model_name, memory_mb in self._model_memory.items()
                }
    
    def get_total_memory_usage(self) -> float:
        """
        Get total memory usage across all models.
        
        Returns:
            Total memory usage in MB
        """
        with self._lock:
            return sum(self._model_memory.values())
    
    def get_system_memory(self) -> Dict:
        """
        Get current system memory information.
        
        Returns:
            Dictionary containing system memory information
        """
        try:
            memory = psutil.virtual_memory()
            return {
                "total_mb": memory.total / (1024 * 1024),
                "available_mb": memory.available / (1024 * 1024),
                "used_mb": memory.used / (1024 * 1024),
                "percent": memory.percent,
                "free_mb": memory.free / (1024 * 1024)
            }
        except Exception as e:
            logger.error(f"Error getting system memory: {e}")
            return {}
    
    def get_memory_history(self, model_name: Optional[str] = None, 
                          hours: int = 24) -> List[Dict]:
        """
        Get memory usage history.
        
        Args:
            model_name: Specific model name, or None for all models
            hours: Number of hours of history to return
            
        Returns:
            List of memory usage records
        """
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        with self._lock:
            if model_name:
                # Filter by model name
                history = [
                    {
                        "model_name": record.model_name,
                        "memory_mb": record.memory_mb,
                        "timestamp": record.timestamp.isoformat()
                    }
                    for record in self._memory_history
                    if record.model_name == model_name and record.timestamp >= cutoff_time
                ]
            else:
                # Return all history
                history = [
                    {
                        "model_name": record.model_name,
                        "memory_mb": record.memory_mb,
                        "timestamp": record.timestamp.isoformat()
                    }
                    for record in self._memory_history
                    if record.timestamp >= cutoff_time
                ]
            
            return history
    
    def get_system_memory_history(self, hours: int = 24) -> List[Dict]:
        """
        Get system memory usage history.
        
        Args:
            hours: Number of hours of history to return
            
        Returns:
            List of system memory records
        """
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        with self._lock:
            return [
                {
                    "timestamp": record["timestamp"].isoformat(),
                    "total_mb": record["total_mb"],
                    "available_mb": record["available_mb"],
                    "used_mb": record["used_mb"],
                    "percent": record["percent"]
                }
                for record in self._system_memory_history
                if record["timestamp"] >= cutoff_time
            ]
    
    def get_memory_alerts(self, threshold_mb: float = 8000.0) -> List[Dict]:
        """
        Get memory usage alerts for models exceeding threshold.
        
        Args:
            threshold_mb: Memory threshold in MB
            
        Returns:
            List of memory alerts
        """
        with self._lock:
            alerts = []
            for model_name, memory_mb in self._model_memory.items():
                if memory_mb > threshold_mb:
                    alerts.append({
                        "model_name": model_name,
                        "current_memory_mb": memory_mb,
                        "threshold_mb": threshold_mb,
                        "excess_mb": memory_mb - threshold_mb
                    })
            
            return alerts
    
    def get_memory_summary(self) -> Dict:
        """
        Get comprehensive memory usage summary.
        
        Returns:
            Dictionary containing memory summary
        """
        with self._lock:
            total_model_memory = sum(self._model_memory.values())
            model_count = len(self._model_memory)
            
            # Get system memory
            system_memory = self.get_system_memory()
            
            return {
                "model_memory": {
                    "total_mb": total_model_memory,
                    "model_count": model_count,
                    "average_per_model_mb": total_model_memory / model_count if model_count > 0 else 0.0,
                    "models": self.get_model_memory()
                },
                "system_memory": system_memory,
                "memory_alerts": self.get_memory_alerts(),
                "monitoring_active": self._monitoring_active,
                "last_system_check": self._last_system_check.isoformat() if self._last_system_check else None
            }
    
    def clear_history(self) -> None:
        """Clear memory history."""
        with self._lock:
            self._memory_history.clear()
            self._system_memory_history.clear()
            self._model_memory.clear()
            self._peak_memory.clear()
            self._last_system_check = None
            
            logger.info("Cleared all memory history")
    
    def __del__(self):
        """Cleanup when object is destroyed."""
        self.stop_monitoring()


# Global memory monitor instance
memory_monitor = MemoryMonitor() 