import logging
import os
from logging.handlers import RotatingFileHandler

def setup_logger(config: dict):
    level_str = config.get("level", "INFO")
    level = getattr(logging, level_str.upper(), logging.INFO)
    
    # 1. Create Log Directory
    log_dir = config.get("log_dir", "logs")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    log_file_path = os.path.join(log_dir, config.get("filename", "app.log"))
    
    # 2. Set Format
    log_format = config.get("format", "%(asctime)s | %(name)s | %(levelname)s | %(message)s")
    date_format = config.get("date_format", "%Y-%m-%d %H:%M:%S")
    formatter = logging.Formatter(log_format, datefmt=date_format)
    
    # 3. Set Root Logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Prevent Duplicate Handlers
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
        
    # 4. Console Handler (Screen Output)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # 5. File Handler (File Save & Auto Size Management)
    file_handler = RotatingFileHandler(
        log_file_path,
        maxBytes=config.get("max_bytes", 10485760),
        backupCount=config.get("backup_count", 5),
        encoding='utf-8'
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    
    # Explicitly record logging start
    root_logger.info(f"--- Logging System Initialized (File: {log_file_path}) ---")

