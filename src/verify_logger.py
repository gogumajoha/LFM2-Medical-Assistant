import logging
import os
import shutil
import yaml
from logger import setup_logger

def verify_logging():
    # 1. Setup Mock Config
    config = {
        "logging": {
            "level": "INFO",
            "log_dir": "logs_test",
            "filename": "test_app.log",
            "max_bytes": 1024,
            "backup_count": 2,
            "format": "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            "date_format": "%Y-%m-%d %H:%M:%S"
        }
    }

    # Clean previous test logs
    if os.path.exists("logs_test"):
        shutil.rmtree("logs_test")

    # 2. Init Logger
    setup_logger(config["logging"])
    logger = logging.getLogger("test_logger")

    # 3. Generate Logs
    logger.info("Test Info Message")
    logger.warning("Test Warning Message")
    logger.error("Test Error Message")

    # 4. Verify File Creation
    log_file = "logs_test/test_app.log"
    if not os.path.exists(log_file):
        print("FAIL: Log file not created")
        return

    # 5. Verify Content
    with open(log_file, "r") as f:
        content = f.read()
        print(f"Log Content:\n{content}")
        
        if "Test Info Message" in content and "Test Error Message" in content:
            print("SUCCESS: Logs written correctly.")
        else:
            print("FAIL: Logs missing content.")

if __name__ == "__main__":
    verify_logging()
