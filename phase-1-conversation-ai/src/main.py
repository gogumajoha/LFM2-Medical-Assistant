import os
from core.assistant import MedicalAssistant

os.environ["TOKENIZERS_PARALLELISM"] = "false"

if __name__ == "__main__":
    bot = MedicalAssistant()
    bot.run()