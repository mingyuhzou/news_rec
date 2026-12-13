"""Public cache settings only. Credentials must remain outside the code package."""
import os
MODEL_ID = "QwenCollection/stella_en_1.5B_v5"
AFS_PATH = os.environ.get("MODEL_CACHE_AFS_PATH", "")
LOCAL_PATH = "tmp/stella_en_1.5B_v5_modelscope"
REVISION = "7817065102fd9e1b031fe874e910c01f40b2f001"
HF_MODEL_ID = "NovaSearch/stella_en_1.5B_v5"
