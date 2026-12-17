import os
import urllib.request

import gdown

os.makedirs("data/PhoNER", exist_ok=True)
base = "https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/main/data/syllable/"
for name in ["train", "dev", "test"]:
    f = name + "_syllable.json"
    urllib.request.urlretrieve(base + f, "data/PhoNER/" + f)

gdown.download_folder("https://drive.google.com/drive/folders/1Lu9axyLkw7dMx80uLRgvCnZsmNzhJWAa", output="data/UIT-ViOCD")
gdown.download_folder("https://drive.google.com/drive/folders/186OAOuSEYEDVcry7WP5UBdqECXo26QAb", output="data/PhoMT")
