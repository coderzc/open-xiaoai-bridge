#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p assets
cd assets
url='https://modelscope.cn/api/v1/models/damo/speech_charctc_kws_phone-xiaoyun/repo?Revision=master&FilePath=funasr/'
fetch_model_file() {
    if [ ! -s "$2" ]; then
        curl -fsSL --retry 2 "$url$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
}
fetch_model_file basetrain_fsmn_4e_l10r2_250_128_fdim80_t2599.pt base.pt
fetch_model_file am.mvn.dim80_l2r2 cmvn
fetch_model_file tokens_2599.txt tokens2599
python3 ../probes/export_fsmn.py
if [ ! -s tones.bin ] || [ ../probes/export_tones.py -nt tones.bin ]; then
    uv run --no-project --with pypinyin==0.55.0 python ../probes/export_tones.py
fi
