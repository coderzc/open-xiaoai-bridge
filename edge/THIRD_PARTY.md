# Third-party components

The released binary contains:

| Component | License | Use |
|---|---|---|
| [speech_charctc_kws_phone-xiaoyun](https://modelscope.cn/models/damo/speech_charctc_kws_phone-xiaoyun) (FunASR, Alibaba DAMO Academy) | Apache-2.0 | Wake word model. Weights converted to INT8, vocabulary unchanged |
| [pypinyin](https://github.com/mozillazg/python-pinyin) | MIT | Source of the syllable table |
| [CodeMirror 5](https://codemirror.net/5/) | MIT | Script editor |
| [js-beautify](https://github.com/beautifier/js-beautify) | MIT | Script formatting |
| [QuickJS-NG](https://github.com/quickjs-ng/quickjs) | MIT | Script runtime |
| Rust crates in `Cargo.lock` | See `THIRD_PARTY_LICENSES.txt` in each release | |

`licenses.py` collects the license texts for a release.
