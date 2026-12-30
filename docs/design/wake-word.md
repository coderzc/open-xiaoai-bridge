# 自定义唤醒词

在音箱本地用 FSMN-CTC 识别唤醒词，代码在 `edge/src/fsmn.rs`（推理）和 `edge/src/kws.rs`（录音和配置）。唤醒之后的问句交给小爱原生识别，见[小爱原生识别](native-asr.md)。

- 模型是 [FunASR 小云](https://modelscope.cn/models/damo/speech_charctc_kws_phone-xiaoyun)的通用基础权重（Apache 2.0），编译时转成 INT8，和词表、41 KiB 的带声调音节表一起打包进程序，由 `edge/prepare-kws.sh` 下载并校验。
- CTC 解码前合并同音同调字的概率，所以用户可以随意配置词语，不需要训练。
- 分数是 CTC 路径分数，默认阈值 0.40，1.5 秒内不重复触发。
- 播报期间按回复长度估算保护时长，避免音箱唤醒自己。

选它而不是 Sherpa-ONNX，是因为音箱内存不够。下面是选型时的实验记录，路径相对仓库根目录。

## 实验环境

探针不接入问答或设备控制。固件 1.88.206，内核 aarch64，用户空间 ARM hard-float，内存 118760 KiB，无 swap。测试开始时 MemAvailable 约 39 MiB。

## Sherpa-ONNX

使用 [v1.12.20 ARM32 共享库发行包](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v1.12.20) 和 [WenetSpeech 3.3M 关键词模型](https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models) 的 epoch 12 INT8 三件套。固件 glibc 2.25 和 libstdc++ 不满足该版本依赖，临时使用 Debian armhf glibc 2.31 和 libstdc++ 10.2，通过独立加载器运行，未替换系统文件。

程序可以启动并解析参数，但两次加载均触发内核 OOM。第二次把约 6 MiB 的压缩运行库放到 /data，模型放在 /tmp，测试进程仍在匿名 RSS 约 17 MiB 时被终止。不要在日用音箱上直接重试此组合。结果只适用于当前构建和模型，不能推断所有 ONNX 模型都不可用。

## 轻量模板匹配

Rust 探针每 20 ms 提取一帧 18 频带的对数能量并归一化，用流式动态时间规整（DTW）匹配若干发音模板。输入和模板均为 16 kHz 单声道 S16_LE 裸 PCM。只输出分数和时间，不写录音。代价越低越相似，当前阈值 0.29，触发后约 1.4 秒内不重复触发。

在仓库根目录编译：

```sh
rustc -O -C strip=symbols -C linker=rust-lld --target armv7-unknown-linux-musleabihf edge/probes/kws.rs -o /tmp/dtw
```

把程序和几份独立发音模板放在音箱同一临时目录，进入该目录执行：

```sh
arecord -q -t raw -D noop -f S16_LE -r 16000 -c 1 --buffer-size 1600 --period-size 320 -d 60 | ./dtw 1.pcm 2.pcm 3.pcm 4.pcm
```

初测使用 macOS 语音合成的四个「小白小白」模板。另取三个不同语速或音色的合成正样本和四个负样本（小爱同学、今天天气怎么样、龙虾龙虾、打开客厅灯）。真机直接输入 PCM 时三个正样本均触发，四个负样本均未触发。样本量很小，不能估算真实唤醒率和误报率。模板发音、距离、麦克风响应和房间噪声都会影响结果。

## 真机麦克风结果

- ARMv7 静态二进制 389384 字节。接入 noop 麦克风连续运行 60.225 秒，处理 3000 帧（60 秒），探针 VmHWM 192 KiB，不含 arecord。未保存麦克风音频。该轮没有命中，也未确认是否有人在音箱附近说出唤醒词。
- 同机 aplay 播放合成短句并从 noop 采集，11.039 秒处理 550 帧。按「小白小白」「龙虾龙虾」「小白小白」顺序播放，两个目标样本触发，负样本未触发。另一次将目标音频振幅降至 20% 时最低代价 0.392，未触发。这是回放测试，未验证真人远场，也说明接入正式版时需要防止音箱自唤醒。
- 测试后已删除音箱上的探针、模板和临时库。未改动系统启动设置。

## Rust FSMN-CTC 真机验证

使用 [FunASR 小云模型库](https://modelscope.cn/models/damo/speech_charctc_kws_phone-xiaoyun) 的通用基础权重，未做唤醒词微调。探针实现 80 维 Hamming Fbank、5 帧拼接与 3 帧步进、CMVN、四层 FSMN 和逐词 CTC Viterbi。全连接层使用按输出行量化的 INT8 权重和动态 INT8 激活，记忆滤波器及偏置保留 FP32。无需 ONNX Runtime。探针不回传音频、不触发对话。

### 复现

在仓库根目录执行。模型和测试产物放到单独目录。导出脚本检查文件摘要，只提取固定布局的张量，不执行 pickle。若上游版本变化，先核对模型再更新摘要。

```sh
probe="$PWD/edge/probes"
work=$(mktemp -d)
cd "$work"
url='https://modelscope.cn/api/v1/models/damo/speech_charctc_kws_phone-xiaoyun/repo?Revision=master&FilePath='
curl -fsSL "${url}funasr/basetrain_fsmn_4e_l10r2_250_128_fdim80_t2599.pt" -o base.pt
curl -fsSL "${url}funasr/am.mvn.dim80_l2r2" -o cmvn
curl -fsSL "${url}funasr/tokens_2599.txt" -o tokens2599
python3 "$probe/export_fsmn.py"
mkdir -p "$probe/../assets"
(cd "$probe/../assets" && uv run --no-project --with pypinyin==0.55.0 python ../probes/export_tones.py)
rustc --edition 2021 --cfg 'feature="bundled-kws"' --test "$probe/fsmn.rs" -o tests && ./tests
rustc --edition 2021 --cfg 'feature="bundled-kws"' -O -C strip=symbols -C linker=rust-lld --cfg 'feature="neon"' \
  --target armv7-unknown-linux-musleabihf "$probe/fsmn.rs" -o neon
```

仅在支持 ARMv7 NEON 的目标上启用该选项。普通 ARM 版本移除 --cfg 及其参数。将 neon、fsmn.bin、tokens2599 放在音箱同一临时目录，在该目录执行：

```sh
arecord -q -t raw -D noop -f S16_LE -r 16000 -c 1 --buffer-size 1600 --period-size 320 -d 60 |
  ./neon 小白小白 小云小云 龙虾龙虾=龙瞎龙瞎 你好小智
```

每个参数为显示词或「显示词=发音映射」，默认聚合同音同调字，显式映射可覆盖多音字。限 2 至 12 个有对应音节的汉字。仅对可信文件和参数使用。记录的 t 是音频流开始到触发的时间，分数是按字数归一化的最佳路径分数，不是置信概率。阈值 0.24，匹配窗口约 2.1 秒，触发后约 1 秒内不重复触发。四层各 2 帧前瞻加上前端窗口，存在约 0.28 秒的算法前瞻，未测实际说完到响铃的延时。离线短音频尾部追加 500 ms 静音，让最后几帧通过网络。

### LX06 测量

- 程序 409640 字节、模型 808716 字节、词表 10882 字节。进程 VmRSS 1128 KiB，VmHWM 1720 KiB，不含 arecord、原 Client 及 tmpfs 文件。
- 约 5 秒的官方小云样本（含尾部静音）普通 ARM 处理 975 ms，NEON 392 ms。NEON 麦克风运行 32.15 秒，处理 3198 帧。间隔 25.55 秒的两次 /proc 采样中用户态和内核态合计从 9 增至 222 ticks，按 100 Hz 约占一个核心的 8.3%。
- 直接输入官方样本及 11 条合成 PCM，Mac FP32 对照、Mac INT8、LX06 普通 ARM 和 NEON 的触发词一致。追加 6 条合成样本后，ARM NEON 共命中 12 条目标样本，6 条负样本未触发。含重复音色和相近语速，不能据此估计现场准确率。
- 同机播放回采，依次为小白小白（命中）、龙虾龙虾（命中）、小白小白（命中）、20% 振幅小白小白（漏检）、小白小黑（未触发）、你好小智（命中）、小麦小麦（未触发）、另一条龙虾龙虾（漏检）。后续需防自唤醒。
- 另一次 75 秒麦克风监听无命中，未确认有真人说出测试词。仍需真人多距离、背景噪声、长时误唤醒验证。测试结束后未保留音箱端进程或模型。

## 集成版复测

探针与内置程序共用 src/fsmn.rs。LX06 上同时运行原 Client 和集成版，启用三个唤醒词、Web UI 和 QuickJS。集成版进程稳定 RSS 约 3160 KiB，峰值 3228 KiB，不含 arecord。录音期间采样 23.55 秒累计 250 ticks，按 100 Hz 约单核 10.6%，包含日志轮询和本地服务。

0.24 阈值下同机回采命中「小白小白」「龙虾龙虾」「你好小智」，也将「小白小黑」误判为「小白小白」。调至 0.40 后单次复测「小白小黑」未触发，「你好小智」触发并进入等待提问，「小白小白」出现一次漏检。回放的问句一次被原生 ASR 听错并进入脚本、播报通用回复，另一次识别结果为空。尚未确认真人远场问答成功率。
