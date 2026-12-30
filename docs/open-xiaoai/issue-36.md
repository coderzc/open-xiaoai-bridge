# 小爱音响Pro，唤醒小爱不能打断正在输出的ai回答

> **存档副本** — 复制自 [idootop/open-xiaoai#36](https://github.com/idootop/open-xiaoai/issues/36)（仓库已归档），状态：closed，2026-12-30 复制。内容未改动，仅排版。

**sundaolin1993** @ 2025-06-18T13:15:56Z：

音响是小爱音响Pro，刷过了固件
用docker启动了migpt的服务，然后接入了豆包的模型
回答太长了，召唤“小爱同学”打断不了正在输出的回答，必须一口气说完，太痛苦了。

另外 onAIAsking onAIReplied 这几个参数在config.ts里设置了，并没有任何效果

## 评论

### fuyuntt @ 2025-06-23T15:34:49Z

把下面这段脚本放到`open-xiaoai`目录，播放语音时用这个脚本替换之前的`/usr/sbin/tts_play.sh`，这段脚本会自动检测并停止小爱自己的输出后再播放你的内容。或者你可以把检测并停止的部分单独拆出来一个脚本自己用
``` sh
#!/bin/sh
# Filepath: /data/open-xiaoai/safe_tts_play.sh
# Function: Intelligently monitor and pause the native player, then execute a custom TTS playback. Does not resume afterwards.
# Version: 2.2.1-en

# ========================= Configuration =========================
PAUSE_CMD="ubus call mediaplayer player_play_operation '{\"action\":\"pause\"}'"
# Get the text to speak from the first argument ($1) of the script
TTS_TEXT="$1"

MONITOR_TIMEOUT=1.5
POLL_INTERVAL=0.05
# ===================================================================

# --- Execution Logic ---

echo "[Safe TTS] Monitoring for native player activity (max ${MONITOR_TIMEOUT}s)..."
loops=30

i=0
while [ $i -lt $loops ]; do
    status_json=$(ubus call mediaplayer player_get_play_status)
    # Core check: see if status changes to "playing" (status: 1)
    case "$status_json" in
      *'\"status\": 1'*)
        echo "[Safe TTS] Native player is active! Pausing immediately."
        eval $PAUSE_CMD
        break
        ;;
    esac
    i=$((i+1))
    sleep $POLL_INTERVAL
done

# Regardless of whether activity was detected, execute PAUSE one more time before playback to be safe.
eval $PAUSE_CMD

echo "[Safe TTS] Playing custom TTS: $TTS_TEXT"
/usr/sbin/tts_play.sh "$TTS_TEXT"

# The script ends here. No sleep or resume steps.
echo "[Safe TTS] Finished. Player remains paused."
exit 0
```
### fuyuntt @ 2025-06-23T15:35:43Z

@idootop 这个可以加到刷机脚本里，需要的话我提个pr
### sundaolin1993 @ 2025-06-23T16:13:12Z

> 把下面这段脚本放到`open-xiaoai`目录，播放语音时用这个脚本替换之前的`/usr/sbin/tts_play.sh`，这段脚本会自动检测并停止小爱自己的输出后再播放你的内容。或者你可以把检测并停止的部分单独拆出来一个脚本自己用

 这个是要修改  Client 端  Server 端  还是刷机包？ 需要重新给音响刷机？ 
我在migpt的 docker server端  找不到这个脚本 /usr/sbin/tts_play.sh
### sundaolin1993 @ 2025-06-23T16:58:38Z

@fuyuntt  把作者提供的固件包里的 tts_play.sh 替换成你的代码 然后重新刷机 可以吗？
### fuyuntt @ 2025-06-24T15:31:42Z

ssh到音响上，保存到音响的`/data/open-xiaoai`目录，不需要重新刷机。记得 `chmod +x safe_tts_play.sh` 一下，添加执行权限
找不到`/usr/sbin/tts_play.sh`是因为migpt依赖的 client-rust的代码，这个脚本的调用在 packages/client-rust里
### idootop @ 2025-06-24T16:06:01Z

@fuyuntt 多谢反馈，你提供的脚本在某些场景下很有用 👍

不过我个人认为并不适合放到刷机脚本/固件里，而应该由使用者自己在 /data/init.sh 启动脚本或业务代码中自定义。就像你上面提到的：

> ssh到音响上，保存到音响的/data/open-xiaoai目录 ... 这个脚本的调用在 packages/client-rust里

补充一点，虽然 packages/client-rust 里也有 speakers 相关能力的封装，但实际演示程序（nodejs、python）中的 speaker 能力调用指令（script）是由 server 端下发的，灵活度极高。即使用者只需要修改对应 server 端的业务代码下发自定义的指令，即可定制自己的 play/pause 命令，完全能在 server 端做到你上面的脚本效果，无需重新刷机 or 编译更新 client。

以上，所以这是使用者自身的业务逻辑（个人期望的行为），此项目仅供演示，暂不考虑维护更多/全面的功能。
### idootop @ 2025-06-24T16:20:25Z

> 召唤“小爱同学”打断不了正在输出的回答

@sundaolin1993 你可以试试把 config.ts 文件里的 onMessage 方法改成下面的样子：

```ts
  /**
   * 自定义消息回复
   */
  async onMessage(engine, { text }) {
    if (text === "闭嘴") {
      // 当收到“小爱同学，闭嘴”时，终止当前的任何回复/音乐播放（不可恢复）
      await engine.speaker.abortXiaoAI();
      return { handled: true };
    }
  },
```

> 另外 onAIAsking onAIReplied 这几个参数在config.ts里设置了，并没有任何效果

openai-xiaoai 的 examples 演示目录下的 migpt 是基于 [migpt-next](https://github.com/idootop/migpt-next) 的，不支持旧版 [migpt](https://github.com/idootop/mi-gpt) 里的参数（ttsCommand、onAIAsking、onAIReplied 等），具体参数列表请翻阅 [migpt-next 文档](https://github.com/idootop/migpt-next/blob/cb378b4ed21ccf5033625adbd5fc3cc1e06aaad2/apps/next/README.md)。

### fuyuntt @ 2025-06-24T16:26:28Z

abortXiaoAI 我试过，在小米音响pro上不行，原生回复开始播放后 `/etc/init.d/mico_aivs_lab restart` 无法中断（原生回复播放前可以中断，但是需要抢时间，在晚上小米服务器不繁忙的时候都无法中断），会出现自定义的回复和原生回复一起播放的现象
### sundaolin1993 @ 2025-06-24T16:54:25Z

> > 召唤“小爱同学”打断不了正在输出的回答
> 
> 你可以试试把 config.ts 文件里的 onMessage 方法改成下面的样子：
> 
>   /**
>    * 自定义消息回复
>    */
>   async onMessage(engine, { text }) {
>     if (text === "闭嘴") {
>       // 当收到“小爱同学，闭嘴”时，终止当前的任何回复/音乐播放（不可恢复）
>       await engine.speaker.abortXiaoAI();
>       return { handled: true };
>     }
>   },
这个试过了  小爱音响pro不行  LX06 这个型号打断不了
### idootop @ 2025-06-24T17:00:33Z

> 自定义的回复和原生回复一起播放

@fuyuntt  多谢补充，这个现象我清楚，但目前看来除了逆向 hook 小爱原来的服务，做不到特别好的状态同步。

另外补充下为什么默认会用 /usr/sbin/tts_play.sh 播放 TTS：主要是为了通过阻塞执行，方便流式响应续播下一句。

理论上也可以通过非阻塞的 mibrain 来 tts 然后循环监听播放状态处理续播时机（原理同旧版 migpt），这种方式可以做到播放下一句/唤醒小爱时，自动终止 TTS 的 AI 回复（因为此时原来的小米服务会自动维护播放状态），就不会再出现自定义的回复和原生回复一起播放的现象了。

我这里只提供思路，具体怎么实现可以自己研究研究。
### idootop @ 2025-06-24T17:06:07Z

> 这个试过了 小爱音响pro不行 LX06 这个型号打断不了

@sundaolin1993 你也可以自己改下 abortXiaoAI 下发的指令，简单粗暴一点可以直接 kill 掉播放相关的进程。

条条大路通罗马，多试试看。

<img width="1008" alt="Image" src="https://github.com/user-attachments/assets/68b4256a-590b-487b-a5d1-cfae6f9d1562" />
### sundaolin1993 @ 2025-06-24T17:08:12Z

> > 这个试过了 小爱音响pro不行 LX06 这个型号打断不了
> 
> 你也可以自己改下 abortXiaoAI 下发的指令，简单粗暴一点可以直接 kill 掉播放相关的进程。

@idootop 
这里我也试过了， 但是我发现每次小爱说话都会调用这个方法，这里kill掉播放相关进程，小爱同学直接变哑巴= =
所以我觉得这好像是逻辑上的bug？ 

另外如果通过 “闭嘴” 这种指令让小爱停止输出的话，在小爱同学输出ai回答的时候，呼叫小爱同学会很抽象，一边应答，一边还在继续输出ai的回答
### abiuDoIT @ 2025-07-08T14:11:22Z

> 理论上也可以通过非阻塞的 mibrain 来 tts 然后循环监听播放状态处理续播时机（原理同旧版 migpt），这种方式可以做到播放下一句/唤醒小爱时，自动终止 TTS 的 AI 回复（因为此时原来的小米服务会自动维护播放状态），就不会再出现自定义的回复和原生回复一起播放的现象了。

实践了，确实是可以的，所有逻辑都放在onMessage里面处理。一开始就 pause (engine.speaker.setPlaying(false);) ，然后把自己的TTS输出拆句，循环播完，每播放一句就pause一次。
不是很完美，因为小爱自己的回答可能会在某一句中间插进来，不过也在接受范围内。
### abiuDoIT @ 2025-07-19T06:38:56Z

补充一下我的写法，在一开头就会轮询停止语音输出，直到await setText(text)函数调用完成，text也会自动分句，尽量避免被原有小爱回答插入。

```
function getPlayer() {
      const res = {
        text: '',
        resolve: (value: unknown) => { }
      }
      const handler = new Promise(resolve => {
        res.resolve = resolve
      })
      async function run() {
        for (let i = 0; i < 50; i++) {
          await engine.speaker.setPlaying(false);
          if (res.text) {
            for (const text of res.text.split(/!|,|，|。|\n/)) {
              await engine.speaker.play({ text, blocking: true });
              await engine.speaker.setPlaying(false);
            }
            await engine.speaker.setPlaying(false);
            res.resolve('已结束');
            return;
          }
          await sleep(100);
        }
      }
      run();
      return async function setText(text: string) {
        res.text = text || '已结束'
        return handler;
      }
    }

    if (text.includes('你的关键词')) {
      const setText = getPlayer();
      const answer = await askYourAI(text);
      await setText(answer)
      return { handled: true }
    }
```
### gdisk @ 2026-01-16T10:03:08Z

> 补充一下我的写法，在一开头就会轮询停止语音输出，直到await setText(text)函数调用完成，text也会自动分句，尽量避免被原有小爱回答插入。

请问这段代码是哪个文件里的？