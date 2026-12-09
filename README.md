# Light Chaser · 手势聚光灯

用摄像头里的手，驱动一束暖色聚光灯。

- **识别引擎**：MediaPipe Tasks Vision `GestureRecognizer`（GPU delegate）
- **模型**：本地 `gesture_recognizer.task`
- **运行时**：全部本地 `vendor/`（不联网、不下载任何远程权重）
- **绘制**：p5.js 1.9.0（本地）

---

## 文件夹内容

| 路径 | 大小 | 作用 |
| --- | --- | --- |
| `index.html` | 5.7 KB | 页面结构 / 样式 / 启动遮罩 / HUD / 摄像头预览 + 骨架层 |
| `sketch.js` | 57 KB | 全部逻辑：识别、主场景、三个互动空间、转场、输入 |
| `audio.js` | 8 KB | 程序化背景音乐（Web Audio 合成，无音频文件） |
| `gesture_recognizer.task` | 8.0 MB | **手势识别模型本体** |
| `vendor/p5.min.js` | 1.0 MB | p5.js 绘图库 |
| `vendor/tasks-vision/vision_bundle.js` | 152 KB | MediaPipe Tasks Vision 运行时 |
| `vendor/tasks-vision/wasm/vision_wasm_internal.js` | 329 KB | WASM 胶水代码 |
| `vendor/tasks-vision/wasm/vision_wasm_internal.wasm` | 14.0 MB | WASM 推理内核（GPU delegate 必需） |
| `README.md` | 本文件 | — |
| `start.cmd` | 一键启动本地服务器并打开浏览器（双击即可） | — |
| `serve.ps1` | 上面那个启动脚本用的极简静态服务器（零依赖，MIME 已按 `.js/.wasm` 配好） | — |

`gesture_recognizer.task` 是 MediaPipe 官方手势 bundle，zip 打开后是：

```
 7819105  hand_landmarker.task         ← 手掌检测 + 21 关键点
  554062  hand_gesture_recognizer.task ← 手势分类（7 类）
```

## 怎么运行

**双击 `start.cmd`**（会弹一个黑窗口，它开着 = 服务器在跑；关掉它 = 停止），浏览器会自动打开 <http://127.0.0.1:5500/>。

`start.cmd` 用的是自带的 `serve.ps1`（纯 PowerShell，**不需要 Python / Node**，`.js`、`.wasm` 的 MIME 已按前端要求写死）。

其它方式也行：

- VS Code 里右键 `index.html` → **Open with Live Server**
- 自己起服务器，但注意 `.js` 必须返回 JS 类型、`.wasm` 返回 `application/wasm`：
  ```powershell
  python -m http.server 5500    # 注意：本机 python 可能只是微软商店占位符
  ```

> ⚠️ 不要双击 `index.html`（`file://`）：浏览器会拦掉 ES module 和 WASM 的加载，且不给摄像头权限。
> 第一次打开要编译 14 MB 的 WASM（约 1~3 秒），之后浏览器会缓存；启动时还会在「加载中」阶段预热一次推理（编译 GPU 着色器），所以点「开启摄像头」后可能要等 1~3 秒遮罩才淡出，属正常。
> **页面本身不发任何外网请求**，断网也能跑。

## 在手机上打开

浏览器只允许在 **HTTPS 或 localhost** 下使用摄像头，所以：

- ✅ 用 Cloudflare 的 `https://…` 链接（Pages 或 Tunnel）——直接就能开摄像头
- ❌ 用局域网地址 `http://192.168.x.x:5500`——手机浏览器会拒绝摄像头（不是安全上下文）

注意两点：

1. **第一次仍要下 23 MB**，建议手机先在 Wi-Fi 下打开一次，之后有缓存。
2. iPhone 需要 **iOS 16.4+**（MediaPipe 的 WASM 用到 SIMD 指令）；Android 用较新的 Chrome 即可。

手机竖屏时界面会自动缩小 HUD、把预览窗改成 120×90，不影响桌面布局。

## 交互

| 操作 | 效果 |
| --- | --- |
| 手掌移动 | 光斑跟随手腕（低通平滑 + 缓动） |
| 手靠近 / 远离镜头 | 手掌在画面里越大 → 光斑越大（60 ~ 380 px） |
| 握拳 `Closed_Fist` | 熄灭聚光灯（连续 3 次判定才生效） |
| 摊掌 `Open_Palm` | 重新点亮 |
| **食指单指 `Pointing_Up`** | 边走边留下**光痕**，约 2.8 秒淡出 |
| **比 OK `OK`** | 切换**背景底色**：墨黑 → 深紫 → 藏青 → 藏蓝 → 深红 |
| **竖大拇指 `Thumb_Up`** | 随机换**光斑形状**：圆形 / 星形 / 月牙 / 六边形 / 四叶草 |
| **比耶 `Victory`** | 光斑压在特殊图形上时 → **进入它的互动空间**；在空间里比耶 → 返回 |
| `空格` | 手动开关灯 |
| `[` / `]` | 微调远近灵敏度（校准光斑大小范围） |
| `R` | 重置校准 |
| `M` | 切换镜像 |
| `S` / `B` | 手动换形状 / 换背景（不用比手势也能试） |
| `V` | 静音 / 恢复音乐 |
| `G` | 手动进出场景（调试用） |
| 鼠标 | 没有手的时候，鼠标也能带着光斑走 |

### 三个新玩法

1. **光痕**：食指单指伸出时，光斑每移动一点就在地面留下一个印记，形状跟随当前光斑形状，2.8 秒内慢慢化开；最多同时存在 90 个。
2. **换背景**：比一个 OK 手势（拇指和食指捏在一起、其余手指伸直）即可切换，背景在 5 种深色之间平滑过渡（1.2 秒冷却）。模型自带的 7 类手势里没有 OK，这是用关键点自己判的：拇指尖↔食指尖距离小于手掌尺度的 0.55，且中指/无名指/小指至少两根伸直；连续 4 帧才算数。快速左右横扫也能触发（备用，判定较严）。
3. **换形状**：比赞一次随机换一种形状，四叶草是 **8%** 概率的小彩蛋——出现时背景变深绿、底下的小光点变嫩黄；再比一次赞就换走。

右上角 HUD：`是否检测到手 / 当前手势 / 灯光 / 当前场景 + 光斑形状 + 背景 / 渲染 FPS · 识别 fps · 单帧推理 ms · delegate · 运行时代码来源`。
右下角是 160×120 摄像头预览，检测到手时会叠 21 点骨架——**这两块就是排查"识别不到手"的第一现场**。

## 主场景：手电筒 + 漂浮的几何图形

整块画面盖着一层**纯色遮罩**：光斑之外什么都看不见，只有背景色；光斑相当于一支手电筒，扫到哪里才照亮哪里的图形。关灯（握拳）时整屏就是一块纯色。

被照亮的地方是 **44 个不规则多边形**：每个图形顶点数、半径、旋转速度都是随机的，颜色取自一组偏灰的暖/冷色（沙金、青、紫、陶土、石板蓝、苔、藕），被光斑扫到时变亮、微微放大。**三个特殊图形**（琥珀六边形「流沙」、青色星形「万花筒」、淡紫圆形「抓光点」）带一圈小点组成的光环，是进入空间的入口。

遮罩的实现：`drawMaskOverlay()` 在一块离屏 `p5.Graphics` 上铺满当前背景色，再用 `destination-out` + 径向渐变在光斑位置挖一个软边洞，最后整块贴回画布。光痕（指一指留下的印记）画在遮罩**之上**，所以人走开后它们还留在黑暗里慢慢熄灭。

进入方式：把光斑压到特殊图形上（会提示「比耶进入」），比一个 V 字手势。镜头会以这个图形为圆心放大到铺满屏幕，背景同时过渡成该图形的深色版本。

## 三个互动空间

| 空间 | 玩法 |
| --- | --- |
| **流沙** | 一千多粒沙按网格铺满画面，每粒有自己的"家"。手经过时沙粒被往外推 + 绕着手旋转，形成漩涡；手离开后靠弹簧力慢慢铺回去。移动快的沙粒会拖一条短尾巴。 |
| **万花筒** | 手的运动轨迹被实时记录，然后以画面中心为轴镜像成 10 个花瓣，颜色在青 / 紫 / 金之间轮换；中心还有一圈跟着转的放射花。 |
| **抓光点** | 画面上同时有 2 个脉动的光点，把手停在上面约 0.18 秒就算抓住，爆开一圈涟漪并计分，随即在别处刷出新的。 |

三个空间都用**手势**交互（光斑=手的映射位置），比耶随时返回主界面。

## 音乐

五段背景音乐全部是**程序化生成**的（`audio.js`，Web Audio 的振荡器 + 卷积混响），没有任何音频文件，所以：

- 不占体积、不涉及版权，断网也在响
- 切换场景时用 0.4 秒淡出淡入过渡，不会硬切
- **主界面**：慢速暖色 pad + 稀疏铃音
- **流沙**：更低更空，带一点风声噪声
- **万花筒**：高音区分解和弦，闪烁感
- **抓光点**：轻快的拨弦
- **四叶草彩蛋**：明亮上扬

`V` 键静音。想换成真实音乐的话：在 `audio.js` 里把 `Music.play(name)` 改成切 `<audio>` 的 `src` 即可，外部调用不用动；也可以把 mp3 放进文件夹后告诉我，我帮你接。
## 为什么比 ml5 快

1. **不再用 tfjs**：ml5 1.x 的 `handPose` 底层是 TensorFlow.js，每帧要 `canvas → tensor → GPU → readPixels` 来回搬；这里用 MediaPipe 原生 Graph，输入直接是 `<video>`。
2. **GPU delegate**：`baseOptions.delegate = "GPU"` 走 WebGL2；不可用时自动回退 CPU（WASM）。
3. **只在有新帧时推理**：`video.currentTime` 没变就跳过。
4. **推理与绘制解耦**：绘制恒定 60fps，推理按 `detectInterval` 抽样，并按实测单帧耗时**自适应**在 1~4 帧之间浮动（>26 ms 降频，<11 ms 提频）。
5. **单手 + 640×480**：`numHands: 1`。

实测（无头 Chrome + 软件 WebGL/SwiftShader，最差情况）：单帧推理约 19~23 ms，识别 16~19 fps，绘制稳定 60 fps；独显/核显正常机器上会明显更快。

## 换模型 / 调参

| 想改什么 | 改哪里（`sketch.js` 顶部） |
| --- | --- |
| 换一个 `.task` 文件 | `MODEL_PATH`（放同目录改文件名即可，不用动代码） |
| 识别两只手 | `loadGestureModel()` 里的 `numHands` |
| 推理频率 | `detectInterval` / `DETECT_INTERVAL_MIN` / `DETECT_INTERVAL_MAX` |
| 光斑大小 ↔ 远近 | `handNear` / `handFar`，或运行时按 `[` `]` |
| 升级 MediaPipe 运行时 | 换 `vendor/tasks-vision/` 下的文件，并同步 `MP_VERSION` |

## 启动失败怎么办

遮罩上的红字现在会带上**具体卡在哪一步、哪个文件、HTTP 状态**，对照这张表：

| 提示里出现 | 含义 | 处理 |
| --- | --- | --- |
| `不能用 file:// 直接打开` | 双击了 index.html | 双击 `start.cmd`，或用 Live Server |
| `本地【运行时脚本】… HTTP 404` | `vendor/tasks-vision/vision_bundle.js` 没被服务器找到 | 确认 `vendor\` 目录完整、服务器根目录是这个文件夹 |
| `本地【WASM 运行时】… HTTP 404` | `vendor/tasks-vision/wasm/` 缺失 | 同上，`.js` 和 `.wasm` 两个文件都要在 |
| `本地【手势模型】… HTTP 404` | `gesture_recognizer.task` 不在根目录 | 把模型放回去 |
| `请求失败（网络不可达 / 被拦截）` | 本地文件都读不到，多半是服务器没起在 127.0.0.1 | 用 `start.cmd` 重开 |
| `请求摄像头 超时` / `NotAllowedError` | 摄像头权限被拒或没设备 | 地址栏允许摄像头，或用有摄像头的机器 |
| `加载手势模型 超时` | 5 分钟内没下完 23 MB（网络太慢） | 见下面「为什么公网链接第一次很慢」 |

浏览器的 F12 控制台里会有完整的分步日志（`[Light Chaser] 本地 来源加载失败（…）`）。

## 为什么公网链接第一次很慢

首次加载要下载 **23 MB**（WASM 14.7 MB + 模型 8.4 MB），这是 MediaPipe 的固定体积，没有更小的版本。实测（限速模拟）：

| 下行带宽 | 首次加载耗时 |
| --- | --- |
| 本地 / 千兆 | < 1 秒 |
| 20 Mbps | ~11 秒 |
| 4 Mbps | ~47 秒 |
| 1 Mbps | ~3 分钟 |

所以：

- **本地 `127.0.0.1` 开发秒开**；一旦换成 Cloudflare 之类的公网链接，第一次就要真下这 23 MB，手机上用 4G 很容易超过一分钟。之前的 45 秒超时就是在这里触发的，现在放宽到 5 分钟，并且界面上会实时显示「已 N 秒」和当前阶段。
- **只有第一次慢**：服务器会带 `ETag` / `Last-Modified`（`serve.ps1` 还给静态资源加了 1 天缓存），之后刷新只做 304 校验，不会再下 23 MB。
- 第一次建议在 Wi-Fi 下打开一次，之后就快了；临时看一眼没必要用公网链接，直接开 `http://127.0.0.1:5500/` 最省事。

## 排查「识别不到手」

1. **右下角预览有没有画面**？没有 → 摄像头没起来，遮罩上会写失败原因。
2. 预览里**手是不是完整入画**？MediaPipe 需要手掌大部分可见，贴太近、出画、逆光都会丢。
3. HUD 的 **识别 fps / ms** 是 0 或很大？为 0 说明推理没跑（看控制台）。
4. 有骨架但没有手势名 → 手在，但没匹配到 7 类之一，属正常（HUD 显示 `—`），光斑照样跟随。
5. 只想验证"光斑映射"而不开摄像头：控制台里

```js
LightChaser.feedLandmarks(
  Array.from({ length: 21 }, (_, i) => ({ x: 0.5, y: 0.5, z: 0 }))
    .map((p, i) => (i === 9 ? { ...p, x: 0.6, y: 0.4 } : p)),
  "Open_Palm"
);
LightChaser.getStatus(); // { started, modelReady, delegate, runtime, detectFps, detectMs, error }
```

## 控制台可用的接口

```js
LightChaser.getState();        // 位置 / 半径 / 灯光 / 手势 / 形状 / 背景 / 光痕数量
LightChaser.setShape("star");  // circle | star | crescent | hexagon | clover
LightChaser.cycleShape();      // 等于比一次赞
LightChaser.setBackground(2);  // 0 墨黑 1 深紫 2 藏青 3 藏蓝 4 深红
LightChaser.cycleBackground(); // 等于横扫一次
LightChaser.getImprints();     // 当前光痕数量
LightChaser.enterSpace("sand");   // 直接进空间：sand / kaleido / catch
LightChaser.exitSpace();          // 回主界面
LightChaser.getScene();           // main | sand | kaleido | catch
Music.current();                  // 当前 BGM：main / sand / kaleido / catch / clover
Music.toggleMute();               // 静音切换
```

调试小技巧：`LightChaser.feedLandmarks(手形, "Thumb_Up")` 连喂 4 次就能触发一次换形状，不用真的比手势。

## 关于 ml5

旧版 `p5.js + ml5.js HandPose` 的所有内容（`ml5.js`、旧 `.task`、三个旧版脚本、ml5 的识别链路）已删除。
git 历史里还能找回旧版本：

```powershell
git restore . && git clean -fd
```
