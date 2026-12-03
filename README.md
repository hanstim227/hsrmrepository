# RoboMaster 视觉任务仓库（装甲板识别 / 前哨站状态估计）

RoboMaster 视觉组任务仓库：每个任务用 C++ + OpenCV 实现，CMake 构建，Visual Studio 2026 调试。

| 任务 | 位置 | 内容 |
| --- | --- | --- |
| 装甲板识别（传统视觉） | 仓库根目录 | 输入一张前哨站图片，自动找出可见装甲板，输出灯条候选、外接框、中心点与四角点，并保留颜色 mask 与标注图便于检查 |
| 前哨站旋转状态估计与距离滤波 | [`outpost-state/`](outpost-state/README.md) | 逐帧检测 + PnP，跨帧关联三块装甲板，估计旋转中心 / 旋转角 / 角速度，并对装甲板中心到光心的斜距做一维滤波（含屏蔽运行与定量测试） |

![正常运行检测到 1 块装甲板](docs/images/运行截图1-正常运行检测到1块装甲板.png)

## 目录结构

```
.
├── CMakeLists.txt     构建脚本（OpenCV 由 OpenCV_DIR 指定，不写死本机路径）
├── src/
│   ├── main.cpp       命令行入口：读图 → detectFrame() → 保存结果 → 终端/文本输出
│   ├── detect.h       数据结构、可调参数 DetectParams、单帧接口 detectFrame()
│   └── detect.cpp     颜色分割、灯条候选、灯条配对、四角点、绘制
├── images/            测试输入图（验收主图 + 4 张自测帧）
├── docs/
│   ├── 说明.md        设计记录：阈值选型、几何条件、测试与问题复盘
│   └── images/        运行截图 1~5
└── output/            程序运行生成，已 gitignore
```

## 环境要求

| 依赖 | 版本 |
| --- | --- |
| CMake | ≥ 3.16（本机验证 4.3） |
| Visual Studio | 2026（"Visual Studio 18 2026" 生成器，产出 `.slnx`） |
| OpenCV | 5.0.0 Windows 预编译包（vc16，可与 VS2026 直接链接） |
| C++ 标准 | C++17 |

## 构建与运行

```bat
:: 配置（OpenCV_DIR 指向 OpenCV 包里的 build 目录）
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 -DOpenCV_DIR="<你的路径>/opencv/build"

:: 编译
cmake --build build --config Release
```

Visual Studio 里调试：打开 `build\ArmorDetect.slnx`，按 **F5**（工作目录已由 CMake 设为仓库根目录，相对路径可直接用）。

命令行运行：

```bat
build\Release\ArmorDetect.exe                                    :: 默认读 images/outpost_frame.png
build\Release\ArmorDetect.exe images\selftest_f300.png           :: 换一张图
build\Release\ArmorDetect.exe --min-area 100000                  :: 阈值过严，验证"0 候选"路径
build\Release\ArmorDetect.exe images\outpost_frame.png --show    :: 额外弹出结果窗口
build\Release\ArmorDetect.exe --help
```

| 参数 | 作用 |
| --- | --- |
| `图片路径` | 输入图，默认 `images/outpost_frame.png` |
| `--out <目录>` | 结果输出目录，默认 `output` |
| `--min-area <像素>` | 灯条候选最小轮廓面积，默认 25 |
| `--show` | 用 `imshow` 显示结果窗口 |
| `--help` | 用法说明 |

退出码：`0` 正常（含 0 个候选）、`2` 图片读取失败、`3` 结果保存失败。

## 输出

`output/` 下每次运行生成：`mask_red.png`、`mask_blue.png`（颜色分割）、`bars_candidates.png`（灯条候选与编号）、`armor_result.png`（外接框 + 四角点 0~3 + 中心点）、`armor_zoom_1.png`（结果区 4 倍放大），以及和终端一致的 `result.txt`。

## 算法概要

1. **颜色分割**：HSV 双区间 `inRange`（红色在色相环跨 0 点，分两段合并）；用 `S≥110、V≥140` 把自发光灯条与红色海报/墙面反光分开。
2. **形态学**：竖向闭运算 3×9 把灯珠阵列连成整根灯条，再 3×3 开运算去噪点。
3. **灯条候选**：`findContours` → `minAreaRect` → 面积 ≥ 25 px²、长边 18~120、短边 2~30、长宽比 ≥ 1.8、与竖直方向夹角 ≤ 30°。
4. **配对**：同色候选两两组合，检查长度相近、上下齐平、间距比例、平行度、竖直重叠、整板宽高比 6 条相对比例条件，按打分贪心保留并做 NMS。
5. **四角点**：左灯条取靠左两点、右灯条取靠右两点，按 x+y / x−y 重排为 **0 左上 → 1 右上 → 2 右下 → 3 左下**，与倾斜无关，可直接作为后续 `solvePnP` 的输入约定。

阈值与参数全部集中在 `src/detect.h` 的 `DetectParams` 里，不在各函数中散落。

## 测试与文档

- 验收主图 `images/outpost_frame.png`：红色候选 3 根 → 装甲板 1 块（中心 574.5, 716.5，宽高比 2.35）。
- 自测：`selftest_f300/f490/f900` 各检出 1 块，`selftest_f150`（灯条侧向）正常返回 0 候选。
- 异常路径：图片不存在（退出码 2）、面积阈值过严（0 候选但正常退出）均已截图记录。
- 完整设计记录、阈值选型理由、3 个实际踩过的坑与修改过程见 **[docs/说明.md](docs/说明.md)**。

| | |
| --- | --- |
| ![读取失败](docs/images/运行截图2-图片路径不存在时读取失败.png) | ![0 候选](docs/images/运行截图3-面积阈值过严输出0个候选.png) |
| ![自测帧 490](docs/images/运行截图4-自测帧490检测到1块装甲板.png) | ![VS 工程](docs/images/运行截图5-在VisualStudio中打开工程.png) |

## 分支约定

- `main` 始终可编译、可运行。
- 新任务从 `main` 开分支，命名用 `task/<任务名>`（不再用日期区间），完成后开 PR 合回 `main`。
- 仓库根目录的 `build/`、`output/`、`*.zip` 等产物不入库（见 `.gitignore`）；
  阶段子目录（如 `outpost-state/output*/`）里的运行输出是交付物，故意入库。

## License

[MIT](LICENSE) © 2026 hanstim227
