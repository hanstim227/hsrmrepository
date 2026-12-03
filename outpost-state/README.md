# RoboMaster 前哨站旋转状态估计与一维距离滤波（C++ / OpenCV / CMake）

RoboMaster 视觉组任务仓库：给定一段前哨站旋转视频，逐帧检测装甲板并做 PnP 位姿解算，
跨帧关联三块装甲板，估计前哨站的**三维旋转中心 C、旋转角 theta、角速度 omega**，
并对**同一块装甲板中心到相机光心的直线距离**做一维滤波（含人工序列定量测试）。
C++ + OpenCV 5 实现，CMake 构建，Visual Studio 2026 调试，程序只读视频、逐帧因果处理。

![正常运行汇总](screenshots/运行截图1-正常运行输出.png)

## 结果摘要（`outpost.avi`，1280×1024，119.997728 FPS，4210 帧）

| 项目 | 结果 |
| --- | --- |
| 状态有效帧 | 2530 / 4210 = **60.1%**，全程单段 `segment_id=0` |
| 相位映射选择 | A：`delta_minus=+2π/3, delta_plus=−2π/3`，RMSE 0.0749 m（B=0.0872 m，比值 0.858 ≤ 0.9） |
| 旋转中心 / 轴 / 角速度 | `C=(0.199, 0.360, 3.032) m`，`a=(−0.0053,−0.9918,−0.1279)`，`omega=−2.524 rad/s` |
| 模型拟合残差 | n=2533，中位 43.6 mm，p90 104.9 mm |
| 换板样例 | 5 处；示例 f980(plus) → f984(middle)，33 ms，theta 连续、无 2π/3 额外跳变 |
| 屏蔽运行（1200–1259 共 60 帧） | 全部 `masked`、程序不中止；f1260 立即恢复 valid，`segment_id` 仍为 0 |
| 距离滤波定量测试 | 稳定段 MAE 0.0067 / 0.0059 m（原始 0.0135）、异常点 0.0086 m（原始 0.4）、阶跃延迟 0.19 s |

![换板样例](output_normal/plots/fig_handover.png)

## 目录结构

```
.
├── CMakeLists.txt        构建脚本（OpenCV_DIR 指定，不写死本机路径）
├── config.h              全部参数：相机、装甲板模型、检测/配对/质量/状态估计/滤波阈值
├── detect.h/.cpp         单帧检测：HSV 灯条 → 筛选 → 二次暗灯条检测 → 配对 → 四角点 → PnP → 质量筛选
├── state_est.h/.cpp      旋转模型拟合（7 参数 LM）、相位映射选择、板号关联、逐帧状态更新
├── distfilter.h/.cpp     一维距离滤波（中值3 + 过去窗滑动平均，按板号分实例）
├── main.cpp              命令行入口：视频运行 / 屏蔽运行 / 滤波定量测试 / 拟合自检
├── tools/                验证脚本（matplotlib 出图、屏蔽对照、距离统计、CSV 合同自检）
├── samples/synth_init.csv  拟合自检用的合成观测
├── screenshots/          运行截图（正常、屏蔽、滤波测试、VS 编译、命令行编译）
├── output_normal/        正常运行输出 + plots/ 图表
├── output_masked/        屏蔽运行输出 + 1080–1379 逐帧对照
├── output/               滤波定量测试输出 + plots/filter_test.png
└── 说明.md               设计说明：方法、阈值、初始化与更新、滤波器参数、验证统计、踩坑
```

## 环境要求

| 依赖 | 版本 |
| --- | --- |
| CMake | ≥ 3.16（本机验证 4.3，随 VS 2026 自带） |
| Visual Studio | 2026（"Visual Studio 18 2026" 生成器，产出 `.slnx`） |
| OpenCV | 5.0.0 Windows 预编译包（vc16，可与 VS2026 直接链接） |
| C++ 标准 | C++17 |
| Python（仅出图用） | 3 + numpy / matplotlib / opencv-python |

视频 `outpost.avi`（约 15 MB）不入库：放到 `config.h` 里 `cfg::VIDEO_PATH` 指向的位置，
或用 `--video <路径>` 指定。

## 构建与运行

```bat
:: 配置（OpenCV_DIR 指向 OpenCV 包里的 build 目录）
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 -DOpenCV_DIR="<你的路径>/opencv/build"

:: 编译
cmake --build build --config Release
```

OpenCV 运行库会由 CMake 的 post-build 步骤自动拷到 exe 旁边（含读视频必需的
`opencv_videoio_ffmpeg*_64.dll`）。Visual Studio 里打开 `build\OutpostStateCpp.slnx` 按 **F5**。

```bat
build\Release\OutpostStateCpp.exe --out output_normal                     :: 正常运行
build\Release\OutpostStateCpp.exe --out output_masked --mask 1200 1260    :: 屏蔽运行
build\Release\OutpostStateCpp.exe --filter-test --out output              :: 距离滤波定量测试
build\Release\OutpostStateCpp.exe --probe-fit samples/synth_init.csv      :: 拟合自检
```

出图与统计（读取上面生成的 CSV）：

```bat
python tools\make_plots.py output_normal
python tools\plot_filter_test.py
python tools\compare_runs.py
python tools\check_csv.py
```

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `observations.csv` | 一帧中的一个装甲板候选（角点、中心、板号、PnP、重投影误差、是否参与状态/滤波、原因） |
| `states.csv` | 每个解码帧一行（状态、段号、主板号、C、a、theta、omega） |
| `filter_test.csv` | 人工序列 601 个采样点（n、time_s、reference_m、observed_m、filtered_m） |

详见 [说明.md](说明.md)。

## 说明

- 检测与 PnP 沿用前一阶段（装甲板识别）的流程与阈值，本阶段新增跨帧关联、旋转状态估计与距离滤波。
- 代码在 AI 编码助手辅助下完成，作者逐项运行验证；使用的第三方库仅 OpenCV 与 matplotlib。
