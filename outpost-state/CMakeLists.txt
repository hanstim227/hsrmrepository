# ============================================================
# 前哨站整体旋转状态估计与滤波 —— CMake 配置文件
#
#   配置（OpenCV_DIR 指向本机 OpenCV 解压目录下的 build 文件夹）：
#     cmake -S . -B build -G "Visual Studio 18 2026" -A x64 -DOpenCV_DIR="E:/新建文件夹/opencv/build"
#   编译：
#     cmake --build build --config Release
#   之后用 Visual Studio 打开 build/OutpostStateCpp.slnx，按 F5 运行
# ============================================================
cmake_minimum_required(VERSION 3.16)

project(OutpostStateCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)

#   main.cpp       命令行入口、逐帧管道、CSV 输出、滤波定量测试
#   detect.cpp     灯条分割/筛选/配对、四角点、PnP、质量筛选
#   state_est.cpp  旋转模型拟合、相位映射选择、板号关联、逐帧状态更新
#   distfilter.cpp 一维距离滤波器
add_executable(OutpostStateCpp
    main.cpp
    detect.cpp
    state_est.cpp
    distfilter.cpp
)

target_include_directories(OutpostStateCpp PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(OutpostStateCpp PRIVATE ${OpenCV_LIBS})

# 源文件是 UTF-8，控制台中文要靠 /utf-8 + SetConsoleOutputCP(CP_UTF8)
if (MSVC)
    target_compile_options(OutpostStateCpp PRIVATE /utf-8 /W3)
    target_compile_definitions(OutpostStateCpp PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# F5 运行时的工作目录 = 项目根目录，输出目录用相对路径
set_target_properties(OutpostStateCpp PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

# 编译后把 OpenCV 运行库 DLL 复制到可执行文件旁边，双击 exe 也不会缺 DLL
# （videoio 的 ffmpeg/msmf 插件 DLL 是读视频必需的）
file(GLOB OPENCV_RUNTIME_DLLS "${OpenCV_DIR}/x64/vc16/bin/opencv_world*.dll"
     "${OpenCV_DIR}/x64/vc16/bin/opencv_videoio_*.dll")
if (OPENCV_RUNTIME_DLLS)
    add_custom_command(TARGET OutpostStateCpp POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${OPENCV_RUNTIME_DLLS} $<TARGET_FILE_DIR:OutpostStateCpp>
        COMMENT "复制 OpenCV 运行库 DLL 到可执行文件目录"
    )
endif()
