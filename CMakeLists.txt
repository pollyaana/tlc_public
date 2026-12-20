cmake_minimum_required(VERSION 3.16)
project(tlc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(TLC_SANITIZE "Build with AddressSanitizer + UBSan" OFF)
option(TLC_LIBFUZZER "Build libFuzzer target (clang)" OFF)
option(TLC_PROFILE "Build with -pg for gprof" OFF)
option(TLC_BUILD_ANALOGS "Build analogs from analogs/ if their dependencies are found" ON)

if(TLC_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()
if(TLC_PROFILE)
  add_compile_options(-pg -g)
  add_link_options(-pg)
endif()
set(TLC_WARNINGS -Wall -Wextra -Wpedantic)  # только для собственного кода, не для аналогов

# ---------- библиотека ----------
add_library(tlc src/tropical.cpp src/solver.cpp)
target_include_directories(tlc PUBLIC include)
target_compile_options(tlc PRIVATE ${TLC_WARNINGS})

add_executable(tlc_cli apps/tlc_cli.cpp)
target_link_libraries(tlc_cli tlc)
target_compile_options(tlc_cli PRIVATE ${TLC_WARNINGS})
set_target_properties(tlc_cli PROPERTIES OUTPUT_NAME tlc)

# ---------- тесты, фаззер, бенчмарк ----------
enable_testing()
add_executable(tlc_tests tests/test_main.cpp)
target_link_libraries(tlc_tests tlc)
target_compile_options(tlc_tests PRIVATE ${TLC_WARNINGS})
add_test(NAME unit COMMAND tlc_tests ${CMAKE_SOURCE_DIR}/data)

add_executable(tlc_fuzz fuzz/fuzz_tlc.cpp)
target_link_libraries(tlc_fuzz tlc)
target_compile_options(tlc_fuzz PRIVATE ${TLC_WARNINGS})
add_test(NAME fuzz_smoke COMMAND tlc_fuzz 5000 1)

if(TLC_LIBFUZZER)
  add_executable(tlc_libfuzzer fuzz/fuzz_tlc.cpp)
  target_compile_definitions(tlc_libfuzzer PRIVATE TLC_LIBFUZZER)
  target_compile_options(tlc_libfuzzer PRIVATE -fsanitize=fuzzer,address)
  target_link_options(tlc_libfuzzer PRIVATE -fsanitize=fuzzer,address)
  target_link_libraries(tlc_libfuzzer tlc)
endif()

add_executable(bench_kernels bench/bench_kernels.cpp src/tropical.cpp)
target_include_directories(bench_kernels PRIVATE include)

# ---------- аналоги ----------
# Исходники лежат в analogs/ (с исправлениями, оригиналы — analogs/originals/).
# Зависимости (Ubuntu): libeigen3-dev (>= 3.4), qtbase5-dev или qt6-base-dev, libcln-dev, pkg-config.
# Если зависимость не найдена, соответствующий аналог пропускается с сообщением.
if(TLC_BUILD_ANALOGS)
  set(ANALOG1_DIR ${CMAKE_SOURCE_DIR}/analogs/igglushkov-decision-models CACHE PATH "analog 1 sources")
  set(ANALOG2_DIR ${CMAKE_SOURCE_DIR}/analogs/MaxAlgebra/src CACHE PATH "analog 2 sources (folder with lib/ and cli/)")

  find_package(Eigen3 3.3 QUIET NO_MODULE)
  if(NOT Eigen3_FOUND)
    message(WARNING "Eigen3 not found -> analogs are skipped (sudo apt install libeigen3-dev)")
  else()
    # --- аналог 1: igglushkov/decision-models (без GUI) ---
    find_package(QT NAMES Qt6 Qt5 QUIET COMPONENTS Core)
    if(QT_FOUND)
      find_package(Qt${QT_VERSION_MAJOR} QUIET COMPONENTS Core)
    endif()
    if(NOT QT_FOUND OR NOT TARGET Qt${QT_VERSION_MAJOR}::Core)
      message(WARNING "QtCore not found -> analog1_cli skipped (sudo apt install qtbase5-dev)")
    else()
      set(A1 ${ANALOG1_DIR}/trunk/core)
      add_executable(analog1_cli
        ${ANALOG1_DIR}/tools/headless_cli.cpp
        ${A1}/src/decision_methods/ahp_decision_method.cpp
        ${A1}/src/decision_methods/gm_decision_method.cpp
        ${A1}/src/decision_methods/tropical.cpp
        ${A1}/src/decision_methods/tropical_decision_method.cpp
        ${A1}/src/decision_methods/utils.cpp
        ${A1}/src/decision_model.cpp
        ${A1}/src/decision_models_db.cpp)
      target_include_directories(analog1_cli PRIVATE include ${A1}/include ${A1}/include/decision_methods)
      target_link_libraries(analog1_cli Eigen3::Eigen Qt${QT_VERSION_MAJOR}::Core)
      message(STATUS "analog1_cli: enabled (Qt${QT_VERSION_MAJOR})")
    endif()

    # --- аналог 2: MaxAlgebra (точная арифметика на CLN) ---
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
      pkg_check_modules(CLN QUIET IMPORTED_TARGET cln)
    endif()
    if(NOT CLN_FOUND)
      message(WARNING "CLN not found -> analog2_cli skipped (sudo apt install libcln-dev pkg-config)")
    else()
      # cli.cpp подключает "../lib/struct_a.h" относительно себя — собираем прямо из дерева аналога
      add_executable(analog2_cli ${ANALOG2_DIR}/cli/cli.cpp)
      target_include_directories(analog2_cli PRIVATE include ${ANALOG2_DIR}/lib)
      target_link_libraries(analog2_cli Eigen3::Eigen PkgConfig::CLN)
      message(STATUS "analog2_cli: enabled")
    endif()
  endif()
endif()
