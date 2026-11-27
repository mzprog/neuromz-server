# neuromz-server — a daemon that hosts NeuroMZ models and runs training and
# inference jobs over the NeuroMZ protocol 2 (its own binary protocol on TCP).
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   [-DNMZ_CUDA=ON]
#   cmake --build build                               build/neuromz-server
#   ctest --test-dir build                            unit + integration tests (the conformance suite)
#
# Its two dependencies come from GitHub at pinned tags, or local checkouts:
#   NMZ_LIBRARY_TAG / -DNMZ_LOCAL_PATH=../neuromz             the NeuroMZ library
#   NMZP_TAG        / -DNMZP_LOCAL_PATH=../neuromz-protocol    the protocol (wire library, conformance suite)
cmake_minimum_required(VERSION 3.21)
project(neuromz_server VERSION 0.2.0 DESCRIPTION "NeuroMZ server: models, training jobs, inference over the NeuroMZ protocol 2" LANGUAGES C)

set(NMZ_LIBRARY_TAG "v2.2.0" CACHE STRING "Release tag of the NeuroMZ library")
set(NMZ_LIBRARY_REPO "https://github.com/mzprog/neuromz.git" CACHE STRING "Git URL of the NeuroMZ library")
set(NMZ_LOCAL_PATH "" CACHE PATH "A local checkout of the library instead (e.g. ../neuromz)")
set(NMZP_TAG "v2.0.0" CACHE STRING "Release tag of neuromz-protocol")
set(NMZP_REPO "https://github.com/mzprog/neuromz-protocol.git" CACHE STRING "Git URL of neuromz-protocol")
set(NMZP_LOCAL_PATH "" CACHE PATH "A local checkout of neuromz-protocol instead")
option(NMZ_CUDA "Build the library's CUDA backend (jobs on NVIDIA GPUs)" OFF)
option(NMZS_WERROR "Treat compiler warnings as errors" ON)
option(NMZS_SANITIZE "AddressSanitizer + UndefinedBehaviorSanitizer (GCC/Clang)" OFF)
option(NMZS_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(NMZS_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "NMZS_SANITIZE is for GCC/Clang")
  endif()
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()
if(NMZ_CUDA)
  enable_language(CUDA) # the library compiles its backend; the program links the CUDA runtime through it
endif()

# ------------------------------------------------------------ dependencies
include(FetchContent)
if(NMZ_LOCAL_PATH)
  get_filename_component(_lib "${NMZ_LOCAL_PATH}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
  message(STATUS "NeuroMZ library: local checkout ${_lib}")
  add_subdirectory("${_lib}" _deps/neuromz-local)
else()
  message(STATUS "NeuroMZ library: ${NMZ_LIBRARY_REPO} at ${NMZ_LIBRARY_TAG}")
  FetchContent_Declare(neuromz GIT_REPOSITORY "${NMZ_LIBRARY_REPO}" GIT_TAG "${NMZ_LIBRARY_TAG}" GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(neuromz)
endif()
set(NMZP_BUILD_CONFORMANCE ON CACHE BOOL "" FORCE) # the integration test runs it against this server
if(NMZP_LOCAL_PATH)
  get_filename_component(_proto "${NMZP_LOCAL_PATH}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
  message(STATUS "NeuroMZ protocol: local checkout ${_proto}")
  add_subdirectory("${_proto}" _deps/neuromz-protocol-local)
else()
  message(STATUS "NeuroMZ protocol: ${NMZP_REPO} at ${NMZP_TAG}")
  FetchContent_Declare(neuromz_protocol GIT_REPOSITORY "${NMZP_REPO}" GIT_TAG "${NMZP_TAG}" GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(neuromz_protocol)
endif()

# ------------------------------------------------------------------ server
add_library(nmzs_flags INTERFACE)
if(MSVC)
  target_compile_options(nmzs_flags INTERFACE $<$<COMPILE_LANGUAGE:C>:/W4 /wd4244 /wd4267 /wd4305 /utf-8 $<$<BOOL:${NMZS_WERROR}>:/WX>>)
  target_compile_definitions(nmzs_flags INTERFACE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(nmzs_flags INTERFACE $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -pedantic -Wshadow -Wstrict-prototypes
                                              -Wmissing-prototypes -Wvla $<$<BOOL:${NMZS_WERROR}>:-Werror>>)
endif()

set(NMZS_SOURCES src/api.c src/auth.c src/config.c src/conn.c src/jobs.c src/log.c src/plat.c src/store.c
                 src/work.c)
add_library(nmzs_core STATIC ${NMZS_SOURCES})
set_target_properties(nmzs_core PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_include_directories(nmzs_core PUBLIC src)
target_link_libraries(nmzs_core PUBLIC neuromz::neuromz nmzp::nmzp PRIVATE nmzs_flags)
if(WIN32)
  target_link_libraries(nmzs_core PUBLIC advapi32)
else()
  set(THREADS_PREFER_PTHREAD_FLAG ON)
  find_package(Threads REQUIRED)
  target_link_libraries(nmzs_core PUBLIC Threads::Threads)
endif()

add_executable(neuromz-server src/main.c src/service.c)
set_target_properties(neuromz-server PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_link_libraries(neuromz-server PRIVATE nmzs_core nmzs_flags)
include(GNUInstallDirs)
install(TARGETS neuromz-server RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# ------------------------------------------------------------------- tests
if(NMZS_BUILD_TESTS)
  enable_testing()
  add_executable(test_server tests/test_unit.c)
  add_executable(server_it tests/integration.c tests/proc.c)
  foreach(t test_server server_it)
    set_target_properties(${t} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_link_libraries(${t} PRIVATE nmzs_core nmzs_flags)
  endforeach()
  add_test(NAME unit COMMAND test_server)
  # the server on a random port, the conformance suite against it, then the server's own checks
  add_test(NAME integration COMMAND server_it --server $<TARGET_FILE:neuromz-server>
                                    --conformance $<TARGET_FILE:nmz-conformance> --dir ${CMAKE_BINARY_DIR}/it)
  add_test(NAME gpu COMMAND server_it --server $<TARGET_FILE:neuromz-server> --dir ${CMAKE_BINARY_DIR}/it-gpu --gpu)
  set_tests_properties(gpu PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
  add_test(NAME example_config COMMAND neuromz-server --print-config --config ${PROJECT_SOURCE_DIR}/dist/server.conf.example)
endif()
