# neuromz-server — a daemon that hosts NeuroMZ models and runs training and
# inference jobs over the NeuroMZ protocol (its own binary protocol on TCP).
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   [-DNMZ_CUDA=ON]
#   cmake --build build                               build/neuromz-server
#   ctest --test-dir build                            unit + integration tests (the conformance suite)
#
# Its two dependencies come from GitHub at pinned commits (full SHAs on their
# development branches: update them in the same piece of work as
# a change they need), or from local checkouts:
#   NMZ_LIBRARY_REF / -DNMZ_LOCAL_PATH=../neuromz             the NeuroMZ library
#   NMZP_REF        / -DNMZP_LOCAL_PATH=../neuromz-protocol    the protocol (wire library, conformance suite)
cmake_minimum_required(VERSION 3.21)
project(neuromz_server VERSION 2.3.0 DESCRIPTION "NeuroMZ server: models, training jobs, inference over the NeuroMZ protocol" LANGUAGES C)

# The version string: CMake's VERSION holds numbers only, so the whole string
# (X.Y.Z-dev between releases; 2.0.0-dev until the first release) is here and in
# src/server.h (SERVER_VERSION); they must agree with each other and with the
# VERSION above.
set(NMZS_VERSION_STRING "2.3.0-dev")
file(STRINGS "${PROJECT_SOURCE_DIR}/src/server.h" _nmzs_h REGEX "^#define SERVER_VERSION ")
if(NOT _nmzs_h STREQUAL "#define SERVER_VERSION \"${NMZS_VERSION_STRING}\""
   OR NOT NMZS_VERSION_STRING MATCHES "^${PROJECT_VERSION}(-|$)")
  message(FATAL_ERROR "src/server.h (${_nmzs_h}) does not match the version here (${PROJECT_VERSION}, ${NMZS_VERSION_STRING})")
endif()

set(NMZ_LIBRARY_REF "3cf55e5e05a8c3484bfba965e99e34c1803b42a2" CACHE STRING
    "Commit of the NeuroMZ library fetched from GitHub (a full SHA on its 2.3.0-dev; a branch or tag to try one)")
set(NMZ_LIBRARY_REPO "https://github.com/mzprog/neuromz.git" CACHE STRING "Git URL of the NeuroMZ library")
set(NMZ_LOCAL_PATH "" CACHE PATH "A local checkout of the library instead (e.g. ../neuromz)")
set(NMZP_REF "6c70462ec3de19b8a1ef82d3f4ef31842fc0d9de" CACHE STRING
    "Commit of neuromz-protocol fetched from GitHub (a full SHA on its 2.3.0-dev; a branch or tag to try one)")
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
  # -O1, with the debug information and the frame pointers kept: the sanitizers' usual level, several times faster
  # than none, with whole stacks
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
  add_link_options(-fsanitize=address,undefined)
endif()
if(NMZ_CUDA)
  enable_language(CUDA) # the library builds its CUDA module, loaded at run time; the server links nothing of CUDA
endif()

# ------------------------------------------------------------ dependencies
include(FetchContent)
# a commit SHA cannot be fetched shallowly (git clone --depth 1 takes a
# branch or a tag), so the pinned commits are fetched with their history
function(nmzs_shallow ref out)
  if(ref MATCHES "^[0-9a-f]+$")
    set(${out} FALSE PARENT_SCOPE)
  else()
    set(${out} TRUE PARENT_SCOPE)
  endif()
endfunction()
# Threads for the library's fast CPU kernels: OpenMP when the
# compiler has it; [compute] cpu_threads sets how many a job uses.
option(NMZ_OPENMP "Multi-threaded CPU kernels in the library (OpenMP, when the compiler has it)" ON)
if(NMZ_LOCAL_PATH)
  get_filename_component(_lib "${NMZ_LOCAL_PATH}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
  message(STATUS "NeuroMZ library: local checkout ${_lib}")
  add_subdirectory("${_lib}" _deps/neuromz-local)
else()
  message(STATUS "NeuroMZ library: ${NMZ_LIBRARY_REPO} at ${NMZ_LIBRARY_REF}")
  nmzs_shallow("${NMZ_LIBRARY_REF}" _shallow)
  FetchContent_Declare(neuromz GIT_REPOSITORY "${NMZ_LIBRARY_REPO}" GIT_TAG "${NMZ_LIBRARY_REF}" GIT_SHALLOW ${_shallow})
  FetchContent_MakeAvailable(neuromz)
endif()
set(NMZP_BUILD_CONFORMANCE ON CACHE BOOL "" FORCE) # the integration test runs it against this server
if(NMZP_LOCAL_PATH)
  get_filename_component(_proto "${NMZP_LOCAL_PATH}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
  message(STATUS "NeuroMZ protocol: local checkout ${_proto}")
  add_subdirectory("${_proto}" _deps/neuromz-protocol-local)
else()
  message(STATUS "NeuroMZ protocol: ${NMZP_REPO} at ${NMZP_REF}")
  nmzs_shallow("${NMZP_REF}" _shallow)
  FetchContent_Declare(neuromz_protocol GIT_REPOSITORY "${NMZP_REPO}" GIT_TAG "${NMZP_REF}" GIT_SHALLOW ${_shallow})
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

set(NMZS_SOURCES src/api.c src/auth.c src/config.c src/conn.c src/jobs.c src/jobs_files.c src/jobs_run.c src/jobs_batches.c src/jobs_plan.c src/jobs_versions.c src/derive.c src/log.c src/plat.c src/store.c src/colls.c src/accounts.c src/settings.c
                 src/work.c src/dcache.c src/mcache.c src/build.c src/private.c src/chat.c)
add_library(nmzs_core STATIC ${NMZS_SOURCES})
set_target_properties(nmzs_core PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_include_directories(nmzs_core PUBLIC src)
# The build id (SERVER_BUILD_ID): the source's git short SHA and the build date, written at every build
# into a generated header (rewritten only when it changes); "unknown" without git.
find_package(Git QUIET)
set(NMZS_BUILD_ID_H ${CMAKE_CURRENT_BINARY_DIR}/generated/nmzs_build_id.h)
add_custom_target(nmzs_build_id
  COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DOUT=${NMZS_BUILD_ID_H} -DPREFIX=SERVER "-DGIT=${GIT_EXECUTABLE}"
          -P ${PROJECT_SOURCE_DIR}/cmake/build_id.cmake
  BYPRODUCTS ${NMZS_BUILD_ID_H} VERBATIM)
add_dependencies(nmzs_core nmzs_build_id)
target_include_directories(nmzs_core PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(nmzs_core PUBLIC neuromz::neuromz nmzp::nmzp PRIVATE nmzs_flags)
if(WIN32)
  target_link_libraries(nmzs_core PUBLIC advapi32 shell32) # shell32: CommandLineToArgvW (plat_utf8_args)
else()
  set(THREADS_PREFER_PTHREAD_FLAG ON)
  find_package(Threads REQUIRED)
  target_link_libraries(nmzs_core PUBLIC Threads::Threads)
endif()

add_executable(neuromz-server src/main.c src/service.c)
if(TARGET neuromz_cuda) # the CUDA module, next to the server, where the library's loader looks first
  add_dependencies(neuromz-server neuromz_cuda)
endif()
set_target_properties(neuromz-server PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_link_libraries(neuromz-server PRIVATE nmzs_core nmzs_flags)
include(GNUInstallDirs)
install(TARGETS neuromz-server RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# ------------------------------------------------------------------- tests
if(NMZS_BUILD_TESTS)
  enable_testing()
  add_executable(test_server tests/test_unit.c)
  add_executable(server_it tests/integration.c tests/proc.c)
  add_executable(server_accounts_it tests/accounts_it.c tests/proc.c)
  foreach(t test_server server_it server_accounts_it)
    set_target_properties(${t} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_link_libraries(${t} PRIVATE nmzs_core nmzs_flags)
  endforeach()
  add_test(NAME unit COMMAND test_server)
  # the server on a random port, the conformance suite against it, then the server's own checks
  add_test(NAME integration COMMAND server_it --server $<TARGET_FILE:neuromz-server>
                                    --conformance $<TARGET_FILE:nmz-conformance> --dir ${CMAKE_BINARY_DIR}/it)
  # users, projects, settings, the persistent queue, in users mode
  add_test(NAME accounts COMMAND server_accounts_it --server $<TARGET_FILE:neuromz-server>
           --conformance $<TARGET_FILE:nmz-conformance> --dir ${CMAKE_BINARY_DIR}/it-accounts)
  add_test(NAME gpu COMMAND server_it --server $<TARGET_FILE:neuromz-server> --dir ${CMAKE_BINARY_DIR}/it-gpu --gpu)
  set_tests_properties(gpu PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
  if(NMZP_LOCAL_PATH) # the pin is the commit of the protocol this is built and tested with
    add_test(NAME protocol_pin COMMAND ${CMAKE_COMMAND} -DREF=${NMZP_REF} -DCHECKOUT=${_proto}
             -P ${PROJECT_SOURCE_DIR}/cmake/protocol_pin.cmake)
  endif()
  add_test(NAME example_config COMMAND neuromz-server --print-config --config ${PROJECT_SOURCE_DIR}/dist/server.conf.example)
  # (2.3.0) the systemd unit's stop timeout against the waits of a stop, and how to set it
  add_test(NAME service_timeout COMMAND ${CMAKE_COMMAND} -DUNIT=${PROJECT_SOURCE_DIR}/dist/neuromz-server.service
           -DCONF=${PROJECT_SOURCE_DIR}/dist/server.conf.example -P ${PROJECT_SOURCE_DIR}/cmake/service_timeout.cmake)
endif()
