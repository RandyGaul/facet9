cmake_minimum_required(VERSION 3.14)
project(facet9 C CXX)

# -- facet9 CLI --
add_executable(facet9 tools/cli.c)
target_include_directories(facet9 PRIVATE tools)
target_compile_definitions(facet9 PRIVATE _CRT_SECURE_NO_WARNINGS)

if(NOT MSVC)
    target_link_libraries(facet9 m)
endif()

# -- visualize (requires Cute Framework + SDL3) --
option(FACET9_BUILD_VISUALIZE "Build the visualize tool (requires Cute Framework)" OFF)

if(FACET9_BUILD_VISUALIZE)
    include(FetchContent)

    set(SDL_STATIC ON CACHE BOOL "" FORCE)
    set(SDL_SHARED OFF CACHE BOOL "" FORCE)
    set(CF_RUNTIME_SHADER_COMPILATION OFF CACHE BOOL "" FORCE)
    set(CF_CUTE_SHADERC OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        SDL3
        GIT_REPOSITORY https://github.com/libsdl-org/SDL
        GIT_TAG main
        GIT_SHALLOW TRUE
    )

    FetchContent_Declare(
        cute
        GIT_REPOSITORY https://github.com/RandyGaul/cute_framework
        GIT_SHALLOW TRUE
    )

    FetchContent_MakeAvailable(SDL3 cute)

    add_executable(visualize tools/visualize.c)
    set_source_files_properties(tools/visualize.c PROPERTIES LANGUAGE CXX)
    target_include_directories(visualize PRIVATE tools)
    target_compile_definitions(visualize PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_features(visualize PRIVATE cxx_std_17)
    target_link_libraries(visualize cute)
    if(NOT MSVC)
        target_link_libraries(visualize m)
    endif()
endif()

# -- Copy binaries to tools/ after build --
add_custom_command(TARGET facet9 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:facet9> ${CMAKE_SOURCE_DIR}/tools/
)

if(FACET9_BUILD_VISUALIZE)
    add_custom_command(TARGET visualize POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:visualize> ${CMAKE_SOURCE_DIR}/tools/
    )
endif()
