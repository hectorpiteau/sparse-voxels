add_library(svo_page_offsets STATIC page_offsets.cpp)
target_link_libraries(svo_page_offsets PUBLIC svo::core)
target_include_directories(svo_page_offsets PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

if(BUILD_TESTING AND SVO_BUILD_TESTS)
  add_executable(svo_page_offsets_test test_page_offsets.cpp)
  target_link_libraries(svo_page_offsets_test PRIVATE svo_page_offsets)
  add_test(NAME svo_page_offsets_test COMMAND svo_page_offsets_test)

  set(SVO_PAGE_OFFSETS_SCENE "" CACHE FILEPATH "Optional saved Octree8 scene for codec verification")
  if(SVO_PAGE_OFFSETS_SCENE)
    add_test(NAME svo_page_offsets_saved_scene_test COMMAND svo_page_offsets_test "${SVO_PAGE_OFFSETS_SCENE}")
  endif()
endif()

add_executable(svo_page_offsets_benchmark benchmark.cpp)
target_link_libraries(svo_page_offsets_benchmark PRIVATE svo_page_offsets)
