file(MAKE_DIRECTORY "${WORK_DIR}")
set(scene "${WORK_DIR}/fixture.svo")
set(obj "${WORK_DIR}/surface.obj")

execute_process(COMMAND "${FIXTURE_WRITER}" --write-fixture "${scene}" COMMAND_ERROR_IS_FATAL ANY)
file(SHA256 "${scene}" original_hash)

execute_process(
  COMMAND "${EXPORTER}" density "${scene}" sigma 0.5 0 sparse "${scene}"
  RESULT_VARIABLE status
  ERROR_VARIABLE error
  OUTPUT_QUIET
)
file(SHA256 "${scene}" current_hash)
if(NOT status EQUAL 1 OR NOT error MATCHES "same file" OR NOT current_hash STREQUAL original_hash)
  message(FATAL_ERROR "The exporter must refuse to overwrite its input scene (status ${status}): ${error}")
endif()

execute_process(
  COMMAND "${EXPORTER}" density "${scene}" missing 0.5 0 sparse -
  RESULT_VARIABLE status
  ERROR_VARIABLE error
  OUTPUT_QUIET
)
if(NOT status EQUAL 1 OR NOT error MATCHES "density array is missing")
  message(FATAL_ERROR "Expected a missing density array error (status ${status}): ${error}")
endif()

execute_process(
  COMMAND "${EXPORTER}" density "${scene}" sigma 0.5 0 sparse "${obj}"
  OUTPUT_VARIABLE metrics
  COMMAND_ERROR_IS_FATAL ANY
)
string(JSON triangles GET "${metrics}" triangles)
file(STRINGS "${obj}" vertices REGEX "^v " LIMIT_COUNT 1)
file(STRINGS "${obj}" faces REGEX "^f ")
list(LENGTH faces face_count)
if(NOT vertices OR face_count EQUAL 0 OR NOT face_count EQUAL triangles)
  message(FATAL_ERROR "OBJ output and JSON triangle count disagree")
endif()
