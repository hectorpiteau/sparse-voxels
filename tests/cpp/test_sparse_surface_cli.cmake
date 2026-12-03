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

if(CMAKE_HOST_UNIX)
  set(alias "${WORK_DIR}/input-alias.obj")
  foreach(kind IN ITEMS hard symbolic)
    if(kind STREQUAL "symbolic")
      file(CREATE_LINK "${scene}" "${alias}" SYMBOLIC)
    else()
      file(CREATE_LINK "${scene}" "${alias}")
    endif()
    execute_process(
      COMMAND "${EXPORTER}" density "${scene}" sigma 0.5 0 sparse "${alias}"
      RESULT_VARIABLE status
      ERROR_VARIABLE error
      OUTPUT_QUIET
    )
    file(SHA256 "${scene}" current_hash)
    if(NOT status EQUAL 1 OR NOT error MATCHES "same file" OR NOT current_hash STREQUAL original_hash)
      message(FATAL_ERROR "The exporter must protect its input through a ${kind} link: ${error}")
    endif()
    file(REMOVE "${alias}")
  endforeach()

  file(WRITE "${obj}" "previous OBJ contents\n")
  file(SHA256 "${obj}" original_obj_hash)
  execute_process(
    COMMAND sh -c [=[trap "" XFSZ; ulimit -f 1 && exec "$@"]=] sh
      "${EXPORTER}" density "${scene}" sigma 0.5 0 sparse "${obj}"
    RESULT_VARIABLE status
    ERROR_VARIABLE error
    OUTPUT_QUIET
  )
  file(SHA256 "${obj}" current_obj_hash)
  file(GLOB staging "${WORK_DIR}/.svo-surface-*")
  if(NOT status EQUAL 1 OR NOT error MATCHES "failed to write OBJ" OR
     NOT current_obj_hash STREQUAL original_obj_hash OR staging)
    message(FATAL_ERROR "A failed OBJ write must preserve the previous output and remove staging: ${error}")
  endif()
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
