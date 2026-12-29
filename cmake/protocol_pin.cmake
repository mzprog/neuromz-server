# protocol_pin.cmake -DREF=SHA -DCHECKOUT=PATH: the protocol pinned here (NMZP_REF) is the commit of the local checkout
# that this build uses (NMZP_LOCAL_PATH), so the server, the command layer and the program pin one commit, the one they
# are tested with. A checkout that is not a git one says so, and passes.
execute_process(COMMAND git -C "${CHECKOUT}" rev-parse HEAD OUTPUT_VARIABLE _head RESULT_VARIABLE _rc
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT _rc EQUAL 0)
  message("${CHECKOUT} is not a git checkout: nothing to compare the pin with")
  return()
endif()
if(NOT _head STREQUAL REF)
  message(FATAL_ERROR "NMZP_REF is ${REF}, but the protocol checkout ${CHECKOUT} is at ${_head}: pin that commit")
endif()
message("NMZP_REF is the checkout's commit, ${_head}")
