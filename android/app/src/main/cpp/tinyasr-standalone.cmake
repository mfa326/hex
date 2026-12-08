# The fetched crate lives inside Hex's Git checkout, so Cargo would otherwise
# treat it as a member of Hex's workspace and refuse to build it alone. An empty
# [workspace] table makes the crate stand alone; append it only once, so a
# repeated patch step cannot create duplicate tables.
file(READ "${SOURCE_DIR}/Cargo.toml" contents)
if(NOT contents MATCHES "\\[workspace\\]")
    file(APPEND "${SOURCE_DIR}/Cargo.toml" "\n[workspace]\n")
endif()
