# Downloads Tiny Shakespeare (Karpathy's char-rnn dataset, 1,115,394 bytes of ASCII text) into
# SHAKESPEARE_DIR/input.txt, unless it is already there:
#
#   cmake -DSHAKESPEARE_DIR=<dir> -P cmake/DownloadShakespeare.cmake
#
# Run by the `shakespeare` target on every build (FLASHGRAD_DOWNLOAD_SHAKESPEARE). A failed
# download only warns, so building offline still works; shakespeare_gpt skips without it.
if(NOT SHAKESPEARE_DIR)
  message(FATAL_ERROR "DownloadShakespeare: pass -DSHAKESPEARE_DIR=<dir>")
endif()

set(url https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
set(expected_hash 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed)  # SHA-256
set(target "${SHAKESPEARE_DIR}/input.txt")

if(EXISTS "${target}")
  return()
endif()

message(STATUS "Tiny Shakespeare: downloading")
file(MAKE_DIRECTORY "${SHAKESPEARE_DIR}")
# Download next to the target and rename, so an interrupted build never leaves a partial file
# under the final name.
set(partial "${target}.part")
file(DOWNLOAD "${url}" "${partial}" STATUS status TIMEOUT 300 INACTIVITY_TIMEOUT 30)
list(GET status 0 code)
if(NOT code EQUAL 0)
  list(GET status 1 reason)
  file(REMOVE "${partial}")
  message(WARNING "Tiny Shakespeare: ${url} failed: ${reason}. shakespeare_gpt will skip it; "
                  "the next build tries again (-DFLASHGRAD_DOWNLOAD_SHAKESPEARE=OFF turns this "
                  "off).")
  return()
endif()
file(SHA256 "${partial}" hash)
if(NOT hash STREQUAL expected_hash)
  file(REMOVE "${partial}")
  message(WARNING "Tiny Shakespeare: ${url} has an unexpected checksum; not using it")
  return()
endif()
file(RENAME "${partial}" "${target}")
