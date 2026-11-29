Fixed the Windows x64 native wheel build, which the CI image's MSVC STL refused for a Clang older than 22: the job now installs a pinned, checksummed LLVM 22.1.8 (#940).
