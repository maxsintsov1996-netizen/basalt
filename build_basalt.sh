cmake -S . -B build-native \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON \
    -DBASALT_MODELS=all

cmake --build build-native -j$(nproc)
